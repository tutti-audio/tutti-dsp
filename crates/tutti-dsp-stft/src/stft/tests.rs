use tutti_buffers::{ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_fixtures::{assert_close, noise};
use tutti_dsp_window::{CosineWindow, Window};
use tutti_spectrum::{ColumnIndex, FrameCount};
use tutti_units::{Hz, SampleRate, Samples, Tail};

use super::*;
use crate::testing::RATE;
use crate::{HopSize, WindowLength};

fn geometry(length: usize, hop: usize, window: CosineWindow) -> StftGeometry {
    StftGeometry::new(
        SampleRate::new(RATE).unwrap(),
        WindowLength::new(Samples::new(length)).unwrap(),
        HopSize::new(Samples::new(hop)).unwrap(),
    )
    .with_window(window)
}

fn cola(length: usize, hop: usize, window: CosineWindow) -> ColaGeometry {
    ColaGeometry::try_from(geometry(length, hop, window)).unwrap()
}

/// Runs `input` through `stft` with `hook`, `block` frames at a time, until `frames` output frames
/// are written.
fn run<F: Float + FftFloat>(
    stft: &mut Stft<F>,
    input: &[F],
    frames: usize,
    block: usize,
    mut hook: impl FnMut(FrameIndex, GridViewMut<'_, Complex<F>, Bin>),
) -> Vec<F> {
    let mut output = vec![F::ZERO; frames];
    let mut taken = 0;
    for chunk in output.chunks_mut(block) {
        let needed = stft.input_needed(Samples::new(chunk.len())).get();
        let end = (taken + needed).min(input.len());
        let counts = stft
            .process(
                Planes::mono(&input[taken..end]),
                PlanesMut::mono(chunk),
                &mut hook,
            )
            .unwrap();
        taken += counts.consumed.get();
    }
    output
}

/// A bin-centre sine of `bin` over `frames` frames: `sin(2 pi bin n / length)`.
fn centred(frames: usize, bin: usize, length: usize) -> Vec<f64> {
    (0..frames)
        .map(|n| (std::f64::consts::TAU * (bin * n) as f64 / length as f64).sin())
        .collect()
}

/// The identity hook is Smith's overlap-add: analysis then synthesis returns the input after the
/// latency, for every window at its own overlap, in `f64` to `1e-10` and `f32` to `5e-5`. The
/// hook is called once per frame with the indices in order from zero, and sees one row per channel
/// of `bins` bins.
#[test]
fn the_identity_hook_returns_the_input_after_the_latency() {
    let length = 256;
    let input = noise(3_000, 1);
    let narrow: Vec<f32> = input.iter().map(|&x| x as f32).collect();
    for window in [
        CosineWindow::RECTANGULAR,
        CosineWindow::HANN,
        CosineWindow::HAMMING,
        CosineWindow::BLACKMAN,
    ] {
        let hop = length / window.cola_overlap();
        let geometry = cola(length, hop, window);
        let mut stft = Stft::<f64>::new(ChannelCount::MONO, geometry);
        let latency = stft.latency().get().get();
        assert_eq!(latency, length);
        let mut seen = 0;
        let output = run(&mut stft, &input, input.len(), 100, |index, spectra| {
            assert_eq!(index, FrameIndex::new(seen));
            assert_eq!(spectra.frames(), FrameCount::new(1));
            assert_eq!(spectra.columns(), geometry.geometry().bins());
            seen += 1;
        });
        assert_close(&output[latency..], &input[..input.len() - latency], 1e-10);
        assert!(seen >= (input.len() - length) / hop, "{seen} frames");

        let mut stft = Stft::<f32>::new(ChannelCount::MONO, geometry);
        let output = run(&mut stft, &narrow, narrow.len(), 100, |_, _| {});
        assert_close(&output[latency..], &narrow[..narrow.len() - latency], 5e-5);
    }
}

/// A Kaiser geometry that is not exactly constant-overlap-add still returns its input under the
/// identity hook: each output frame is divided by the squared window summed over the frames that
/// cover it, so the ripple of that sum does not reach the output. The flatness is the bound's, not
/// the reconstruction's: the geometry at overlap 4 (ripple 1.1e-2) and at overlap 8 (2e-6) both
/// return the input to `1e-10`.
#[test]
fn a_kaiser_geometry_returns_the_input_under_the_identity_hook() {
    let length = 256;
    let input = noise(3_000, 5);
    let window =
        tutti_dsp_window::KaiserWindow::new(tutti_dsp_window::KaiserBeta::new(8.0).unwrap());
    for (overlap, ripple) in [(4, 1.2e-2), (8, 3e-6)] {
        let geometry = StftGeometry::new(
            SampleRate::new(RATE).unwrap(),
            WindowLength::new(Samples::new(length)).unwrap(),
            HopSize::new(Samples::new(length / overlap)).unwrap(),
        )
        .with_window(window);
        assert!(geometry.ripple().get() < ripple);
        let geometry =
            ColaGeometry::within(geometry, tutti_units::Normalized::new(ripple).unwrap()).unwrap();
        let mut stft = Stft::<f64>::new(ChannelCount::MONO, geometry);
        let latency = stft.latency().get().get();
        let output = run(&mut stft, &input, input.len(), 100, |_, _| {});
        assert_close(
            &output[latency + length..],
            &input[length..input.len() - latency],
            1e-10,
        );
    }
}

/// A hook that zeroes one bin removes that frequency to a stated attenuation. A Hann window at a
/// quarter hop spreads a bin-centre sine over three bins: `A / 2` on the centre and `-A / 4` on
/// each side (the window's transform at 0 and +-1). Zeroing the centre keeps the sides, which the
/// synthesis window and the overlap-add (squared window sum 1.5 at this hop) turn into a sine of
/// `1 / 3` the amplitude, in phase: `-9.5 dB`. A sine twenty bins away is untouched, and zeroing the
/// three bins removes the first altogether (to the rounding of the transform).
#[test]
fn a_hook_that_zeroes_one_bin_attenuates_that_frequency_to_a_third() {
    let (length, hop) = (512, 128);
    let (low, high) = (40, 100);
    let frames = 6_000;
    let sum: Vec<f64> = centred(frames, low, length)
        .iter()
        .zip(centred(frames, high, length))
        .map(|(a, b)| a + 0.5 * b)
        .collect();
    let steady = 4 * length..frames - 2 * length;
    let render = |zeroed: &[usize]| {
        let mut stft = Stft::<f64>::new(ChannelCount::MONO, cola(length, hop, CosineWindow::HANN));
        let latency = stft.latency().get().get();
        let output = run(&mut stft, &sum, frames, 256, |_, mut spectra| {
            for mut row in spectra.rows_mut() {
                for &bin in zeroed {
                    row[ColumnIndex::new(bin)] = Complex::new(0.0, 0.0);
                }
            }
        });
        output[latency..].to_vec()
    };
    let delayed = |signal: Vec<f64>, gain: f64| -> Vec<f64> {
        signal.into_iter().map(|x| x * gain).collect()
    };
    let high_tone = centred(frames, high, length);
    let low_tone = centred(frames, low, length);

    let one = render(&[low]);
    let expected: Vec<f64> = delayed(low_tone.clone(), 1.0 / 3.0)
        .iter()
        .zip(delayed(high_tone.clone(), 0.5))
        .map(|(a, b)| a + b)
        .collect();
    let range = steady.start..steady.end - length;
    assert_close(&one[range.clone()], &expected[range.clone()], 1e-9);

    let three = render(&[low - 1, low, low + 1]);
    let expected = delayed(high_tone, 0.5);
    assert_close(&three[range.clone()], &expected[range], 1e-9);
}

/// `analyze` is the transform of each frame: a bin-centre sine reads `A / 2` times the geometry's
/// gain on its bin, with the phase of the sine less a quarter turn, and a sine well away from the
/// bin leaves only the window's sidelobes (under 1e-3 of the peak at 20 bins for Hann). The grid
/// has `frames_for` rows of `bins` columns, the first frame at sample 0.
#[test]
fn analyze_reads_a_sine_on_its_bin() {
    let (length, hop, bin) = (512, 128, 37);
    let geometry = geometry(length, hop, CosineWindow::HANN);
    let amplitude = 0.7;
    let phase = 0.4;
    let signal: Vec<f64> = (0..3_000)
        .map(|n| {
            amplitude * (std::f64::consts::TAU * (bin * n) as f64 / length as f64 + phase).sin()
        })
        .collect();
    let grid = analyze(geometry, &signal);
    assert_eq!(grid.frames(), geometry.frames_for(Samples::new(3_000)));
    assert_eq!(grid.columns(), geometry.bins());
    let peak = amplitude / 2.0 * geometry.magnitude_gain();
    for frame in grid.frames().indices() {
        let row = grid.row(frame);
        let at = row[ColumnIndex::new(bin)];
        // A frame starts `hop * frame` into the sine, a phase of `tau bin hop frame / length`.
        let turn = std::f64::consts::TAU * (bin * hop * frame.get()) as f64 / length as f64;
        let want = phase + turn - std::f64::consts::FRAC_PI_2;
        assert!((at.norm() - peak).abs() < 1e-9 * peak, "frame {frame}");
        let off = (at.arg() - want + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
            - std::f64::consts::PI;
        assert!(off.abs() < 1e-9, "frame {frame}: phase off by {off}");
        assert!(row[ColumnIndex::new(bin + 20)].norm() < 1e-3 * peak);
    }
    assert_eq!(
        analyze(geometry, &signal[..length - 1]).frames(),
        FrameCount::new(0)
    );
}

/// The last window of the input comes out of `finish`. At unity the frames that follow the last
/// input are the input's own tail: the output of `process` is `n` frames and ends `latency` short
/// of the input; the finish gives it, to the rounding of the transform, and what follows is silence.
#[test]
fn flush_gives_the_last_window_of_the_input() {
    let (length, hop) = (256, 64);
    let input = noise(2_000, 9);
    let mut stft = Stft::<f64>::new(ChannelCount::MONO, cola(length, hop, CosineWindow::HANN));
    let latency = stft.latency().get().get();
    let mut output = vec![0.0; input.len()];
    let counts = stft
        .process(
            Planes::mono(&input),
            PlanesMut::mono(&mut output),
            |_, _| {},
        )
        .unwrap();
    assert_eq!(counts.consumed.get(), input.len());
    assert_eq!(counts.produced.get(), input.len());

    let finish_len = stft.finish_len().get();
    assert!(
        finish_len >= latency,
        "{finish_len} frames cannot hold a window"
    );
    let mut tail = vec![1.0; finish_len + 100];
    let written = stft.finish(PlanesMut::mono(&mut tail), |_, _| {}).unwrap();
    assert_eq!(written.get(), finish_len);
    output.extend_from_slice(&tail[..finish_len]);
    // Every input frame is out, the last window included.
    assert_close(&output[latency..latency + input.len()], &input, 1e-10);
    assert_close(
        &output[latency + input.len()..],
        &vec![0.0; finish_len - latency],
        1e-10,
    );
    // Past what the silence completes, the output is silence.
    assert!(tail[finish_len..].iter().all(|&y| y == 0.0));
}

/// A finish is the stream fed a window of silence: the frames it writes are those of a stream
/// given the input and then that many zeros, bit for bit, whatever the cut.
#[test]
fn a_flush_is_the_stream_fed_silence() {
    let input = noise(1_500, 4);
    let fresh_stft = || Stft::<f64>::new(ChannelCount::MONO, cola(256, 64, CosineWindow::HANN));
    let mut ended = fresh_stft();
    let mut head = vec![0.0; input.len()];
    ended
        .process(Planes::mono(&input), PlanesMut::mono(&mut head), |_, _| {})
        .unwrap();
    let mut tail = vec![0.0; ended.finish_len().get()];
    ended.finish(PlanesMut::mono(&mut tail), |_, _| {}).unwrap();

    let mut padded = fresh_stft();
    let mut with_zeros = input.clone();
    with_zeros.extend(std::iter::repeat_n(0.0, 256));
    let mut whole = vec![0.0; head.len() + tail.len()];
    padded
        .process(
            Planes::mono(&with_zeros),
            PlanesMut::mono(&mut whole),
            |_, _| {},
        )
        .unwrap();
    assert_eq!(&whole[..head.len()], &head[..]);
    assert_eq!(&whole[head.len()..], &tail[..]);
}

/// The hook of a stereo stream sees a row per channel, and a change to one row reaches that channel
/// only.
#[test]
fn a_hook_sees_each_channel_in_its_own_row() {
    let (length, hop) = (256, 64);
    let width = ChannelCount::STEREO;
    let frames = 2_000;
    let left = noise(frames, 5);
    let right = noise(frames, 6);
    let planar: Vec<f64> = left.iter().chain(&right).copied().collect();
    let mut stft = Stft::<f64>::new(width, cola(length, hop, CosineWindow::HANN));
    let latency = stft.latency().get().get();
    let mut out = vec![0.0; 2 * frames];
    let counts = stft
        .process(
            Planes::new(&planar, width).unwrap(),
            PlanesMut::new(&mut out, width).unwrap(),
            |_, mut spectra| {
                assert_eq!(spectra.frames(), FrameCount::new(2));
                // Silence the right channel.
                spectra
                    .row_mut(FrameIndex::new(1))
                    .fill(Complex::new(0.0, 0.0));
            },
        )
        .unwrap();
    assert_eq!(counts.produced.get(), frames);
    assert_close(&out[latency..frames], &left[..frames - latency], 1e-10);
    assert!(out[frames..].iter().all(|y| y.abs() < 1e-12));
    let _ = Hz::new(1.0);
}

/// `discard` hands the hook the frames `process` would: the same indices in order, and the same
/// counts, with no output; a stream started at its history starts at the first input frame.
#[test]
fn discard_calls_the_hook_for_the_frames_process_would_run() {
    let input = noise(4_000, 21);
    let fresh_stft = || {
        let mut stft = Stft::<f64>::new(ChannelCount::MONO, cola(256, 64, CosineWindow::HANN));
        stft.start_at_history();
        stft
    };
    let (mut kept, mut dropped) = (Vec::new(), Vec::new());
    let mut stft = fresh_stft();
    let mut out = vec![0.0; 1_000];
    let first = stft
        .process(
            Planes::mono(&input),
            PlanesMut::mono(&mut out),
            |index, _| {
                kept.push(index.get());
            },
        )
        .unwrap();
    let mut stft = fresh_stft();
    let second = stft
        .discard(Planes::mono(&input), Samples::new(1_000), |index, _| {
            dropped.push(index.get());
        })
        .unwrap();
    assert_eq!(first, second);
    assert_eq!(kept, dropped);
    assert_eq!(kept, (0..kept.len()).collect::<Vec<_>>());
    assert!(!kept.is_empty());
}

/// A hook that delays the frame by `shift` samples, circularly: bin `k` is turned by
/// `exp(-2 pi i k shift / length)`, so a sample at position `d` of the frame moves to
/// `(d + shift) mod length`. The delays `length - 1` and `length - 2` carry the frame's first and
/// second sample to its last, the responses that reach furthest.
fn delay_frame(
    length: usize,
    shift: usize,
) -> impl FnMut(FrameIndex, GridViewMut<'_, Complex<f64>, Bin>) {
    move |_, mut spectra| {
        for mut row in spectra.rows_mut() {
            for (k, bin) in row.as_mut_slice().iter_mut().enumerate() {
                let turn = -std::f64::consts::TAU * (k * shift) as f64 / length as f64;
                *bin *= Complex::new(turn.cos(), turn.sin());
            }
        }
    }
}

/// The output of a unit impulse at input frame `at` through `stft` and `hook`, over enough frames
/// to hold the whole response, and the stream position the impulse lands on.
fn impulse_response(
    stft: &mut Stft<f64>,
    at: usize,
    hook: impl FnMut(FrameIndex, GridViewMut<'_, Complex<f64>, Bin>),
) -> (Vec<f64>, usize) {
    let frames = at + 4 * stft.length();
    let mut input = vec![0.0; frames];
    input[at] = 1.0;
    let landing = stft.latency().get().get() + at;
    (run(stft, &input, frames, 37, hook), landing)
}

/// The ring-out is exact: an impulse's response is exactly zero past `tail` frames beyond the frame
/// it lands on, for every position of the impulse against the hop grid, every window and the hooks
/// that carry the frame's first and second sample to its last. It reaches the tail: a rectangular
/// or Hamming window (non-zero at its first sample) reaches `window - 1` frames past the landing,
/// and Hann and Blackman, which are zero there, one frame short of it. On the grid, one frame holds a
/// rectangular window's impulse and writes `1` at the tail over the squared window summed on
/// that frame, the overlap's worth of frames. The identity hook returns the impulse at its landing
/// and nothing else.
#[test]
fn an_impulses_response_is_exactly_zero_past_the_tail() {
    let length = 64;
    for (window, overlap, reaches) in [
        (CosineWindow::RECTANGULAR, 1, 0),
        (CosineWindow::RECTANGULAR, 4, 0),
        (CosineWindow::HAMMING, 4, 0),
        (CosineWindow::HANN, 4, 1),
        (CosineWindow::BLACKMAN, 8, 1),
    ] {
        let geometry = cola(length, length / overlap, window);
        let mut stft = Stft::<f64>::new(ChannelCount::MONO, geometry);
        let Tail::Finite(tail) = stft.tail() else {
            panic!("a window of {length} has a finite tail");
        };
        let tail = tail.get();
        assert_eq!(tail, length - 1);
        let mut furthest = 0;
        for at in 0..2 * length {
            for shift in [length - 1, length - 2] {
                stft.restart();
                let (out, landing) = impulse_response(&mut stft, at, delay_frame(length, shift));
                assert!(
                    out[landing + tail + 1..].iter().all(|&y| y == 0.0),
                    "{window:?} at {at}, delay {shift}: output past the tail"
                );
                let last = out.iter().rposition(|&y| y.abs() > 1e-12).unwrap();
                furthest = furthest.max(last.saturating_sub(landing));
                if window == CosineWindow::RECTANGULAR && at == 0 && shift == length - 1 {
                    assert!(
                        (out[landing + tail] - 1.0 / overlap as f64).abs() < 1e-12,
                        "{}",
                        out[landing + tail]
                    );
                }
            }

            stft.restart();
            let (out, landing) = impulse_response(&mut stft, at, |_, _| {});
            assert!((out[landing] - 1.0).abs() < 1e-12);
            assert!(
                out.iter()
                    .enumerate()
                    .all(|(n, &y)| n == landing || y.abs() < 1e-12)
            );
        }
        assert_eq!(furthest, tail - reaches, "{window:?} at overlap {overlap}");
    }
}

/// A window of one sample has no ring-out: the frame is the sample.
#[test]
fn a_one_sample_window_has_no_tail() {
    let stft = Stft::<f64>::new(ChannelCount::MONO, cola(1, 1, CosineWindow::RECTANGULAR));
    assert_eq!(stft.tail(), Tail::None);
}

/// The frames of a stream at a stretch reach as far as the vocoder's ring-out says: a rectangular
/// window, whose frames hold an impulse at every sample, and the hook that carries a frame's
/// first sample to its last, over every position of the impulse, reach exactly `tail` frames past
/// the output frame the clock reaches the impulse on (`stretch * (latency + at)`, rounded up):
/// a window less one up to a stretch of 2, and a frame more where the clock's rounding of a
/// frame's start can put the frame a frame beyond (stretch 3 at a hop of 16; stretch 4 needs a hop
/// that is not a multiple of 4, as 15 of a window of 60, for the rounding to fall as the ceiling
/// has it).
#[test]
fn the_frames_of_a_stretched_stream_reach_the_vocoders_tail() {
    for (length, hop, factors) in [
        (64, 16, [0.5, 1.0, 1.5, 2.0, 3.0].as_slice()),
        (60, 15, [4.0].as_slice()),
    ] {
        let geometry = cola(length, hop, CosineWindow::RECTANGULAR);
        for &factor in factors {
            let mut vocoder = crate::PhaseVocoder::<f64>::new(ChannelCount::MONO, geometry);
            vocoder.retarget(tutti_units::StretchFactor::new(factor).unwrap());
            let Tail::Finite(tail) = vocoder.tail() else {
                panic!("a finite tail");
            };
            let mut furthest = 0;
            for at in 0..4 * hop {
                let mut stft = Stft::<f64>::new(ChannelCount::MONO, geometry);
                stft.set_rate(1.0 / factor);
                let frames = ((factor * (at + 4 * length) as f64) as usize).max(at + 4 * length);
                let mut input = vec![0.0; (frames as f64 / factor) as usize + 4 * length];
                input[at] = 1.0;
                let landing = (factor * (stft.latency().get().get() + at) as f64).ceil() as usize;
                let out = run(
                    &mut stft,
                    &input,
                    frames,
                    37,
                    delay_frame(length, length - 1),
                );
                let last = out.iter().rposition(|&y| y.abs() > 1e-12).unwrap();
                assert!(
                    last <= landing + tail.get(),
                    "stretch {factor}, impulse at {at}: the frames reach {} past the clock",
                    last.saturating_sub(landing)
                );
                furthest = furthest.max(last.saturating_sub(landing));
            }
            assert_eq!(furthest, tail.get(), "window {length}, stretch {factor}");
        }
    }
}

/// One analysed channel makes two outputs: the input as it is, and a second row the hook fills
/// from the first. The rows past the input's are zero when the hook gets them, every frame.
#[test]
fn a_hook_makes_two_outputs_from_one_input() {
    let (length, hop) = (256, 64);
    let input = noise(4_096, 17);
    let mut stft = Stft::<f64>::with_outputs(
        ChannelCount::MONO,
        ChannelCount::STEREO,
        cola(length, hop, CosineWindow::HANN),
    );
    assert_eq!(
        (stft.width(), stft.output_width()),
        (ChannelCount::MONO, ChannelCount::STEREO)
    );
    let mut output = vec![0.0; 2 * input.len()];
    stft.process(
        Planes::mono(&input),
        PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
        |_, mut spectra| {
            let bins = spectra.columns().get();
            let (first, second) = spectra.as_mut_slice().split_at_mut(bins);
            assert!(second.iter().all(|c| c.re == 0.0 && c.im == 0.0));
            for (to, from) in second.iter_mut().zip(first) {
                *to = Complex::new(0.5 * from.re, 0.5 * from.im);
            }
        },
    )
    .unwrap();
    let (first, second) = output.split_at(input.len());
    for n in length..input.len() {
        assert!((first[n] - input[n - length]).abs() <= 1e-10, "frame {n}");
        assert!(
            (second[n] - 0.5 * input[n - length]).abs() <= 1e-10,
            "frame {n}"
        );
    }
    assert_eq!(
        stft.process(
            Planes::mono(&input),
            PlanesMut::mono(&mut output[..input.len()]),
            |_, _| {},
        ),
        Err(BlockMismatch::Output {
            expected: ChannelCount::STEREO,
            found: ChannelCount::MONO,
        })
    );
}

/// Two analysed channels make one output, from the rows the hook leaves in the first.
#[test]
fn a_hook_makes_one_output_from_two_inputs() {
    let (length, hop) = (256, 64);
    let input = noise(2 * 4_096, 19);
    let mut stft = Stft::<f64>::with_outputs(
        ChannelCount::STEREO,
        ChannelCount::MONO,
        cola(length, hop, CosineWindow::HANN),
    );
    let mut output = vec![0.0; 4_096];
    stft.process(
        Planes::new(&input, ChannelCount::STEREO).unwrap(),
        PlanesMut::mono(&mut output),
        |_, mut spectra| {
            let bins = spectra.columns().get();
            let (first, second) = spectra.as_mut_slice().split_at_mut(bins);
            for (to, from) in first.iter_mut().zip(second) {
                *to = Complex::new(to.re + from.re, to.im + from.im);
            }
        },
    )
    .unwrap();
    let (left, right) = input.split_at(4_096);
    for n in length..4_096 {
        let want = left[n - length] + right[n - length];
        assert!((output[n] - want).abs() <= 1e-10, "frame {n}");
    }
}
