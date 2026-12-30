use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_fixtures::{assert_close, impulse, noise, sine};
use tutti_dsp_window::{CosineWindow, Window};
use tutti_units::{Hz, SampleRate, Samples, StretchFactor, Tail};

use super::*;
use crate::testing::{RATE, measured_frequency};
use crate::{FftFloat, HopSize, StftGeometry, WindowLength};

fn geometry(length: usize, hop: usize, window: CosineWindow) -> ColaGeometry {
    ColaGeometry::try_from(
        StftGeometry::new(
            SampleRate::new(RATE).unwrap(),
            WindowLength::new(Samples::new(length)).unwrap(),
            HopSize::new(Samples::new(hop)).unwrap(),
        )
        .with_window(window),
    )
    .unwrap()
}

fn stretch(factor: f64) -> StretchFactor {
    StretchFactor::new(factor).unwrap()
}

/// Runs `input` through `vocoder` in `block` output frames per call, pulling each block's input
/// with `input_needed`, until `frames` output frames are written. Returns the output.
fn pull<F: Float + FftFloat>(
    vocoder: &mut PhaseVocoder<F>,
    input: &[F],
    frames: usize,
    block: usize,
) -> Vec<F> {
    let mut output = vec![F::ZERO; frames];
    let mut taken = 0;
    for chunk in output.chunks_mut(block) {
        let needed = vocoder.input_needed(Samples::new(chunk.len())).get();
        let end = (taken + needed).min(input.len());
        let counts = vocoder
            .process(Planes::mono(&input[taken..end]), PlanesMut::mono(chunk))
            .unwrap();
        taken += counts.consumed.get();
    }
    output
}

const WINDOWS: [CosineWindow; 5] = [
    CosineWindow::RECTANGULAR,
    CosineWindow::HANN,
    CosineWindow::HAMMING,
    CosineWindow::BLACKMAN,
    CosineWindow::BLACKMAN_HARRIS,
];

/// Smith's overlap-add: at unity, analysis then synthesis with a window that is constant-overlap-add
/// at the hop returns the input after the latency, for every window at its own overlap and at
/// twice and four times it. The oracle is the input itself; the tolerance is `1e-10` in `f64`
/// (rounding of the FFT and the phase rotation is about `1e-14`) and `5e-5` in `f32`.
#[test]
fn at_unity_the_output_is_the_input_after_the_latency() {
    let length = 256;
    let input = noise(3_000, 1);
    let narrow: Vec<f32> = input.iter().map(|&x| x as f32).collect();
    for window in WINDOWS {
        let overlap = window.cola_overlap();
        for hop in [length / overlap, length / overlap / 2, length / overlap / 4] {
            if hop == 0 {
                continue;
            }
            let mut vocoder =
                PhaseVocoder::<f64>::new(ChannelCount::MONO, geometry(length, hop, window));
            let latency = vocoder.latency().get().get();
            assert_eq!(latency, length);
            let output = pull(&mut vocoder, &input, input.len(), 100);
            assert_close(&output[latency..], &input[..input.len() - latency], 1e-10);
            // Before the first input arrives the output is the silence that led the stream.
            // The transform's rounding leaves under 1e-10 of it.
            assert_close(&output[..latency], &vec![0.0; latency], 1e-10);

            let mut vocoder =
                PhaseVocoder::<f32>::new(ChannelCount::MONO, geometry(length, hop, window));
            let output = pull(&mut vocoder, &narrow, narrow.len(), 100);
            assert_close(&output[latency..], &narrow[..narrow.len() - latency], 5e-5);
        }
    }
}

/// An impulse is out `latency` frames late and nowhere else: the reported latency, exactly.
#[test]
fn an_impulse_is_out_after_the_reported_latency() {
    let geometry = geometry(512, 128, CosineWindow::HANN);
    let mut vocoder = PhaseVocoder::<f64>::new(ChannelCount::MONO, geometry);
    let latency = vocoder.latency().get().get();
    let mut input = impulse::<f64>(2_048);
    input[300] = 0.5;
    let output = pull(&mut vocoder, &input, 2_048, 2_048);
    assert!((output[latency] - 1.0).abs() < 1e-10);
    assert!((output[latency + 300] - 0.5).abs() < 1e-10);
    let strays = output
        .iter()
        .enumerate()
        .filter(|&(n, _)| n != latency && n != latency + 300)
        .map(|(_, y)| y.abs())
        .fold(0.0, f64::max);
    assert!(strays < 1e-10, "largest stray {strays}");
}

/// The phase vocoder's instantaneous frequency: a sine between two bins keeps its frequency at
/// every stretch (the oracle is the sine's own frequency, `40.37` bins), and keeps its amplitude
/// (rms `1 / sqrt 2`). The frequency is read off the output by the phase-difference estimator
/// above; the bin spacing is 46.9 Hz and the figure is within 0.01 bin (0.5 Hz). The output of a
/// pure sine has no energy but the sine's, so the amplitude is read from the rms to 1%.
#[test]
fn a_sine_between_bins_keeps_its_frequency_and_amplitude_when_stretched() {
    let length = 1_024;
    let hop = 256;
    let frequency = Hz::new(40.37 * RATE / length as f64);
    let input = sine(40_000, frequency, SampleRate::new(RATE).unwrap());
    for factor in [0.5, 0.75, 1.0, 1.5, 2.0, 4.0] {
        let mut vocoder = PhaseVocoder::<f64>::new(
            ChannelCount::MONO,
            geometry(length, hop, CosineWindow::HANN),
        );
        vocoder.retarget(stretch(factor));
        let frames = 12_000;
        let output = pull(&mut vocoder, &input, frames, 512);
        // Past the window's fill and the first frames.
        let steady = &output[4 * length..frames - 2 * length];
        let found = measured_frequency(steady, length, 64);
        let bin_width = RATE / length as f64;
        assert!(
            (found - frequency.get()).abs() < 0.01 * bin_width,
            "stretch {factor}: {found} Hz for {} Hz",
            frequency.get()
        );
        let rms = (steady.iter().map(|y| y * y).sum::<f64>() / steady.len() as f64).sqrt();
        assert!(
            (rms - 0.5f64.sqrt()).abs() < 0.01 * 0.5f64.sqrt(),
            "stretch {factor}: rms {rms}"
        );
    }
}

/// Over a long run the stream takes `output / stretch` input frames, to within one window (the
/// frames given and the frame in flight); the pitch does not enter.
#[test]
fn the_input_a_stream_takes_is_the_output_over_the_stretch() {
    let length = 512;
    let input = noise(40_000, 3);
    for factor in [0.25, 0.5, 1.0, 1.5, 3.0, 4.0] {
        let mut vocoder = PhaseVocoder::<f64>::new(
            ChannelCount::MONO,
            geometry(length, 128, CosineWindow::HANN),
        );
        vocoder.retarget(stretch(factor));
        let (mut consumed, mut produced) = (0usize, 0usize);
        let mut out = vec![0.0; 256];
        while produced < 8_192 {
            let needed = vocoder.input_needed(Samples::new(256)).get();
            let counts = vocoder
                .process(
                    Planes::mono(&input[consumed..consumed + needed]),
                    PlanesMut::mono(&mut out),
                )
                .unwrap();
            consumed += counts.consumed.get();
            produced += counts.produced.get();
        }
        let expected = produced as f64 / factor;
        assert!(
            (consumed as f64 - expected).abs() <= length as f64,
            "stretch {factor}: took {consumed}, expected {expected}"
        );
    }
}

/// `input_needed` is exact: given that many frames the call fills its output, and given one
/// fewer it does not. The shorter call runs on a vocoder replayed to the same point.
#[test]
fn input_needed_is_the_least_input_that_fills_the_output() {
    let input = noise(8_000, 5);
    let blocks = [37, 64, 100, 5, 256, 1, 90];
    for factor in [0.5, 1.0, 1.7] {
        let fresh = || {
            let mut vocoder =
                PhaseVocoder::<f64>::new(ChannelCount::MONO, geometry(256, 64, CosineWindow::HANN));
            vocoder.retarget(stretch(factor));
            vocoder
        };
        let mut vocoder = fresh();
        let mut taken = 0;
        for (i, &block) in blocks.iter().enumerate() {
            let needed = vocoder.input_needed(Samples::new(block)).get();
            if needed > 0 {
                // Replay the blocks before this one on a new vocoder, then give it one frame less.
                let mut replay = fresh();
                let mut at = 0;
                for &earlier in &blocks[..i] {
                    let n = replay.input_needed(Samples::new(earlier)).get();
                    let mut out = vec![0.0; earlier];
                    replay
                        .process(Planes::mono(&input[at..at + n]), PlanesMut::mono(&mut out))
                        .unwrap();
                    at += n;
                }
                let mut out = vec![0.0; block];
                let counts = replay
                    .process(
                        Planes::mono(&input[taken..taken + needed - 1]),
                        PlanesMut::mono(&mut out),
                    )
                    .unwrap();
                assert!(
                    counts.produced.get() < block,
                    "stretch {factor}: {needed} is not least"
                );
            }
            let mut out = vec![0.0; block];
            let counts = vocoder
                .process(
                    Planes::mono(&input[taken..taken + needed]),
                    PlanesMut::mono(&mut out),
                )
                .unwrap();
            assert_eq!(
                counts.produced.get(),
                block,
                "stretch {factor} block {block}"
            );
            assert_eq!(counts.consumed.get(), needed);
            taken += needed;
        }
    }
}

/// The output does not depend on how the stream is cut: any block size, and any cut of the input,
/// gives the bits of one call, at unity and stretched.
#[test]
fn any_cut_of_the_stream_renders_the_same_bits() {
    let input = noise(6_000, 7);
    for factor in [1.0, 0.6, 1.9] {
        let render = |block: usize| {
            let mut vocoder =
                PhaseVocoder::<f64>::new(ChannelCount::MONO, geometry(256, 64, CosineWindow::HANN));
            vocoder.retarget(stretch(factor));
            pull(&mut vocoder, &input, 3_000, block)
        };
        let whole = render(3_000);
        for block in [1, 7, 64, 100, 333, 1_024] {
            assert_eq!(render(block), whole, "stretch {factor}, block {block}");
        }
    }
    // The input too: given all at once, in odd pieces, or a frame at a time, at unity.
    let run = |piece: usize| {
        let mut vocoder =
            PhaseVocoder::<f64>::new(ChannelCount::MONO, geometry(256, 64, CosineWindow::HANN));
        let mut output = vec![0.0; 2_000];
        for (i, chunk) in output.chunks_mut(piece).enumerate() {
            let from = i * piece;
            let counts = vocoder
                .process(
                    Planes::mono(&input[from..from + chunk.len()]),
                    PlanesMut::mono(chunk),
                )
                .unwrap();
            assert_eq!(counts.produced.get(), chunk.len());
        }
        output
    };
    let whole = run(2_000);
    for piece in [1, 13, 500] {
        assert_eq!(run(piece), whole, "piece {piece}");
    }
}

/// A stretch changed mid-stream keeps the sine continuous: no NaN, and the amplitude holds.
#[test]
fn a_stretch_changed_mid_stream_keeps_the_amplitude() {
    let length = 1_024;
    let input = sine(60_000, Hz::new(1_900.0), SampleRate::new(RATE).unwrap());
    let mut vocoder = PhaseVocoder::<f64>::new(
        ChannelCount::MONO,
        geometry(length, 256, CosineWindow::HANN),
    );
    let mut taken = 0;
    let mut output = Vec::new();
    for (i, block) in std::iter::repeat_n(256, 80).enumerate() {
        vocoder.retarget(stretch(1.0 + (i % 20) as f64 * 0.1));
        let needed = vocoder.input_needed(Samples::new(block)).get();
        let mut out = vec![0.0; block];
        let counts = vocoder
            .process(
                Planes::mono(&input[taken..taken + needed]),
                PlanesMut::mono(&mut out),
            )
            .unwrap();
        taken += counts.consumed.get();
        output.extend(out);
    }
    let steady = &output[4 * length..];
    assert!(steady.iter().all(|y| y.is_finite()));
    let peak = steady.iter().fold(0.0f64, |m, y| m.max(y.abs()));
    assert!((peak - 1.0).abs() < 0.05, "peak {peak}");
}

/// Channels share one phase solution: identical channels stay identical bit for bit, and a channel
/// that is a scaled copy of another is that scaled copy (the rotation is one complex number per
/// bin for every channel), to rounding.
#[test]
fn channels_share_one_phase_solution() {
    let frames = 6_000;
    let one = noise(frames, 11);
    let mut planar = one.clone();
    planar.extend(one.iter().map(|&x| 0.25 * x));
    let mut vocoder =
        PhaseVocoder::<f64>::new(ChannelCount::STEREO, geometry(512, 128, CosineWindow::HANN));
    vocoder.retarget(stretch(1.4));
    let needed = vocoder.input_needed(Samples::new(frames)).get();
    let mut out = vec![0.0; 2 * frames];
    let counts = vocoder
        .process(
            Planes::with_stride(
                &planar,
                ChannelCount::STEREO,
                Samples::new(needed),
                Samples::new(frames),
            )
            .unwrap(),
            PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
    assert_eq!(counts.produced.get(), frames);
    let (left, right) = out.split_at(frames);
    let quarter: Vec<f64> = left.iter().map(|&y| 0.25 * y).collect();
    assert_close(right, &quarter, 1e-12);

    let mut same = one.clone();
    same.extend(one.iter());
    let mut vocoder =
        PhaseVocoder::<f64>::new(ChannelCount::STEREO, geometry(512, 128, CosineWindow::HANN));
    vocoder.retarget(stretch(1.4));
    let mut out = vec![0.0; 2 * frames];
    vocoder
        .process(
            Planes::with_stride(
                &same,
                ChannelCount::STEREO,
                Samples::new(needed),
                Samples::new(frames),
            )
            .unwrap(),
            PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
    assert_eq!(&out[..frames], &out[frames..]);
}

/// A view of another width than the stream's is refused by name, before anything is read or written,
/// by the vocoder, the shifter and the transform under them.
#[test]
fn a_view_of_another_width_is_refused_and_changes_nothing() {
    use crate::{PitchShifter, Stft};
    let input = noise(3_000, 13);
    let g = geometry(256, 64, CosineWindow::HANN);
    let (mono, stereo) = (ChannelCount::MONO, ChannelCount::STEREO);
    let narrow_in = Planes::mono(&input[..2_000]);
    let input_mismatch = BlockMismatch::Input {
        expected: stereo,
        found: mono,
    };
    let output_mismatch = BlockMismatch::Output {
        expected: mono,
        found: stereo,
    };
    let mut wide_out = vec![1.0; 2 * 2_000];

    let mut vocoder = PhaseVocoder::<f64>::new(stereo, g);
    assert_eq!(vocoder.width(), stereo);
    let mut out = vec![1.0; 2 * 2_000];
    assert_eq!(
        vocoder.process(narrow_in, PlanesMut::new(&mut out, stereo).unwrap()),
        Err(input_mismatch)
    );
    assert_eq!(
        vocoder.discard(narrow_in, Samples::new(100)),
        Err(input_mismatch)
    );
    assert_eq!(
        vocoder.finish(PlanesMut::mono(&mut out[..2_000])),
        Err(BlockMismatch::Output {
            expected: stereo,
            found: mono
        })
    );
    assert!(out.iter().all(|&y| y == 1.0), "nothing was written");

    let mut vocoder = PhaseVocoder::<f64>::new(mono, g);
    assert_eq!(
        vocoder.process(narrow_in, PlanesMut::new(&mut wide_out, stereo).unwrap()),
        Err(output_mismatch)
    );
    assert_eq!(
        vocoder.finish(PlanesMut::new(&mut wide_out, stereo).unwrap()),
        Err(output_mismatch)
    );

    let mut shifter = PitchShifter::<f64>::new(stereo, g);
    assert_eq!(shifter.width(), stereo);
    assert_eq!(
        shifter.process(narrow_in, PlanesMut::new(&mut out, stereo).unwrap()),
        Err(input_mismatch)
    );
    assert_eq!(
        shifter.discard(narrow_in, Samples::new(100)),
        Err(input_mismatch)
    );
    assert_eq!(
        shifter.finish(PlanesMut::mono(&mut out[..2_000])),
        Err(BlockMismatch::Output {
            expected: stereo,
            found: mono
        })
    );

    let mut stft = Stft::<f64>::new(stereo, g);
    assert_eq!(stft.width(), stereo);
    assert_eq!(
        stft.process(
            narrow_in,
            PlanesMut::new(&mut out, stereo).unwrap(),
            |_, _| {}
        ),
        Err(input_mismatch)
    );
    assert_eq!(
        stft.discard(narrow_in, Samples::new(100), |_, _| {}),
        Err(input_mismatch)
    );
    assert_eq!(
        stft.finish(PlanesMut::mono(&mut out[..2_000]), |_, _| {}),
        Err(BlockMismatch::Output {
            expected: stereo,
            found: mono
        })
    );
    assert!(out.iter().all(|&y| y == 1.0), "nothing was written");
}

/// A call short of input writes as far as the input reaches and is silent after; it takes all it
/// was given.
#[test]
fn a_starved_call_writes_as_far_as_the_input_reaches() {
    let g = geometry(256, 64, CosineWindow::HANN);
    let mut vocoder = PhaseVocoder::<f64>::new(ChannelCount::MONO, g);
    let input = noise(100, 17);
    let mut out = vec![1.0; 1_000];
    let counts = vocoder
        .process(Planes::mono(&input), PlanesMut::mono(&mut out))
        .unwrap();
    assert_eq!(counts.consumed.get(), 100);
    let produced = counts.produced.get();
    assert!(produced > 0 && produced < 1_000, "{produced}");
    assert!(out[produced..].iter().all(|&y| y == 0.0));
    // With no input there is nothing to take and the first window's worth of silence is not yet out.
    let none = vocoder
        .process(Planes::mono(&[]), PlanesMut::mono(&mut out))
        .unwrap();
    assert_eq!(none.consumed.get(), 0);
}

/// `reset` leaves the frames on the samples they were on: after silence, one that was reset renders
/// the bits of one that ran on.
#[test]
fn reset_keeps_the_frames_on_their_samples() {
    let heard = noise(2_001, 19);
    let g = geometry(256, 64, CosineWindow::HANN);
    let fed = |vocoder: &mut PhaseVocoder<f64>| pull(vocoder, &heard, 1_900, 100);
    let mut ran = PhaseVocoder::<f64>::new(ChannelCount::MONO, g);
    let mut cleared = PhaseVocoder::<f64>::new(ChannelCount::MONO, g);
    fed(&mut ran);
    fed(&mut cleared);
    cleared.reset();
    for vocoder in [&mut ran, &mut cleared] {
        pull(vocoder, &[0.0; 4_000], 4_000, 100);
    }
    assert_eq!(fed(&mut cleared), fed(&mut ran));
}

/// `restart` returns a vocoder to a new one's stream at the stretch in force.
#[test]
fn restart_starts_a_new_stream() {
    let input = noise(4_000, 19);
    let g = geometry(256, 64, CosineWindow::HANN);
    let mut vocoder = PhaseVocoder::<f64>::new(ChannelCount::MONO, g);
    vocoder.retarget(stretch(1.3));
    let first = pull(&mut vocoder, &input, 2_000, 128);
    vocoder.restart();
    assert_eq!(vocoder.stretch(), stretch(1.3));
    assert_eq!(pull(&mut vocoder, &input, 2_000, 128), first);
}

/// A NaN or an infinity in the input reaches the output for the frames whose windows hold it and
/// does not latch: after them a block of silence renders the bits of a new vocoder's.
#[test]
fn a_non_finite_input_does_not_latch() {
    let g = geometry(256, 64, CosineWindow::HANN);
    for (poison, name) in [
        (f64::NAN, "NaN"),
        (f64::INFINITY, "inf"),
        (f64::NEG_INFINITY, "-inf"),
    ] {
        for factor in [1.0, 1.5] {
            let mut input = noise(2_000, 23);
            input[700] = poison;
            input.extend(std::iter::repeat_n(0.0, 4_000));
            let mut vocoder = PhaseVocoder::<f64>::new(ChannelCount::MONO, g);
            vocoder.retarget(stretch(factor));
            let output = pull(&mut vocoder, &input, 5_000, 128);
            assert!(
                output.iter().any(|y| !y.is_finite()),
                "{name}: the poison is passed on"
            );
            let first_poisoned = output.iter().position(|y| !y.is_finite()).unwrap();
            assert!(
                first_poisoned >= 700,
                "{name}: nothing before the sample that holds it"
            );
            // The last output frame it reaches is the end of the last window that holds it: the
            // sample is frame 956 of the stream (after the window of silence), the windows that
            // hold it start at or before it, and a stretch carries the output out by its factor.
            // The phase history of that frame is forgotten, so no frame after it is poisoned.
            let last_poisoned = output.iter().rposition(|y| !y.is_finite()).unwrap();
            let bound = (factor * 956.0) as usize + 256 + 8;
            assert!(
                last_poisoned < bound,
                "{name}: poison out to {last_poisoned}, past {bound}"
            );
            // Past the windows that contained it (and the stretch of the output) the output is the
            // silence a new vocoder gives.
            let clean = &output[4_000..];
            let mut fresh = PhaseVocoder::<f64>::new(ChannelCount::MONO, g);
            fresh.retarget(stretch(factor));
            let expected = pull(&mut fresh, &vec![0.0; 6_000], 5_000, 128);
            assert_eq!(clean, &expected[4_000..], "{name} at stretch {factor}");
        }
    }
}

/// The vocoder is generic over the float: the sine's frequency survives in `f32` too, to the
/// precision of the width.
#[test]
fn the_vocoder_runs_in_f32() {
    let length = 1_024;
    let frequency = Hz::new(40.37 * RATE / length as f64);
    let input: Vec<f32> = sine(30_000, frequency, SampleRate::new(RATE).unwrap())
        .iter()
        .map(|&x| x as f32)
        .collect();
    let mut vocoder = PhaseVocoder::<f32>::new(
        ChannelCount::MONO,
        geometry(length, 256, CosineWindow::HANN),
    );
    vocoder.retarget(stretch(1.5));
    let output = pull(&mut vocoder, &input, 10_000, 512);
    let steady: Vec<f64> = output[4 * length..8 * length]
        .iter()
        .map(|&y| f64::from(y))
        .collect();
    let found = measured_frequency(&steady, length, 64);
    assert!(
        (found - frequency.get()).abs() < 0.02 * RATE / length as f64,
        "{found}"
    );
}

/// `input_needed` exceeds `output / stretch` by at most `min(4 hop, window) + 1` frames (the
/// documented bound: the frame in flight sits up to a hop of output behind the position, which is
/// at most `4 hop` of input at the stretch of 0.25), at any stretch and across changes of stretch
/// between calls. A random walk of stretch and block sizes, 1000 calls; the seed is fixed. The
/// walk reaches more than half the bound, so the bound is not slack.
#[test]
fn input_needed_exceeds_the_output_over_the_stretch_by_at_most_a_window_and_a_frame() {
    let length = 512;
    let input = noise(2_000_000, 11);
    let mut seed = 99u64;
    let mut next = move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as f64 / (1u64 << 31) as f64
    };
    for hop in [64, 128] {
        let mut vocoder = PhaseVocoder::<f64>::new(
            ChannelCount::MONO,
            geometry(length, hop, CosineWindow::HANN),
        );
        let (mut taken, mut worst) = (0usize, f64::MIN);
        for call in 0..1_000 {
            let factor = 0.25 * 16f64.powf(next());
            vocoder.retarget(stretch(factor));
            let block = 1 + (next() * 700.0) as usize;
            let needed = vocoder.input_needed(Samples::new(block)).get();
            let excess = needed as f64 - block as f64 / factor;
            worst = worst.max(excess);
            assert!(
                excess <= (length.min(4 * hop) + 1) as f64,
                "hop {hop} call {call}: stretch {factor}, {block} frames take {needed}"
            );
            let mut out = vec![0.0; block];
            let counts = vocoder
                .process(
                    Planes::mono(&input[taken..taken + needed]),
                    PlanesMut::mono(&mut out),
                )
                .unwrap();
            assert_eq!(counts.produced.get(), block);
            taken += counts.consumed.get();
        }
        assert!(
            worst > 0.5 * length.min(4 * hop) as f64,
            "hop {hop}: the worst excess {worst} is far below the bound"
        );
    }
}

/// A window of the geometry's hop that is a large part of the window cannot step through the input
/// by more than the window: a rectangular window at a hop of its length reads a stretch under 1 as
/// 1, so a stream takes as much input as it gives; a Hann window at a quarter hop never reaches the
/// hold and takes `output / stretch`.
#[test]
fn a_step_past_the_window_is_clamped_to_the_window() {
    let run = |window: CosineWindow, hop: usize, factor: f64| {
        let mut vocoder = PhaseVocoder::<f64>::new(ChannelCount::MONO, geometry(256, hop, window));
        vocoder.retarget(stretch(factor));
        let input = noise(80_000, 2);
        let mut taken = 0;
        for _ in 0..20 {
            let needed = vocoder.input_needed(Samples::new(500)).get();
            let mut out = vec![0.0; 500];
            let counts = vocoder
                .process(
                    Planes::mono(&input[taken..taken + needed]),
                    PlanesMut::mono(&mut out),
                )
                .unwrap();
            assert_eq!(counts.produced.get(), 500);
            taken += counts.consumed.get();
        }
        taken as f64 / 10_000.0
    };
    let ratio = run(CosineWindow::RECTANGULAR, 256, 0.5);
    assert!(
        (ratio - 1.0).abs() < 0.1,
        "at {ratio} input frames per output frame"
    );
    let free = run(CosineWindow::HANN, 64, 0.25);
    assert!(
        (free - 4.0).abs() < 0.2,
        "{free} input frames per output frame at stretch 0.25"
    );
}

/// At a stretch the last window of the input comes out of a finish, and the finish is the stream fed
/// a window of silence: its frames are those of a stream given the input and then zeros, bit for bit.
#[test]
fn a_flush_at_a_stretch_is_the_stream_fed_silence() {
    for factor in [0.6, 1.0, 1.7, 4.0] {
        let input = sine(2_500, Hz::new(1_900.0), SampleRate::new(RATE).unwrap());
        let fresh_vocoder = || {
            let mut vocoder =
                PhaseVocoder::<f64>::new(ChannelCount::MONO, geometry(256, 64, CosineWindow::HANN));
            vocoder.retarget(stretch(factor));
            vocoder
        };
        let mut ended = fresh_vocoder();
        let (mut head, mut taken) = (Vec::new(), 0);
        while taken < input.len() {
            let needed = ended
                .input_needed(Samples::new(100))
                .get()
                .min(input.len() - taken);
            let mut out = vec![0.0; 100];
            let counts = ended
                .process(
                    Planes::mono(&input[taken..taken + needed]),
                    PlanesMut::mono(&mut out),
                )
                .unwrap();
            taken += counts.consumed.get();
            head.extend_from_slice(&out[..counts.produced.get()]);
        }
        let finish_len = ended.finish_len().get();
        let mut tail = vec![0.0; finish_len];
        assert_eq!(
            ended.finish(PlanesMut::mono(&mut tail)).unwrap().get(),
            finish_len
        );
        assert!(finish_len > 0);

        let mut padded = fresh_vocoder();
        let mut with_zeros = input.clone();
        with_zeros.extend(std::iter::repeat_n(0.0, 256));
        let mut whole = vec![0.0; head.len() + finish_len];
        let counts = padded
            .process(Planes::mono(&with_zeros), PlanesMut::mono(&mut whole))
            .unwrap();
        assert_eq!(counts.produced.get(), whole.len(), "stretch {factor}");
        assert_eq!(&whole[..head.len()], &head[..], "stretch {factor}");
        assert_eq!(&whole[head.len()..], &tail[..], "stretch {factor}");
    }
}

/// A stream started at its history has no silence ahead: output frame `k` is input frame `k` from one window on,
/// and the first window is the ramp of frames that began before the input did.
#[test]
fn a_seated_stream_is_the_input_from_the_first_frame_on() {
    let length = 256;
    let input = noise(3_000, 14);
    let mut vocoder =
        PhaseVocoder::<f64>::new(ChannelCount::MONO, geometry(length, 64, CosineWindow::HANN));
    vocoder.start_at_history();
    let mut output = vec![0.0; 2_000];
    let needed = vocoder.input_needed(Samples::new(2_000)).get();
    let counts = vocoder
        .process(Planes::mono(&input[..needed]), PlanesMut::mono(&mut output))
        .unwrap();
    assert_eq!(counts.produced.get(), 2_000);
    assert_close(&output[length..], &input[length..2_000], 1e-10);
    let ramp = (0..length)
        .map(|n| (output[n] - input[n]).abs())
        .fold(0.0, f64::max);
    assert!(
        ramp > 0.1,
        "the first window is a ramp, off the input by {ramp}"
    );
}

/// `discard` leaves the stream as `process` would: the same counts, and, a window on, the same
/// bits, at unity and stretched. The phase history is the one thing that cannot be rebuilt
/// from the output, so equal bits are the proof that it advanced as if the frames had been
/// synthesised. The window right after the discard is short of the overlap-add the discarded
/// frames would have added.
#[test]
fn discard_leaves_the_stream_as_process_would_a_window_on() {
    let (length, hop, discarded) = (512, 128, 1_024);
    let input = noise(40_000, 15);
    for factor in [1.0, 1.5, 0.7] {
        let fresh_vocoder = || {
            let mut vocoder = PhaseVocoder::<f64>::new(
                ChannelCount::MONO,
                geometry(length, hop, CosineWindow::HANN),
            );
            vocoder.start_at_history();
            vocoder.retarget(stretch(factor));
            vocoder
        };
        let total = 6_000;
        let run = |discard: bool| {
            let mut vocoder = fresh_vocoder();
            let mut out = vec![0.0; total];
            let needed = vocoder.input_needed(Samples::new(discarded)).get();
            let first = if discard {
                vocoder
                    .discard(Planes::mono(&input[..needed]), Samples::new(discarded))
                    .unwrap()
            } else {
                vocoder
                    .process(
                        Planes::mono(&input[..needed]),
                        PlanesMut::mono(&mut out[..discarded]),
                    )
                    .unwrap()
            };
            assert_eq!(first.produced.get(), discarded);
            let rest = total - discarded;
            let more = vocoder.input_needed(Samples::new(rest)).get();
            let at = first.consumed.get();
            let second = vocoder
                .process(
                    Planes::mono(&input[at..at + more]),
                    PlanesMut::mono(&mut out[discarded..]),
                )
                .unwrap();
            assert_eq!(second.produced.get(), rest);
            (first, second, out)
        };
        let (kept_first, kept_second, kept) = run(false);
        let (dropped_first, dropped_second, dropped) = run(true);
        assert_eq!(dropped_first, kept_first, "stretch {factor}");
        assert_eq!(dropped_second, kept_second, "stretch {factor}");
        assert_eq!(
            &dropped[discarded + length..],
            &kept[discarded + length..],
            "stretch {factor}"
        );
        let short = (discarded..discarded + length - hop)
            .map(|n| (dropped[n] - kept[n]).abs())
            .fold(0.0, f64::max);
        assert!(
            short > 1e-3,
            "stretch {factor}: the discarded frames left the overlap-add whole"
        );
    }
}

/// The response of a unit impulse at input frame `at` through a vocoder at `factor`: the output,
/// and the output frame the clock reaches the impulse on, `factor * (latency + at)` rounded up.
fn vocoder_response(
    geometry: ColaGeometry,
    factor: f64,
    at: usize,
) -> (Vec<f64>, usize, PhaseVocoder<f64>) {
    let mut vocoder = PhaseVocoder::<f64>::new(ChannelCount::MONO, geometry);
    vocoder.retarget(stretch(factor));
    let length = geometry.length().get();
    let landing = (factor * (vocoder.latency().get().get() + at) as f64).ceil() as usize;
    let frames = landing + 4 * length;
    let mut input = vec![0.0; (frames as f64 / factor) as usize + 4 * length];
    input[at] = 1.0;
    (pull(&mut vocoder, &input, frames, 29), landing, vocoder)
}

/// The ring-out is a ceiling that holds: an impulse's response is exactly zero past `tail` frames
/// beyond the output frame the clock reaches it on (`stretch * (latency + at)`, rounded up), at
/// every stretch of the range and every position against the hop grid; `tail` is a window less one
/// to a stretch of 2 and a frame more beyond, which is the clock's rounding. It is not slack: from
/// a stretch of 0.5 up (other than unity, where the vocoder returns the impulse alone) the response
/// comes within six frames of it.
#[test]
fn a_vocoders_impulse_response_is_exactly_zero_past_the_tail() {
    let (length, hop) = (64, 16);
    for (window, factor) in [CosineWindow::HANN, CosineWindow::RECTANGULAR]
        .into_iter()
        .flat_map(|window| [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0].map(|factor| (window, factor)))
    {
        let geometry = geometry(length, hop, window);
        let mut furthest = 0;
        let mut ceiling = 0;
        for at in 0..3 * hop {
            let (out, landing, vocoder) = vocoder_response(geometry, factor, at);
            let Tail::Finite(tail) = vocoder.tail() else {
                panic!("a finite tail");
            };
            let tail = tail.get();
            ceiling = tail;
            assert!(
                out[landing + tail + 1..].iter().all(|&y| y == 0.0),
                "{window:?}, stretch {factor}, impulse at {at}: output past the tail"
            );
            // A Hann window gives an impulse on a frame's first sample no weight: no response.
            if let Some(last) = out.iter().rposition(|&y| y.abs() > 1e-12) {
                furthest = furthest.max(last.saturating_sub(landing));
            }
        }
        // At unity the rotation is the identity and the impulse comes out alone; at a stretch of
        // 0.25 each frame steps a whole window and the response stays within it. Elsewhere the
        // response comes within a few frames of the ceiling.
        if factor == 1.0 {
            assert_eq!(furthest, 0);
        } else if factor > 0.25 {
            assert!(
                furthest + 6 >= ceiling,
                "stretch {factor}: the response ends {furthest} frames past the landing"
            );
        }
    }
}

/// At unity the vocoder's ring-out is the transform's.
#[test]
fn at_unity_the_vocoders_tail_is_the_transforms() {
    let geometry = geometry(64, 16, CosineWindow::HANN);
    let vocoder = PhaseVocoder::<f64>::new(ChannelCount::MONO, geometry);
    assert_eq!(
        vocoder.tail(),
        crate::Stft::<f64>::new(ChannelCount::MONO, geometry).tail()
    );
}
