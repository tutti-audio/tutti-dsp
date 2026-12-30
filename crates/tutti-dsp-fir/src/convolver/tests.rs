use tutti_buffers::PlanesMut;
use tutti_dsp_fixtures::{assert_tail_covers_worst_input, noise, ring_longest_input};
use tutti_units::{Db, SampleRate};

use super::*;
use crate::{ConvolveError, ResponseRefused, Responses};
use tutti_buffers::BlockMismatch;
use tutti_dsp_fixtures::convolve;

fn impulse_response(len: usize) -> Vec<f64> {
    noise(len, 11)
}

fn spectra<F: Float + FftFloat>(
    h: &[f64],
    partition: usize,
    zero_latency: bool,
) -> Arc<PartitionedResponse<F>> {
    let h: Vec<F> = h.iter().map(|&t| F::from_design(t)).collect();
    let part = Samples::new(partition);
    let planes = Planes::mono(&h);
    Arc::new(if zero_latency {
        PartitionedResponse::zero_latency(&planes, SampleRate::HZ_48000, part).unwrap()
    } else {
        PartitionedResponse::new(&planes, SampleRate::HZ_48000, part).unwrap()
    })
}

/// `x` through `convolver`, over `responses`, in calls of `block` frames (the last shorter).
fn run<'a, F: Float + FftFloat>(
    convolver: &mut Convolver<F>,
    responses: impl Into<Responses<'a, PartitionedResponse<F>>>,
    x: &[F],
    block: usize,
) -> Vec<F> {
    let responses = responses.into();
    let mut y = vec![F::ZERO; x.len()];
    for (xs, ys) in x.chunks(block).zip(y.chunks_mut(block)) {
        let mut b = Block::new(Planes::mono(xs), PlanesMut::mono(ys)).unwrap();
        convolver.process(responses, &mut b).unwrap();
    }
    y
}

/// A fresh mono convolver on `response`, run over `x` in one call.
fn fresh(response: &PartitionedResponse<f64>, x: &[f64]) -> Vec<f64> {
    let mut c = Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, response).unwrap();
    run(&mut c, response, x, x.len())
}

fn assert_within(got: &[f64], want: &[f64], tolerance: f64) {
    assert_eq!(got.len(), want.len());
    for (n, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tolerance, "frame {n}: {g} vs {w}");
    }
}

/// The convolution theorem: the partitioned FFT convolution equals the direct sum, for responses
/// shorter than, equal to, one over and many times the partition, and for partitions that are not
/// powers of two. In `f64` the two agree to `1e-12`: the transforms' rounding is a few epsilon
/// of the signal's sum of `L` products.
#[test]
fn fft_convolution_equals_direct_summation_in_f64() {
    let x = noise(700, 5);
    for partition in [1, 4, 5, 64] {
        for len in [1, 3, partition, partition + 1, 3 * partition + 5, 300] {
            let h = impulse_response(len);
            let want = convolve(&x, &h);
            let s = spectra(&h, partition, false);
            let mut c =
                Convolver::<f64>::new(ChannelCount::MONO, SampleRate::HZ_48000, &s).unwrap();
            let got = run(&mut c, &s, &x, 97);
            // Latency: the output at frame n is the convolution at frame n - partition.
            assert!(got[..partition].iter().all(|&y| y == 0.0));
            assert_within(&got[partition..], &want[..x.len() - partition], 1e-12);
        }
    }
}

#[test]
fn zero_latency_convolution_equals_direct_summation() {
    let x = noise(700, 6);
    for partition in [1, 4, 5, 64] {
        for len in [1, 3, partition, partition + 1, 3 * partition + 5, 300] {
            let h = impulse_response(len);
            let s = spectra(&h, partition, true);
            let mut c =
                Convolver::<f64>::new(ChannelCount::MONO, SampleRate::HZ_48000, &s).unwrap();
            assert_eq!(c.latency(), Latency::ZERO);
            assert_within(&run(&mut c, &s, &x, 41), &convolve(&x, &h), 1e-12);
        }
    }
}

/// In `f32` the figure is the format's: about `1e-6` per product of unit-scale values, so
/// `1e-4` over the sum of 300.
#[test]
fn fft_convolution_equals_direct_summation_in_f32() {
    let x = noise(900, 7);
    let h = impulse_response(300);
    let want = convolve(&x, &h);
    for zero_latency in [false, true] {
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let s = spectra(&h, 64, zero_latency);
        let mut c = Convolver::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, &s).unwrap();
        let got: Vec<f64> = run(&mut c, &s, &x32, 100)
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let lag = if zero_latency { 0 } else { 64 };
        assert_within(&got[lag..], &want[..x.len() - lag], 1e-4);
    }
}

/// The reported latency is the measured delay of the response: the impulse response (an impulse
/// in, the taps out) starts at frame `latency`, whatever it is.
#[test]
fn the_latency_is_the_measured_delay_of_the_response() {
    let h = impulse_response(100);
    for (zero_latency, partition) in [(false, 16), (false, 32), (true, 16)] {
        let s = spectra(&h, partition, zero_latency);
        let c = &mut Convolver::<f64>::new(ChannelCount::MONO, SampleRate::HZ_48000, &s).unwrap();
        let mut x = vec![0.0; 300];
        x[0] = 1.0;
        let y = run(c, &s, &x, 300);
        let latency = c.latency().get().get();
        assert_eq!(latency, if zero_latency { 0 } else { partition });
        assert!(y[..latency].iter().all(|&v| v == 0.0));
        assert_within(&y[latency..latency + 100], &h, 1e-13);
        // With no floor the tail runs to the response's last tap, past the latency.
        assert_eq!(
            s.tail(Db::new(f64::NEG_INFINITY)),
            Tail::Finite(Samples::new(99))
        );
        // ... and the output is silent after it.
        assert!(y[latency + 100..].iter().all(|&v| v.abs() < 1e-13));
    }
}

/// The stream's cut into calls changes nothing: any block size, and a call of one frame, give the
/// same bits.
#[test]
fn the_output_does_not_depend_on_how_the_stream_is_cut() {
    let x = noise(1000, 8);
    let h = impulse_response(250);
    for zero_latency in [false, true] {
        let s = spectra::<f64>(&h, 16, zero_latency);
        let whole = run(
            &mut Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, &s).unwrap(),
            &s,
            &x,
            1000,
        );
        for block in [1, 3, 15, 16, 17, 255] {
            let cut = run(
                &mut Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, &s).unwrap(),
                &s,
                &x,
                block,
            );
            assert_eq!(
                whole.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                cut.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "zero latency {zero_latency}, block {block}"
            );
        }
    }
}

/// A channel is its own: a stereo convolver gives each plane what a mono one gives that signal.
#[test]
fn channels_are_independent() {
    let (left, right) = (noise(300, 9), noise(300, 10));
    let s = spectra::<f64>(&impulse_response(90), 16, false);
    let stereo_in: Vec<f64> = [left.clone(), right.clone()].concat();
    let mut stereo_out = vec![0.0; 600];
    let mut c = Convolver::new(ChannelCount::STEREO, SampleRate::HZ_48000, &s).unwrap();
    let mut b = Block::new(
        Planes::new(&stereo_in, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(&mut stereo_out, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    c.process(&s, &mut b).unwrap();
    assert_eq!(&stereo_out[..300], &fresh(&s, &left)[..]);
    assert_eq!(&stereo_out[300..], &fresh(&s, &right)[..]);
}

#[test]
fn a_block_of_another_width_is_refused() {
    let s = spectra(&impulse_response(8), 4, false);
    let mut c = Convolver::<f32>::new(ChannelCount::STEREO, SampleRate::HZ_48000, &s).unwrap();
    let (x, mut y) = ([0.0f32; 8], [0.0f32; 8]);
    let mut b = Block::new(Planes::mono(&x), PlanesMut::mono(&mut y)).unwrap();
    assert!(matches!(
        c.process(&s, &mut b),
        Err(ConvolveError::Block(BlockMismatch::Input { .. }))
    ));
}

/// `reset` clears the signal and keeps the position in the partition: a convolver that ran sound
/// and was reset is one that ran as many frames of silence, bit for bit, on the frames after.
#[test]
fn a_reset_silences_every_channel_and_keeps_the_response() {
    let x = noise(200, 12);
    let s = spectra::<f64>(&impulse_response(70), 16, true);
    for sound in [17, 61, 333] {
        let mut c = Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, &s).unwrap();
        let mut silent = Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, &s).unwrap();
        run(&mut silent, &s, &vec![0.0; sound], 50);
        let want = run(&mut silent, &s, &x, 50);
        run(&mut c, &s, &noise(sound, 13), 50);
        c.reset();
        assert_eq!(run(&mut c, &s, &x, 50), want, "{sound}");
    }
}

/// A convolution is not recursive: a NaN spreads over the partitions that carry it and leaves with
/// them, so `ir_len + 2 * partition` frames of silence after it return the output to exact silence.
#[test]
fn a_nan_is_not_latched() {
    let (len, partition) = (70, 16);
    for zero_latency in [false, true] {
        let s = spectra(&impulse_response(len), partition, zero_latency);
        let mut c = Convolver::<f64>::new(ChannelCount::MONO, SampleRate::HZ_48000, &s).unwrap();
        let mut x = vec![0.0; 40 + len + 2 * partition];
        x[5] = f64::NAN;
        let y = run(&mut c, &s, &x, 32);
        assert!(y.iter().any(|v| v.is_nan()));
        assert!(y[40 + len + 2 * partition - 1..].iter().all(|&v| v == 0.0));
    }
}

#[test]
fn a_response_that_cannot_be_transformed_is_refused() {
    let h = [1.0f32; 4];
    let stereo = [0.0f32; 8];
    assert_eq!(
        PartitionedResponse::<f32>::new(
            &Planes::new(&stereo, ChannelCount::STEREO).unwrap(),
            SampleRate::HZ_48000,
            Samples::new(4)
        )
        .unwrap_err(),
        PartitionedResponseError::NotMono(ChannelCount::STEREO)
    );
    assert_eq!(
        PartitionedResponse::<f32>::new(
            &Planes::<f32>::mono(&[]),
            SampleRate::HZ_48000,
            Samples::new(4)
        )
        .unwrap_err(),
        PartitionedResponseError::EmptyResponse
    );
    assert_eq!(
        PartitionedResponse::<f32>::new(&Planes::mono(&h), SampleRate::HZ_48000, Samples::new(0))
            .unwrap_err(),
        PartitionedResponseError::EmptyPartition
    );
}

/// A partition past the cap is refused by name before `2 * partition` is computed, `usize::MAX`
/// included; the cap itself builds.
#[test]
fn a_partition_past_the_cap_is_refused() {
    let h = [1.0f32; 4];
    for partition in [MAX_PARTITION + 1, usize::MAX / 2 + 1, usize::MAX] {
        for zero_latency in [false, true] {
            let impulse_response = Planes::mono(&h);
            let got = if zero_latency {
                PartitionedResponse::<f32>::zero_latency(
                    &impulse_response,
                    SampleRate::HZ_48000,
                    Samples::new(partition),
                )
            } else {
                PartitionedResponse::<f32>::new(
                    &impulse_response,
                    SampleRate::HZ_48000,
                    Samples::new(partition),
                )
            };
            assert_eq!(
                got.unwrap_err(),
                PartitionedResponseError::PartitionTooLong {
                    partition: Samples::new(partition),
                    max: Samples::new(MAX_PARTITION)
                }
            );
        }
    }
    let at_cap = PartitionedResponse::<f32>::new(
        &Planes::mono(&h),
        SampleRate::HZ_48000,
        Samples::new(MAX_PARTITION),
    );
    assert_eq!(at_cap.unwrap().partition(), Samples::new(MAX_PARTITION));
}

#[test]
fn the_spectra_report_their_shape() {
    let s = spectra::<f32>(&impulse_response(100), 32, true);
    assert_eq!(s.len(), Samples::new(100));
    assert_eq!(s.partition(), Samples::new(32));
    assert!(s.is_zero_latency());
    assert!(!spectra::<f32>(&impulse_response(100), 32, false).is_zero_latency());
}

/// `x` through `convolver`, which is on `first`, in calls of `block` frames, moved at once to the
/// next of `swaps` (a frame and a response) when the stream reaches its frame, whatever the cut.
fn run_swapping(
    convolver: &mut Convolver<f64>,
    first: &PartitionedResponse<f64>,
    x: &[f64],
    block: usize,
    swaps: &[(usize, Arc<PartitionedResponse<f64>>)],
) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    let mut current = first;
    let mut at = 0;
    let mut next = 0;
    while at < x.len() {
        if let Some((frame, response)) = swaps.get(next)
            && *frame == at
        {
            convolver.fade_to(response, Samples::ZERO).unwrap();
            current = response;
            next += 1;
            continue;
        }
        let stop = swaps.get(next).map_or(x.len(), |(frame, _)| *frame);
        let n = block.min(stop - at);
        let mut b = Block::new(
            Planes::mono(&x[at..at + n]),
            PlanesMut::mono(&mut y[at..at + n]),
        )
        .unwrap();
        convolver.process(current, &mut b).unwrap();
        at += n;
    }
    y
}

/// The output of a convolver whose response was swapped at frame `T`: frame `n` is the convolution of
/// the whole input with the response in force at `n` (by the direct sum), at frame `n - latency`.
fn piecewise(x: &[f64], responses: &[(usize, &[f64])], latency: usize) -> Vec<f64> {
    let direct: Vec<Vec<f64>> = responses.iter().map(|(_, h)| convolve(x, h)).collect();
    (0..x.len())
        .map(|n| {
            let active = responses.iter().rposition(|(from, _)| *from <= n).unwrap();
            n.checked_sub(latency).map_or(0.0, |m| direct[active][m])
        })
        .collect()
}

/// A swap over no frames at any frame, a block boundary of the partition or not, in any call: the
/// output before it is the convolution with the old response and the output from it on the
/// convolution of everything heard so far with the new one, with and without latency, for responses
/// of other lengths.
#[test]
fn a_swap_gives_the_convolution_with_each_response_from_its_frame_on() {
    let x = noise(500, 21);
    for (partition, zero_latency) in [(4, false), (5, true), (16, false), (16, true)] {
        for (old_len, new_len) in [(100, 97), (30, 100), (100, 3)] {
            let (old, new) = (impulse_response(old_len), noise(new_len, 22));
            let (a, b) = (
                spectra::<f64>(&old, partition, zero_latency),
                spectra::<f64>(&new, partition, zero_latency),
            );
            let latency = if zero_latency { 0 } else { partition };
            for at in [0, 1, partition - 1, partition, 37, 101, 250] {
                let want = piecewise(&x, &[(0, &old), (at, &new)], latency);
                for block in [1, 7, 500] {
                    let mut c = Convolver::<f64>::with_longest(
                        ChannelCount::MONO,
                        SampleRate::HZ_48000,
                        &a,
                        Samples::new(100),
                    )
                    .unwrap();
                    let got = run_swapping(&mut c, &a, &x, block, &[(at, Arc::clone(&b))]);
                    assert_within(&got, &want, 1e-12);
                    assert!(c.is_on(&b) && !c.is_on(&a) && !c.is_fading());
                }
            }
        }
    }
}

/// A swap over no frames is a convolver built on the new response and given the same input: the
/// same bits from the swap on, several swaps in a row and back to the first included.
#[test]
fn a_swap_over_no_frames_equals_building_fresh() {
    let x = noise(600, 23);
    let responses = [impulse_response(100), noise(100, 24), noise(33, 25)];
    for zero_latency in [false, true] {
        let shared: Vec<_> = responses
            .iter()
            .map(|h| spectra::<f64>(h, 16, zero_latency))
            .collect();
        let swaps = [
            (50, Arc::clone(&shared[1])),
            (51, Arc::clone(&shared[2])),
            (200, Arc::clone(&shared[0])),
            (333, Arc::clone(&shared[1])),
        ];
        let mut c =
            Convolver::<f64>::new(ChannelCount::MONO, SampleRate::HZ_48000, &shared[0]).unwrap();
        let got = run_swapping(&mut c, &shared[0], &x, 29, &swaps);
        let until = [50, 51, 200, 333, 600];
        let on = [0, 1, 2, 0, 1];
        let mut from = 0;
        for (&to, &which) in until.iter().zip(&on) {
            let want = fresh(&shared[which], &x);
            assert_eq!(bits(&got[from..to]), bits(&want[from..to]), "{from}..{to}");
            from = to;
        }
    }
}

/// The response before a fade of `frames` frames at frame `at` and the one after, mixed by the
/// stated law: each is a convolver that was on its response from the start.
fn faded(old: &[f64], new: &[f64], at: usize, frames: usize) -> Vec<f64> {
    old.iter()
        .zip(new)
        .enumerate()
        .map(|(n, (&a, &b))| match n.checked_sub(at) {
            None => a,
            Some(k) if k < frames => a + (k + 1) as f64 / (frames + 1) as f64 * (b - a),
            Some(_) => b,
        })
        .collect()
}

/// `x` through a stereo-free convolver on `a` until frame `at`, then fading to `b` over `frames`
/// frames, in calls of `block` frames.
fn run_fading(
    a: &PartitionedResponse<f64>,
    b: &PartitionedResponse<f64>,
    x: &[f64],
    at: usize,
    frames: usize,
    block: usize,
) -> Vec<f64> {
    let longest = Samples::new(a.len().get().max(b.len().get()));
    let mut c =
        Convolver::with_longest(ChannelCount::MONO, SampleRate::HZ_48000, a, longest).unwrap();
    let mut y = run(&mut c, a, &x[..at], block);
    c.fade_to(b, Samples::new(frames)).unwrap();
    assert_eq!(c.is_fading(), frames > 0);
    y.extend(run(&mut c, (a, b), &x[at..], block));
    assert!(!c.is_fading() && c.is_on(b));
    y
}

/// Every frame of a fade is the stated mix of the two responses' own outputs, bit for bit, and from
/// its end the output is the new response's alone: fades shorter than a partition, over several, of
/// one frame, started inside a partition, in any cut of the stream.
#[test]
fn a_fade_is_the_mix_of_the_two_responses_outputs() {
    let x = noise(500, 26);
    for zero_latency in [false, true] {
        for (old_len, new_len) in [(100, 100), (20, 130), (130, 5)] {
            let a = spectra::<f64>(&impulse_response(old_len), 16, zero_latency);
            let b = spectra::<f64>(&noise(new_len, 27), 16, zero_latency);
            let (old, new) = (fresh(&a, &x), fresh(&b, &x));
            for (at, frames) in [(75, 1), (75, 9), (80, 64), (81, 250)] {
                let want = bits(&faded(&old, &new, at, frames));
                for block in [1, 17, 500] {
                    let got = run_fading(&a, &b, &x, at, frames, block);
                    assert_eq!(
                        bits(&got),
                        want,
                        "zero latency {zero_latency}, {old_len} to {new_len}, fade {frames} at {at}, \
                         block {block}"
                    );
                }
            }
        }
    }
}

/// Every channel of a convolver fades, each the mix for its own input.
#[test]
fn a_fade_reaches_every_channel() {
    let (left, right) = (noise(300, 28), noise(300, 29));
    let a = spectra::<f64>(&impulse_response(90), 16, true);
    let b = spectra::<f64>(&noise(90, 30), 16, true);
    let mut c = Convolver::new(ChannelCount::STEREO, SampleRate::HZ_48000, &a).unwrap();
    c.fade_to(&b, Samples::new(100)).unwrap();
    let input: Vec<f64> = [left.clone(), right.clone()].concat();
    let mut out = vec![0.0; 600];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    c.process((&a, &b), &mut block).unwrap();
    for (got, x) in [(&out[..300], &left), (&out[300..], &right)] {
        let want = faded(&fresh(&a, x), &fresh(&b, x), 0, 100);
        assert_eq!(bits(got), bits(&want));
    }
}

/// A response built after the one the convolver is on was dropped is another response, wherever
/// its allocation lands: a call refuses it and a swap moves to it.
#[test]
fn a_response_built_after_a_dropped_one_is_not_taken_for_it() {
    let x = noise(64, 35);
    let a = spectra::<f64>(&noise(60, 36), 16, false);
    let mut convolver = Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, &a).unwrap();
    drop(a);
    let b = spectra::<f64>(&noise(60, 37), 16, false);
    assert!(!convolver.is_on(&b));
    let mut y = vec![0.0; x.len()];
    let mut block = Block::new(Planes::mono(&x), PlanesMut::mono(&mut y)).unwrap();
    assert_eq!(
        convolver.process(&b, &mut block),
        Err(ConvolveError::NotCurrent)
    );
    convolver.fade_to(&b, Samples::ZERO).unwrap();
    assert_eq!(bits(&run(&mut convolver, &b, &x, 16)), bits(&fresh(&b, &x)));
}

/// A second response while a fade is under way is refused and changes nothing; the one faded to, or
/// a swap after the fade, is taken.
#[test]
fn a_second_swap_during_a_fade_is_refused() {
    let x = noise(200, 31);
    let [a, b, c] = [32, 33, 34].map(|seed| spectra::<f64>(&noise(60, seed), 16, false));
    let mut convolver = Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, &a).unwrap();
    convolver.fade_to(&b, Samples::new(100)).unwrap();
    let mut y = run(&mut convolver, (&a, &b), &x[..50], 50);
    for frames in [0, 10] {
        assert_eq!(
            convolver.fade_to(&c, Samples::new(frames)),
            Err(ResponseRefused::Fading)
        );
    }
    // Back to the outgoing one is a third move too.
    assert_eq!(
        convolver.fade_to(&a, Samples::ZERO),
        Err(ResponseRefused::Fading)
    );
    // The one it is going to changes nothing.
    assert_eq!(convolver.fade_to(&b, Samples::ZERO), Ok(()));
    y.extend(run(&mut convolver, (&a, &b), &x[50..], 50));
    let want = faded(&fresh(&a, &x), &fresh(&b, &x), 0, 100);
    assert_eq!(bits(&y), bits(&want));
    assert_eq!(convolver.fade_to(&c, Samples::new(10)), Ok(()));
}

/// The responses a call is given must be the ones the convolver is on, and a call given others does
/// nothing.
#[test]
fn a_call_over_other_responses_is_refused_and_changes_nothing() {
    let x = noise(100, 35);
    let [a, b, c] = [36, 37, 38].map(|seed| spectra::<f64>(&noise(60, seed), 16, false));
    let mut convolver = Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, &a).unwrap();
    let mut y = vec![0.0; 100];
    let mut refused = |convolver: &mut Convolver<f64>,
                       responses: Responses<'_, PartitionedResponse<f64>>,
                       want| {
        let mut block = Block::new(Planes::mono(&x), PlanesMut::mono(&mut y)).unwrap();
        assert_eq!(convolver.process(responses, &mut block), Err(want));
        assert_eq!(convolver.advance(responses, Samples::new(7)), Err(want));
        assert!(y.iter().all(|&v| v == 0.0));
    };
    refused(&mut convolver, (&b).into(), ConvolveError::NotCurrent);
    convolver.fade_to(&b, Samples::new(20)).unwrap();
    refused(&mut convolver, (&a).into(), ConvolveError::NotCurrent);
    refused(&mut convolver, (&b).into(), ConvolveError::OutgoingMissing);
    refused(&mut convolver, (&c, &b).into(), ConvolveError::NotOutgoing);
    let got = run(&mut convolver, (&a, &b), &x, 100);
    assert_eq!(
        bits(&got),
        bits(&faded(&fresh(&a, &x), &fresh(&b, &x), 0, 20))
    );
    // After the fade an outgoing response is not read.
    run(&mut convolver, (&c, &b), &x, 100);
}

/// A response the convolver's buffers cannot carry is refused by name and leaves it as it was.
#[test]
fn a_response_of_another_shape_is_refused_and_changes_nothing() {
    let x = noise(200, 39);
    let a = spectra::<f64>(&impulse_response(100), 16, false);
    let mut c = Convolver::<f64>::new(ChannelCount::MONO, SampleRate::HZ_48000, &a).unwrap();
    // 100 frames are 7 partitions of 16, which take up to 112 frames.
    assert_eq!(c.shape().longest(), Samples::new(112));
    for (other, want) in [
        (
            spectra::<f64>(&impulse_response(100), 8, false),
            ResponseRefused::Partition {
                partition: Samples::new(16),
                found: Samples::new(8),
            },
        ),
        (
            spectra::<f64>(&impulse_response(100), 16, true),
            ResponseRefused::Latency {
                latency: a.latency(),
                found: Latency::ZERO,
            },
        ),
        (
            spectra::<f64>(&impulse_response(113), 16, false),
            ResponseRefused::TooLong {
                len: Samples::new(113),
                longest: Samples::new(112),
            },
        ),
    ] {
        assert_eq!(c.shape().admits(&other), Err(want));
        assert_eq!(c.fade_to(&other, Samples::new(9)), Err(want));
        assert!(c.is_on(&a) && !c.is_fading());
    }
    assert_eq!(
        c.shape()
            .admits(&spectra::<f64>(&impulse_response(112), 16, false)),
        Ok(())
    );
    assert_within(
        &run(&mut c, &a, &x, 50),
        &piecewise(&x, &[(0, &impulse_response(100))], 16),
        1e-12,
    );
    // A direct head is a partition long whatever the response: a longest of 40 is one partition
    // after it, 32 frames.
    let short = spectra::<f64>(&impulse_response(3), 16, true);
    let c = Convolver::with_longest(
        ChannelCount::MONO,
        SampleRate::HZ_48000,
        &short,
        Samples::new(30),
    )
    .unwrap();
    assert_eq!(c.shape().longest(), Samples::new(32));
    assert_eq!(
        c.shape()
            .admits(&spectra::<f64>(&impulse_response(32), 16, true)),
        Ok(())
    );
}

/// A reset during a fade leaves the convolver on the response it was going to, silent.
#[test]
fn a_reset_ends_a_fade() {
    let x = noise(128, 40);
    let a = spectra::<f64>(&impulse_response(60), 16, true);
    let b = spectra::<f64>(&noise(60, 41), 16, true);
    let mut c = Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, &a).unwrap();
    c.fade_to(&b, Samples::new(1000)).unwrap();
    run(&mut c, (&a, &b), &x, 64);
    c.reset();
    assert!(!c.is_fading() && c.is_on(&b));
    // 128 frames are whole partitions, so the position is a fresh convolver's.
    assert_eq!(bits(&run(&mut c, &b, &x, 64)), bits(&fresh(&b, &x)));
}

/// `advance` across a fade, ending before it, at its end and past it, is the silence it stands for,
/// bit for bit, in the output after and in what is left of the fade.
#[test]
fn advance_during_a_fade_is_the_silent_frames_it_stands_for() {
    let sound = noise(1200, 42);
    for zero_latency in [false, true] {
        for len in [20, 200] {
            let a = spectra::<f64>(&impulse_response(len), 16, zero_latency);
            let b = spectra::<f64>(&noise(len, 43), 16, zero_latency);
            for n in [0, 1, 9, 16, 17, 48, 89, 90, 91, 200, 1000, (1 << 20) + 7] {
                let mut ran = Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, &a).unwrap();
                run(&mut ran, &a, &sound[..403], 17);
                ran.fade_to(&b, Samples::new(100)).unwrap();
                run(&mut ran, (&a, &b), &sound[403..413], 17);
                let mut skipped = ran.clone();
                if n < 10_000 {
                    run(&mut ran, (&a, &b), &vec![0.0; n], 17);
                } else {
                    run(&mut ran, (&a, &b), &vec![0.0; n], 4096);
                }
                skipped.advance((&a, &b), Samples::new(n)).unwrap();
                let case = format!("{len} taps, zero latency {zero_latency}, gap {n}");
                assert_eq!(skipped.is_fading(), ran.is_fading(), "{case}");
                assert_eq!(
                    bits(&run(&mut skipped, (&a, &b), &sound[413..], 17)),
                    bits(&run(&mut ran, (&a, &b), &sound[413..], 17)),
                    "{case}"
                );
            }
        }
    }
}

/// The lengths of silence `advance` is compared over: under, at and over a partition, many
/// partitions, and past 2^20.
const GAPS: [usize; 8] = [1, 7, 8, 9, 17, 61, 1000, (1 << 20) + 7];

/// What a runner has been through before the gap.
#[derive(Clone, Copy, Debug)]
enum Before {
    /// Silence, then a reset: the skipped runner is reset, the other one never is.
    Silence,
    /// Sound, then a reset of both.
    SoundThenReset,
    /// Sound, and no reset: the gap falls while the convolver rings.
    Ringing,
}

fn bits(y: &[f64]) -> Vec<u64> {
    y.iter().map(|v| v.to_bits()).collect()
}

/// `advance(n)`, whole or in two calls, is `n` frames of silence, bit for bit: the output after it
/// is the output after running them, from every kind of state, for responses of under, about and
/// many partitions, with and without latency.
///
/// The longest gap runs on the partition of 64 frames alone: the silence it is compared with takes
/// too long to run through many small blocks or a long direct head.
#[test]
fn advance_is_the_silent_frames_it_stands_for() {
    let sound = noise(5000, 21);
    for len in [8, 100, 1000] {
        let h = impulse_response(len);
        // 74: a partition whose inverse transform of silence has -0.0 in it.
        for partition in [1, 2, 5, 8, 16, 64, 74, 128, 1024] {
            for zero_latency in [false, true] {
                let s = spectra::<f64>(&h, partition, zero_latency);
                for n in GAPS {
                    if n > 1 << 20 && partition != 64 {
                        continue;
                    }
                    for before in [Before::Silence, Before::SoundThenReset, Before::Ringing] {
                        let mut ran =
                            Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, &s).unwrap();
                        // An odd count, so that the gap starts inside a partition.
                        let first = match before {
                            Before::Silence => vec![0.0; 13],
                            _ => sound[..1043].to_vec(),
                        };
                        run(&mut ran, &s, &first, 17);
                        if matches!(before, Before::SoundThenReset) {
                            ran.reset();
                        }
                        let mut whole = ran.clone();
                        let mut split = ran.clone();
                        if matches!(before, Before::Silence) {
                            whole.reset();
                            split.reset();
                        }
                        run(&mut ran, &s, &vec![0.0; n], 4096);
                        whole.advance(&s, Samples::new(n)).unwrap();
                        split.advance(&s, Samples::new(n / 3)).unwrap();
                        split.advance(&s, Samples::new(n - n / 3)).unwrap();
                        // Silence first, so that what is left of the ring is compared, then sound.
                        let mut after = vec![0.0; 2 * partition + 3];
                        after.extend_from_slice(&sound[1043..1043 + len + 2 * partition + 17]);
                        let want = bits(&run(&mut ran, &s, &after, 17));
                        let case = format!(
                            "{len} taps, partition {partition}, zero latency {zero_latency}, \
                             gap {n}, {before:?}"
                        );
                        assert_eq!(bits(&run(&mut whole, &s, &after, 17)), want, "{case}");
                        assert_eq!(
                            bits(&run(&mut split, &s, &after, 17)),
                            want,
                            "split: {case}"
                        );
                    }
                }
            }
        }
    }
}

/// The longest partition the type takes: the position moves over it as over any other.
#[test]
fn advance_keeps_the_position_in_the_longest_partition() {
    let s = spectra::<f32>(&impulse_response(8), MAX_PARTITION, false);
    let mut ran = Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, &s).unwrap();
    let mut skipped = Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, &s).unwrap();
    let n = MAX_PARTITION - 5;
    run(&mut ran, &s, &vec![0.0; n], n);
    skipped.advance(&s, Samples::new(n)).unwrap();
    let x: Vec<f32> = noise(MAX_PARTITION + 40, 22)
        .iter()
        .map(|&v| v as f32)
        .collect();
    let bits = |y: Vec<f32>| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(run(&mut skipped, &s, &x, 4096)),
        bits(run(&mut ran, &s, &x, 4096))
    );
}

/// The history `advance` leaves is the one a swap of the response reads.
#[test]
fn a_swap_after_advance_reads_the_history_the_silence_leaves() {
    let sound = noise(900, 23);
    let (a, b) = (
        spectra::<f64>(&impulse_response(100), 8, false),
        spectra::<f64>(&noise(100, 24), 8, false),
    );
    for n in [1, 9, 17, 61, 100, 1000] {
        let mut ran = Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, &a).unwrap();
        run(&mut ran, &a, &sound[..403], 17);
        let mut skipped = ran.clone();
        run(&mut ran, &a, &vec![0.0; n], 17);
        skipped.advance(&a, Samples::new(n)).unwrap();
        ran.fade_to(&b, Samples::ZERO).unwrap();
        skipped.fade_to(&b, Samples::ZERO).unwrap();
        assert_eq!(
            bits(&run(&mut skipped, &b, &sound[403..], 17)),
            bits(&run(&mut ran, &b, &sound[403..], 17)),
            "gap {n}"
        );
    }
}

/// A count no loop over frames or partitions could finish: the test is that the calls return.
#[test]
fn advance_over_any_count_returns() {
    for zero_latency in [false, true] {
        let s = spectra::<f64>(&impulse_response(100), 1, zero_latency);
        let mut c = Convolver::new(ChannelCount::STEREO, SampleRate::HZ_48000, &s).unwrap();
        c.advance(&s, Samples::new(usize::MAX)).unwrap();
        let x = noise(34, 25);
        let mut y = vec![0.0; 34];
        let mut block = Block::new(
            Planes::new(&x, ChannelCount::STEREO).unwrap(),
            PlanesMut::new(&mut y, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
        c.process(&s, &mut block).unwrap();
        c.advance(&s, Samples::new(usize::MAX)).unwrap();
    }
}

/// A tap that is NaN or infinite, in the head or in a partition, is refused with its frame at
/// either width.
#[test]
fn a_tap_that_is_not_finite_is_refused() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for at in [0, 3, 9] {
            let mut h = impulse_response(10);
            h[at] = bad;
            let want = PartitionedResponseError::NotFinite { frame: at };
            let planes = Planes::mono(&h);
            assert_eq!(
                PartitionedResponse::<f64>::new(&planes, SampleRate::HZ_48000, Samples::new(4))
                    .unwrap_err(),
                want
            );
            assert_eq!(
                PartitionedResponse::<f32>::zero_latency(
                    &planes,
                    SampleRate::HZ_48000,
                    Samples::new(4)
                )
                .unwrap_err(),
                want
            );
        }
    }
}

/// Finite taps whose sum is past the width's range are refused: their spectrum is infinite.
#[test]
fn taps_whose_transform_overflows_are_refused() {
    let h = [f32::MAX; 4];
    assert_eq!(
        PartitionedResponse::<f32>::new(&Planes::mono(&h), SampleRate::HZ_48000, Samples::new(4))
            .unwrap_err(),
        PartitionedResponseError::Overflow
    );
}

/// A decaying response of `len` taps that falls 140 dB over its length, with a sum of magnitudes
/// well over 1.
fn decaying(len: usize) -> Vec<f64> {
    noise(len, 41)
        .iter()
        .enumerate()
        .map(|(n, x)| 4.0 * x * 10f64.powf(-7.0 * n as f64 / len as f64))
        .collect()
}

/// The impulse response of a convolver over `h`: `h` after the latency.
fn delayed(h: &[f64], latency: usize) -> Vec<f64> {
    [vec![0.0; latency], h.to_vec()].concat()
}

/// The worst input a peak of 1 allows rings under the floor from the frame the latency and the tail
/// state, and no sooner: the tail is exact for a response whose mass is over 1.
#[test]
fn the_tail_covers_the_worst_input_and_is_no_longer() {
    for len in [8, 100, 1000] {
        let h = decaying(len);
        for zero_latency in [false, true] {
            let s = spectra::<f64>(&h, 32, zero_latency);
            let latency = if zero_latency { 0 } else { 32 };
            let system = delayed(&h, latency);
            for floor in [Db::new(-60.0), Db::new(-120.0)] {
                let Tail::Finite(tail) = s.tail(floor) else {
                    panic!("a finite tail");
                };
                // Counted from the input, as the frames below are.
                let tail = latency + tail.get();
                let what = format!("{len} taps, zero latency {zero_latency}, {floor:?}");
                let play = |x: &[f64]| {
                    let mut c =
                        Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, &s).unwrap();
                    run(&mut c, &s, x, 100)
                };
                assert_tail_covers_worst_input(&what, &[&system], tail, floor, len, |x| {
                    vec![play(x)]
                });
                // One frame sooner is above the floor, for the worst input of that frame.
                let mut worst = ring_longest_input(&system, tail - 1, len);
                let end = worst.len();
                worst.resize(end + tail, 0.0);
                let last = play(&worst)[end + tail - 1];
                assert!(last.abs() > floor.to_amplitude().get(), "{what}: {last:e}");
            }
        }
    }
}

/// Responses whose tails are known in closed form.
#[test]
fn the_tail_of_an_analytic_response() {
    let tail =
        |h: &[f64], zero_latency, floor| spectra::<f64>(h, 8, zero_latency).tail(Db::new(floor));
    let finite = |n| Tail::Finite(Samples::new(n));
    // A delta rings no further than it arrives, and a delayed one to its own frame.
    assert_eq!(tail(&[1.0], true, -120.0), Tail::None);
    assert_eq!(tail(&[1.0], false, -120.0), Tail::None);
    let mut late = vec![0.0; 40];
    late[29] = 1.0;
    late.push(0.0);
    assert_eq!(tail(&late, true, -120.0), finite(29));
    assert_eq!(tail(&late, false, -120.0), finite(29));
    // Two taps: the second counts when it is over the floor. 0.5 is -6.02 dB.
    assert_eq!(tail(&[1.0, 0.5], true, -6.0), Tail::None);
    assert_eq!(tail(&[1.0, 0.5], true, -6.1), finite(1));
    assert_eq!(tail(&[1.0, 1e-9], true, -120.0), Tail::None);
    // A response quieter than the input is cut at the floor of its own mass: 5e-6 is under -60 dB of
    // the input's peak and over -60 dB of 0.001.
    assert_eq!(tail(&[1e-3, 5e-6], true, -60.0), finite(1));
    // No floor at all: the last tap that is not zero.
    assert_eq!(
        tail(&[0.5, 0.0, 0.25, 0.0], true, f64::NEG_INFINITY),
        finite(2)
    );
    // h[n] = r^n over L taps: S(k) = (r^k - r^L) / (1 - r), at most `a` from
    // k = log_r(a (1 - r) + r^L) on.
    let (r, len) = (0.9f64, 300usize);
    let h: Vec<f64> = (0..len).map(|n| r.powi(n as i32)).collect();
    for floor in [-20.0, -60.0, -120.0] {
        let a = 10f64.powf(floor / 20.0);
        let n = ((a * (1.0 - r) + r.powi(len as i32)).ln() / r.ln()).ceil() as usize;
        assert_eq!(tail(&h, true, floor), finite(n - 1), "{floor} dB");
    }
}

/// A response carries the rate it was made at, and a convolver at another rate refuses it by name,
/// when built and when swapped, and is left as it was.
#[test]
fn a_response_of_another_rate_is_refused() {
    let response_at_rate = |rate| {
        PartitionedResponse::<f64>::new(
            &Planes::mono(&impulse_response(40)),
            rate,
            Samples::new(16),
        )
        .unwrap()
    };
    let (here, there) = (
        response_at_rate(SampleRate::HZ_48000),
        response_at_rate(SampleRate::HZ_44100),
    );
    assert_eq!(there.sample_rate(), SampleRate::HZ_44100);
    let want = ResponseRefused::Rate {
        rate: SampleRate::HZ_48000,
        found: SampleRate::HZ_44100,
    };
    let built = Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, &there);
    assert_eq!(built.unwrap_err(), want);
    let mut c = Convolver::new(ChannelCount::MONO, SampleRate::HZ_48000, &here).unwrap();
    assert_eq!(c.shape().sample_rate(), SampleRate::HZ_48000);
    assert_eq!(c.shape().admits(&there), Err(want));
    assert_eq!(c.fade_to(&there, Samples::new(8)), Err(want));
    assert!(c.is_on(&here) && !c.is_fading());
}
