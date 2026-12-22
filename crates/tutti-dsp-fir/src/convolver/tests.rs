use tutti_buffers::PlanesMut;
use tutti_dsp_fixtures::noise;

use super::*;
use tutti_dsp_fixtures::convolve;

fn ir(len: usize) -> Vec<f64> {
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
        PartitionedResponse::zero_latency(&planes, part).unwrap()
    } else {
        PartitionedResponse::new(&planes, part).unwrap()
    })
}

/// `x` through `convolver` in calls of `block` frames (the last shorter).
fn run<F: Float + FftFloat>(convolver: &mut Convolver<F>, x: &[F], block: usize) -> Vec<F> {
    let mut y = vec![F::ZERO; x.len()];
    for (xs, ys) in x.chunks(block).zip(y.chunks_mut(block)) {
        let mut b = Block::new(Planes::mono(xs), PlanesMut::mono(ys)).unwrap();
        convolver.process(&mut b).unwrap();
    }
    y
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
            let h = ir(len);
            let want = convolve(&x, &h);
            let mut c = Convolver::<f64>::new(ChannelCount::MONO, &spectra(&h, partition, false));
            let got = run(&mut c, &x, 97);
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
            let h = ir(len);
            let mut c = Convolver::<f64>::new(ChannelCount::MONO, &spectra(&h, partition, true));
            assert_eq!(c.latency(), Latency::ZERO);
            assert_within(&run(&mut c, &x, 41), &convolve(&x, &h), 1e-12);
        }
    }
}

/// In `f32` the figure is the format's: about `1e-6` per product of unit-scale values, so
/// `1e-4` over the sum of 300.
#[test]
fn fft_convolution_equals_direct_summation_in_f32() {
    let x = noise(900, 7);
    let h = ir(300);
    let want = convolve(&x, &h);
    for zero_latency in [false, true] {
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let mut c = Convolver::<f32>::new(ChannelCount::MONO, &spectra(&h, 64, zero_latency));
        let got: Vec<f64> = run(&mut c, &x32, 100)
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
    let h = ir(100);
    for (zero_latency, partition) in [(false, 16), (false, 32), (true, 16)] {
        let mut c =
            Convolver::<f64>::new(ChannelCount::MONO, &spectra(&h, partition, zero_latency));
        let mut x = vec![0.0; 300];
        x[0] = 1.0;
        let y = run(&mut c, &x, 300);
        let latency = c.latency().get().get();
        assert_eq!(latency, if zero_latency { 0 } else { partition });
        assert!(y[..latency].iter().all(|&v| v == 0.0));
        assert_within(&y[latency..latency + 100], &h, 1e-13);
        // The tail is how long the response rings past its onset: the taps after the first.
        assert_eq!(c.tail(), Tail::Finite(Samples::new(99)));
        // ... and the output is silent after it.
        assert!(y[latency + 100..].iter().all(|&v| v.abs() < 1e-13));
    }
}

/// The stream's cut into calls changes nothing: any block size, and a call of one frame, give the
/// same bits.
#[test]
fn the_output_does_not_depend_on_how_the_stream_is_cut() {
    let x = noise(1000, 8);
    let h = ir(250);
    for zero_latency in [false, true] {
        let s = spectra::<f64>(&h, 16, zero_latency);
        let whole = run(&mut Convolver::new(ChannelCount::MONO, &s), &x, 1000);
        for block in [1, 3, 15, 16, 17, 255] {
            let cut = run(&mut Convolver::new(ChannelCount::MONO, &s), &x, block);
            assert_eq!(
                whole.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                cut.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "zero latency {zero_latency}, block {block}"
            );
        }
    }
}

/// A channel is its own: a stereo convolver gives each plane what a mono one gives that signal, and
/// every channel reads one stored copy of the spectra.
#[test]
fn channels_are_independent_and_share_one_response() {
    let (left, right) = (noise(300, 9), noise(300, 10));
    let s = spectra::<f64>(&ir(90), 16, false);
    let stereo_in: Vec<f64> = [left.clone(), right.clone()].concat();
    let mut stereo_out = vec![0.0; 600];
    let mut c = Convolver::new(ChannelCount::STEREO, &s);
    assert_eq!(Arc::strong_count(&s), 2);
    let copy = c.clone();
    assert_eq!(Arc::strong_count(&s), 3);
    let mut b = Block::new(
        Planes::new(&stereo_in, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(&mut stereo_out, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    c.process(&mut b).unwrap();
    let mono = |x: &[f64]| run(&mut Convolver::new(ChannelCount::MONO, &s), x, 300);
    assert_eq!(&stereo_out[..300], &mono(&left)[..]);
    assert_eq!(&stereo_out[300..], &mono(&right)[..]);
    assert!(Arc::ptr_eq(copy.response(), &s));
}

#[test]
fn a_block_of_another_width_is_refused() {
    let mut c = Convolver::<f32>::new(ChannelCount::STEREO, &spectra(&ir(8), 4, false));
    let (x, mut y) = ([0.0f32; 8], [0.0f32; 8]);
    let mut b = Block::new(Planes::mono(&x), PlanesMut::mono(&mut y)).unwrap();
    assert!(matches!(
        c.process(&mut b),
        Err(BlockMismatch::Input { .. })
    ));
}

/// `reset` clears the signal and keeps the position in the partition: a convolver that ran sound
/// and was reset is one that ran as many frames of silence, bit for bit, on the frames after.
#[test]
fn a_reset_silences_every_channel_and_keeps_the_response() {
    let x = noise(200, 12);
    let s = spectra::<f64>(&ir(70), 16, true);
    for sound in [17, 61, 333] {
        let mut c = Convolver::new(ChannelCount::MONO, &s);
        let mut silent = Convolver::new(ChannelCount::MONO, &s);
        run(&mut silent, &vec![0.0; sound], 50);
        let want = run(&mut silent, &x, 50);
        run(&mut c, &noise(sound, 13), 50);
        c.reset();
        assert_eq!(run(&mut c, &x, 50), want, "{sound}");
    }
}

/// A convolution is not recursive: a NaN spreads over the partitions that carry it and leaves with
/// them, so `ir_len + 2 * partition` frames of silence after it return the output to exact silence.
#[test]
fn a_nan_is_not_latched() {
    let (len, partition) = (70, 16);
    for zero_latency in [false, true] {
        let mut c = Convolver::<f64>::new(
            ChannelCount::MONO,
            &spectra(&ir(len), partition, zero_latency),
        );
        let mut x = vec![0.0; 40 + len + 2 * partition];
        x[5] = f64::NAN;
        let y = run(&mut c, &x, 32);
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
            Samples::new(4)
        )
        .unwrap_err(),
        PartitionedResponseError::NotMono(ChannelCount::STEREO)
    );
    assert_eq!(
        PartitionedResponse::<f32>::new(&Planes::<f32>::mono(&[]), Samples::new(4)).unwrap_err(),
        PartitionedResponseError::EmptyResponse
    );
    assert_eq!(
        PartitionedResponse::<f32>::new(&Planes::mono(&h), Samples::new(0)).unwrap_err(),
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
            let ir = Planes::mono(&h);
            let got = if zero_latency {
                PartitionedResponse::<f32>::zero_latency(&ir, Samples::new(partition))
            } else {
                PartitionedResponse::<f32>::new(&ir, Samples::new(partition))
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
    let at_cap = PartitionedResponse::<f32>::new(&Planes::mono(&h), Samples::new(MAX_PARTITION));
    assert_eq!(at_cap.unwrap().partition(), Samples::new(MAX_PARTITION));
}

#[test]
fn the_spectra_report_their_shape() {
    let s = spectra::<f32>(&ir(100), 32, true);
    assert_eq!(s.len(), Samples::new(100));
    assert_eq!(s.partition(), Samples::new(32));
    assert!(s.is_zero_latency());
    assert!(!spectra::<f32>(&ir(100), 32, false).is_zero_latency());
}

/// `x` through `convolver` in calls of `block` frames, the response of `convolver` swapped to the
/// next of `swaps` (a frame and a response) when the stream reaches its frame, whatever the cut.
fn run_swapping(
    convolver: &mut Convolver<f64>,
    x: &[f64],
    block: usize,
    swaps: &[(usize, Arc<PartitionedResponse<f64>>)],
) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    let mut at = 0;
    let mut next = 0;
    while at < x.len() {
        if let Some((frame, response)) = swaps.get(next)
            && *frame == at
        {
            drop(convolver.swap_response(Arc::clone(response)).unwrap());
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
        convolver.process(&mut b).unwrap();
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

/// A swap at any frame, a block boundary of the partition or not, in any call: the output before it
/// is the convolution with the old response and the output from it on the convolution of everything
/// heard so far with the new one, with and without latency, for a head and for partitions.
#[test]
fn a_swap_gives_the_convolution_with_each_response_from_its_frame_on() {
    let x = noise(500, 21);
    for (partition, zero_latency) in [(4, false), (5, true), (16, false), (16, true)] {
        let (old, new) = (ir(100), noise(97, 22));
        let (a, b) = (
            spectra::<f64>(&old, partition, zero_latency),
            spectra::<f64>(&new, partition, zero_latency),
        );
        let latency = if zero_latency { 0 } else { partition };
        for at in [0, 1, partition - 1, partition, 37, 100, 101, 250] {
            let want = piecewise(&x, &[(0, &old), (at, &new)], latency);
            for block in [1, 7, 16, 500] {
                let mut c = Convolver::<f64>::new(ChannelCount::MONO, &a);
                let got = run_swapping(&mut c, &x, block, &[(at, Arc::clone(&b))]);
                assert_within(&got, &want, 1e-12);
                assert!(Arc::ptr_eq(c.response(), &b));
                assert_eq!(c.tail(), Tail::Finite(Samples::new(96)));
            }
        }
    }
}

/// Several swaps, back to the first response too, each from its own frame.
#[test]
fn swaps_in_a_row_each_take_hold_from_their_frame() {
    let x = noise(600, 23);
    let responses = [ir(100), noise(100, 24), noise(98, 25)];
    for zero_latency in [false, true] {
        let shared: Vec<_> = responses
            .iter()
            .map(|h| spectra::<f64>(h, 16, zero_latency))
            .collect();
        let latency = if zero_latency { 0 } else { 16 };
        let swaps = [
            (50, Arc::clone(&shared[1])),
            (51, Arc::clone(&shared[2])),
            (200, Arc::clone(&shared[0])),
            (333, Arc::clone(&shared[1])),
        ];
        let want = piecewise(
            &x,
            &[
                (0, &responses[0]),
                (50, &responses[1]),
                (51, &responses[2]),
                (200, &responses[0]),
                (333, &responses[1]),
            ],
            latency,
        );
        let mut c = Convolver::<f64>::new(ChannelCount::MONO, &shared[0]);
        assert_within(&run_swapping(&mut c, &x, 29, &swaps), &want, 1e-12);
    }
}

/// The cut of the stream into calls changes nothing across a swap either: the same bits.
#[test]
fn the_output_across_a_swap_does_not_depend_on_how_the_stream_is_cut() {
    let x = noise(500, 26);
    for zero_latency in [false, true] {
        let a = spectra::<f64>(&ir(100), 16, zero_latency);
        let b = spectra::<f64>(&noise(100, 27), 16, zero_latency);
        let swaps = [(75, Arc::clone(&b))];
        let whole = run_swapping(&mut Convolver::new(ChannelCount::MONO, &a), &x, 500, &swaps);
        for block in [1, 3, 15, 16, 17] {
            let cut = run_swapping(
                &mut Convolver::new(ChannelCount::MONO, &a),
                &x,
                block,
                &swaps,
            );
            assert_eq!(
                whole.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                cut.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "zero latency {zero_latency}, block {block}"
            );
        }
    }
}

/// Every channel of a convolver swaps, each the convolution of its own input.
#[test]
fn a_swap_reaches_every_channel() {
    let (left, right) = (noise(300, 28), noise(300, 29));
    let (old, new) = (ir(90), noise(90, 30));
    let (a, b) = (
        spectra::<f64>(&old, 16, true),
        spectra::<f64>(&new, 16, true),
    );
    let input: Vec<f64> = [left.clone(), right.clone()].concat();
    let mut c = Convolver::new(ChannelCount::STEREO, &a);
    let mut out = vec![0.0; 600];
    for (from, to, swap) in [(0, 123, false), (123, 300, true)] {
        if swap {
            drop(c.swap_response(Arc::clone(&b)).unwrap());
        }
        let n = to - from;
        let block_in: Vec<f64> = [&left[from..to], &right[from..to]].concat();
        let mut block_out = vec![0.0; 2 * n];
        let mut block = Block::new(
            Planes::new(&block_in, ChannelCount::STEREO).unwrap(),
            PlanesMut::new(&mut block_out, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
        c.process(&mut block).unwrap();
        out[from..to].copy_from_slice(&block_out[..n]);
        out[300 + from..300 + to].copy_from_slice(&block_out[n..]);
    }
    assert_eq!(input.len(), out.len());
    assert_within(
        &out[..300],
        &piecewise(&left, &[(0, &old), (123, &new)], 0),
        1e-12,
    );
    assert_within(
        &out[300..],
        &piecewise(&right, &[(0, &old), (123, &new)], 0),
        1e-12,
    );
}

/// A response of another shape is refused by name and leaves the convolver as it was.
#[test]
fn a_response_of_another_shape_is_refused_and_changes_nothing() {
    let x = noise(200, 31);
    let a = spectra::<f64>(&ir(100), 16, false);
    let mut c = Convolver::<f64>::new(ChannelCount::MONO, &a);
    // The responses offered and their shapes: partition, partitions after the head, head taps.
    for (other, shape) in [
        (spectra::<f64>(&ir(100), 8, false), (8, 13, 0)),
        (spectra::<f64>(&ir(200), 16, false), (16, 13, 0)),
        (spectra::<f64>(&ir(100), 16, true), (16, 6, 16)),
    ] {
        let refused = c.swap_response(Arc::clone(&other)).unwrap_err();
        assert!(
            Arc::ptr_eq(&refused.response, &other),
            "the refused response comes back"
        );
        let refused = refused.mismatch;
        assert_eq!(
            (refused.partition, refused.partitions, refused.head),
            (Samples::new(16), 7, 0)
        );
        assert_eq!(
            (
                refused.found_partition,
                refused.found_partitions,
                refused.found_head
            ),
            (Samples::new(shape.0), shape.1, shape.2)
        );
        assert!(Arc::ptr_eq(c.response(), &a));
    }
    assert_within(
        &run(&mut c, &x, 50),
        &piecewise(&x, &[(0, &ir(100))], 16),
        1e-12,
    );
}

/// A swap returns the response the convolver read until then, so the caller drops it.
#[test]
fn a_swap_hands_back_the_old_response() {
    let (a, b) = (
        spectra::<f64>(&ir(100), 16, false),
        spectra::<f64>(&noise(100, 5), 16, false),
    );
    let mut c = Convolver::<f64>::new(ChannelCount::MONO, &a);
    let old = c.swap_response(Arc::clone(&b)).unwrap();
    assert!(Arc::ptr_eq(&old, &a));
    assert!(Arc::ptr_eq(c.response(), &b));
    // The same response again is no change, and comes back as it went in.
    let same = c.swap_response(Arc::clone(&b)).unwrap();
    assert!(Arc::ptr_eq(&same, &b));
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
        let h = ir(len);
        // 74: a partition whose inverse transform of silence has -0.0 in it.
        for partition in [1, 2, 5, 8, 16, 64, 74, 128, 1024] {
            for zero_latency in [false, true] {
                let s = spectra::<f64>(&h, partition, zero_latency);
                for n in GAPS {
                    if n > 1 << 20 && partition != 64 {
                        continue;
                    }
                    for before in [Before::Silence, Before::SoundThenReset, Before::Ringing] {
                        let mut ran = Convolver::new(ChannelCount::MONO, &s);
                        // An odd count, so that the gap starts inside a partition.
                        let first = match before {
                            Before::Silence => vec![0.0; 13],
                            _ => sound[..1043].to_vec(),
                        };
                        run(&mut ran, &first, 17);
                        if matches!(before, Before::SoundThenReset) {
                            ran.reset();
                        }
                        let mut whole = ran.clone();
                        let mut split = ran.clone();
                        if matches!(before, Before::Silence) {
                            whole.reset();
                            split.reset();
                        }
                        run(&mut ran, &vec![0.0; n], 4096);
                        whole.advance(Samples::new(n));
                        split.advance(Samples::new(n / 3));
                        split.advance(Samples::new(n - n / 3));
                        // Silence first, so that what is left of the ring is compared, then sound.
                        let mut after = vec![0.0; 2 * partition + 3];
                        after.extend_from_slice(&sound[1043..1043 + len + 2 * partition + 17]);
                        let want = bits(&run(&mut ran, &after, 17));
                        let case = format!(
                            "{len} taps, partition {partition}, zero latency {zero_latency}, \
                             gap {n}, {before:?}"
                        );
                        assert_eq!(bits(&run(&mut whole, &after, 17)), want, "{case}");
                        assert_eq!(bits(&run(&mut split, &after, 17)), want, "split: {case}");
                    }
                }
            }
        }
    }
}

/// The longest partition the type takes: the position moves over it as over any other.
#[test]
fn advance_keeps_the_position_in_the_longest_partition() {
    let s = spectra::<f32>(&ir(8), MAX_PARTITION, false);
    let mut ran = Convolver::new(ChannelCount::MONO, &s);
    let mut skipped = Convolver::new(ChannelCount::MONO, &s);
    let n = MAX_PARTITION - 5;
    run(&mut ran, &vec![0.0; n], n);
    skipped.advance(Samples::new(n));
    let x: Vec<f32> = noise(MAX_PARTITION + 40, 22)
        .iter()
        .map(|&v| v as f32)
        .collect();
    let bits = |y: Vec<f32>| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(run(&mut skipped, &x, 4096)),
        bits(run(&mut ran, &x, 4096))
    );
}

/// The history `advance` leaves is the one a swap of the response reads.
#[test]
fn a_swap_after_advance_reads_the_history_the_silence_leaves() {
    let sound = noise(900, 23);
    let (a, b) = (
        spectra::<f64>(&ir(100), 8, false),
        spectra::<f64>(&noise(100, 24), 8, false),
    );
    for n in [1, 9, 17, 61, 100, 1000] {
        let mut ran = Convolver::new(ChannelCount::MONO, &a);
        run(&mut ran, &sound[..403], 17);
        let mut skipped = ran.clone();
        run(&mut ran, &vec![0.0; n], 17);
        skipped.advance(Samples::new(n));
        drop(ran.swap_response(Arc::clone(&b)).unwrap());
        drop(skipped.swap_response(Arc::clone(&b)).unwrap());
        assert_eq!(
            bits(&run(&mut skipped, &sound[403..], 17)),
            bits(&run(&mut ran, &sound[403..], 17)),
            "gap {n}"
        );
    }
}

/// A count no loop over frames or partitions could finish: the test is that the calls return.
#[test]
fn advance_over_any_count_returns() {
    for zero_latency in [false, true] {
        let s = spectra::<f64>(&ir(100), 1, zero_latency);
        let mut c = Convolver::new(ChannelCount::STEREO, &s);
        c.advance(Samples::new(usize::MAX));
        let x = noise(34, 25);
        let mut y = vec![0.0; 34];
        let mut block = Block::new(
            Planes::new(&x, ChannelCount::STEREO).unwrap(),
            PlanesMut::new(&mut y, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
        c.process(&mut block).unwrap();
        c.advance(Samples::new(usize::MAX));
    }
}

/// A tap that is NaN or infinite, in the head or in a partition, is refused with its frame at
/// either width.
#[test]
fn a_tap_that_is_not_finite_is_refused() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for at in [0, 3, 9] {
            let mut h = ir(10);
            h[at] = bad;
            let want = PartitionedResponseError::NotFinite { frame: at };
            let planes = Planes::mono(&h);
            assert_eq!(
                PartitionedResponse::<f64>::new(&planes, Samples::new(4)).unwrap_err(),
                want
            );
            assert_eq!(
                PartitionedResponse::<f32>::zero_latency(&planes, Samples::new(4)).unwrap_err(),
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
        PartitionedResponse::<f32>::new(&Planes::mono(&h), Samples::new(4)).unwrap_err(),
        PartitionedResponseError::Overflow
    );
}
