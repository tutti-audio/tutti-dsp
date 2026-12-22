use tutti_dsp_fixtures::{assert_close, channel, noise, render};
use tutti_units::{Db, SampleRate, Samples};

use super::*;
use crate::{ConvolveError, ResponseRefused, Responses};
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::convolve;

fn partitions(
    impulse_response: &[f64],
    partition: usize,
    zero_latency: bool,
) -> Arc<PartitionedResponse<f64>> {
    let impulse_response = Planes::mono(impulse_response);
    let p = Samples::new(partition);
    Arc::new(if zero_latency {
        PartitionedResponse::zero_latency(&impulse_response, SampleRate::HZ_48000, p).unwrap()
    } else {
        PartitionedResponse::new(&impulse_response, SampleRate::HZ_48000, p).unwrap()
    })
}

fn counts(n: usize) -> ChannelCount {
    ChannelCount::clamped(n)
}

fn matrix_of(
    inputs: usize,
    outputs: usize,
    paths: &[Arc<PartitionedResponse<f64>>],
) -> MatrixResponse<f64> {
    MatrixResponse::new(counts(inputs), counts(outputs), paths).unwrap()
}

/// `x`, planar, through `matrix` over `responses` in one block.
fn render_through<'a>(
    matrix: &mut MatrixConvolver<f64>,
    responses: impl Into<Responses<'a, MatrixResponse<f64>>>,
    x: &[f64],
) -> Vec<f64> {
    let responses = responses.into();
    let frames = x.len() / matrix.inputs().count();
    render(
        matrix.inputs(),
        matrix.outputs(),
        x,
        frames.max(1),
        |_, b| matrix.process(responses, b).unwrap(),
    )
}

fn paths(
    inputs: usize,
    outputs: usize,
    partition: usize,
    zero: bool,
) -> (Vec<Vec<f64>>, Vec<Arc<PartitionedResponse<f64>>>) {
    let irs: Vec<Vec<f64>> = (0..inputs * outputs)
        .map(|k| noise(20 + 13 * k, 40 + k as u64))
        .collect();
    let shared = irs
        .iter()
        .map(|impulse_response| partitions(impulse_response, partition, zero))
        .collect();
    (irs, shared)
}

/// Output `o` is the sum over inputs `i` of input `i` convolved with the response of path `(i, o)`,
/// by the definition of the convolution, for a few shapes, with and without latency.
#[test]
fn each_output_is_the_sum_of_its_paths_by_definition() {
    for (inputs, outputs, zero) in [(1, 1, true), (2, 2, true), (3, 2, true), (2, 3, false)] {
        let (irs, shared) = paths(inputs, outputs, 8, zero);
        let response = matrix_of(inputs, outputs, &shared);
        let mut matrix = MatrixConvolver::new(SampleRate::HZ_48000, &response).unwrap();
        let x = noise(inputs * 300, 7);
        let y = render(counts(inputs), counts(outputs), &x, 100, |_, b| {
            matrix.process(&response, b).unwrap()
        });
        let delay = if zero { 0 } else { 8 };
        assert_eq!(matrix.latency() != Latency::ZERO, !zero);
        for o in 0..outputs {
            let mut want = vec![0.0; 300];
            for i in 0..inputs {
                let conv = convolve(channel(&x, counts(inputs), i), &irs[i * outputs + o]);
                for n in delay..300 {
                    want[n] += conv[n - delay];
                }
            }
            assert_close(channel(&y, counts(outputs), o), &want, 1e-11);
        }
    }
}

/// An impulse on one input is each output's response of that path, and the other inputs add nothing.
#[test]
fn an_impulse_on_an_input_is_the_response_of_each_path() {
    let (irs, shared) = paths(2, 2, 16, true);
    let response = matrix_of(2, 2, &shared);
    let mut matrix = MatrixConvolver::new(SampleRate::HZ_48000, &response).unwrap();
    let mut x = vec![0.0; 2 * 128];
    x[128] = 1.0; // the right input
    let y = render_through(&mut matrix, &response, &x);
    for o in 0..2 {
        let out = channel(&y, ChannelCount::STEREO, o);
        assert_close(&out[..irs[2 + o].len()], &irs[2 + o], 1e-12);
    }
}

/// Any cut of the stream renders the same bits.
#[test]
fn any_cut_renders_the_same_bits() {
    let (_, shared) = paths(3, 2, 16, true);
    let response = matrix_of(3, 2, &shared);
    let x = noise(3 * 500, 3);
    let run = |cut| {
        let mut matrix = MatrixConvolver::new(SampleRate::HZ_48000, &response).unwrap();
        render(counts(3), counts(2), &x, cut, |_, b| {
            matrix.process(&response, b).unwrap()
        })
    };
    let whole = run(500);
    for cut in [1, 7, 64, 65, 333] {
        assert_eq!(run(cut), whole, "cut {cut}");
    }
}

/// A clone taken mid-stream carries the stream on: the second half of the signal through the clone
/// and through the original gives the same bits, and the two keep their own history.
#[test]
fn a_clone_continues_the_stream_it_was_taken_from() {
    let (_, shared) = paths(2, 2, 8, true);
    let response = matrix_of(2, 2, &shared);
    let x = noise(2 * 400, 6);
    let (first, second) = (channel_halves(&x, 0), channel_halves(&x, 1));
    let mut matrix = MatrixConvolver::new(SampleRate::HZ_48000, &response).unwrap();
    render_through(&mut matrix, &response, &first);
    let mut copy = matrix.clone();
    let original = render_through(&mut matrix, &response, &second);
    assert!(original.iter().any(|&y| y != 0.0));
    assert_eq!(render_through(&mut copy, &response, &second), original);
}

/// The first (`0`) or second (`1`) half of each channel of a planar stereo signal, planar again.
fn channel_halves(signal: &[f64], half: usize) -> Vec<f64> {
    let frames = signal.len() / 2;
    (0..2)
        .flat_map(|c| {
            let plane = &signal[c * frames..(c + 1) * frames];
            plane[half * frames / 2..(half + 1) * frames / 2].to_vec()
        })
        .collect()
}

/// `reset` clears the signal and keeps every path's position in its partition: a matrix that ran
/// sound and was reset renders as one that ran as many frames of silence, bit for bit.
#[test]
fn a_reset_matrix_is_one_that_ran_silence() {
    let (_, shared) = paths(2, 2, 8, true);
    let response = matrix_of(2, 2, &shared);
    let x = noise(2 * 200, 1);
    let mut used = MatrixConvolver::new(SampleRate::HZ_48000, &response).unwrap();
    render_through(&mut used, &response, &noise(2 * 90, 2));
    used.reset();
    let mut silent = MatrixConvolver::new(SampleRate::HZ_48000, &response).unwrap();
    render_through(&mut silent, &response, &[0.0; 2 * 90]);
    assert_eq!(
        render_through(&mut used, &response, &x),
        render_through(&mut silent, &response, &x)
    );
}

/// The tail is the longest response's, and the output is silent after it.
#[test]
fn the_tail_is_the_longest_response() {
    let (irs, shared) = paths(2, 2, 8, true);
    let response = matrix_of(2, 2, &shared);
    let longest = irs.iter().map(Vec::len).max().unwrap();
    assert_eq!(response.len(), Samples::new(longest));
    assert_eq!(
        response.tail(Db::new(f64::NEG_INFINITY)),
        Tail::Finite(Samples::new(longest - 1))
    );
    let mut x = vec![0.0; 2 * 400];
    x[0] = 1.0;
    x[400] = 1.0;
    let y = render_through(
        &mut MatrixConvolver::new(SampleRate::HZ_48000, &response).unwrap(),
        &response,
        &x,
    );
    for o in 0..2 {
        assert!(
            channel(&y, ChannelCount::STEREO, o)[longest..]
                .iter()
                .all(|v| v.abs() < 1e-12)
        );
    }
}

/// A shape the responses do not fit, and paths that would not line up, are refused by name.
#[test]
fn a_bad_matrix_is_refused_by_name() {
    let (_, shared) = paths(2, 2, 8, true);
    assert_eq!(
        MatrixResponse::new(ChannelCount::EMPTY, ChannelCount::STEREO, &shared).unwrap_err(),
        MatrixResponseError::NoChannels
    );
    assert_eq!(
        MatrixResponse::new(ChannelCount::STEREO, counts(3), &shared).unwrap_err(),
        MatrixResponseError::PathCount {
            inputs: 2,
            outputs: 3,
            expected: 6,
            found: 4
        }
    );
    // Another latency, and another partition with the same latency.
    for other in [
        partitions(&[1.0, 0.5], 8, false),
        partitions(&[1.0, 0.5], 4, true),
    ] {
        let same = partitions(&[1.0, 0.5], 8, true);
        let mixed = vec![same.clone(), other, same.clone(), same];
        assert_eq!(
            MatrixResponse::new(ChannelCount::STEREO, ChannelCount::STEREO, &mixed).unwrap_err(),
            MatrixResponseError::PathShape { path: 1 }
        );
    }
    let response = matrix_of(2, 2, &shared);
    let mut matrix = MatrixConvolver::new(SampleRate::HZ_48000, &response).unwrap();
    let input = [0.0f64; 3 * 8];
    let mut output = [0.0f64; 2 * 8];
    let mut block = Block::new(
        Planes::new(&input, counts(3)).unwrap(),
        PlanesMut::new(&mut output, counts(2)).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        matrix.process(&response, &mut block),
        Err(ConvolveError::Block(_))
    ));
}

/// `advance(n)`, whole or in two calls, is `n` frames of silence through every path, bit for bit,
/// from a reset matrix and from a ringing one.
#[test]
fn advance_is_the_silent_frames_it_stands_for() {
    let sound = noise(2 * 2600, 31);
    for len in [8, 100, 1000] {
        for partition in [1, 8, 64] {
            // A thousand partitions of one frame take most of the run, and the mono test runs them.
            if len == 1000 && partition == 1 {
                continue;
            }
            for zero_latency in [false, true] {
                let responses: Vec<_> = (0..4)
                    .map(|k| partitions(&noise(len, 40 + k), partition, zero_latency))
                    .collect();
                let response = matrix_of(2, 2, &responses);
                for n in [1, 7, 8, 9, 17, 61, 1000, (1 << 20) + 7] {
                    // The longest gap once: the mono test runs it over every length.
                    if n > 1 << 20 && (partition != 64 || len != 100) {
                        continue;
                    }
                    for reset in [false, true] {
                        let render_bits = |m: &mut MatrixConvolver<f64>, x: &[f64]| -> Vec<u64> {
                            let y = render_through(m, &response, x);
                            y.iter().map(|v| v.to_bits()).collect()
                        };
                        let mut ran =
                            MatrixConvolver::new(SampleRate::HZ_48000, &response).unwrap();
                        render_bits(&mut ran, &sound[..2 * 1043]);
                        if reset {
                            ran.reset();
                        }
                        let mut whole = ran.clone();
                        let mut split = ran.clone();
                        render_bits(&mut ran, &vec![0.0; 2 * n]);
                        whole.advance(&response, Samples::new(n)).unwrap();
                        split.advance(&response, Samples::new(n / 3)).unwrap();
                        split.advance(&response, Samples::new(n - n / 3)).unwrap();
                        let after = &sound[2 * 1043..2 * (1043 + len + 2 * partition + 17)];
                        let want = render_bits(&mut ran, after);
                        let case = format!(
                            "{len} taps, partition {partition}, zero latency {zero_latency}, \
                             gap {n}, reset {reset}"
                        );
                        assert_eq!(render_bits(&mut whole, after), want, "{case}");
                        assert_eq!(render_bits(&mut split, after), want, "split: {case}");
                    }
                }
            }
        }
    }
}

/// Two inputs into one output add, so the worst input of both rings past either path's own tail: the
/// matrix's tail is of the sum of the paths' masses, and it is exact.
#[test]
fn the_tail_covers_the_worst_input_of_every_path_at_once() {
    let h: Vec<f64> = (0..200).map(|n| 0.9f64.powi(n)).collect();
    let paths = [partitions(&h, 16, true), partitions(&h, 16, true)];
    let response = matrix_of(2, 1, &paths);
    for floor in [Db::new(-60.0), Db::new(-120.0)] {
        let Tail::Finite(tail) = response.tail(floor) else {
            panic!("a finite tail");
        };
        let tail = tail.get();
        // The taps are positive, so a step is the worst input of each path.
        let above = floor.to_amplitude().get();
        let length = 200;
        let mut x = vec![0.0; 2 * 500];
        x[..length].fill(1.0);
        x[500..500 + length].fill(1.0);
        let y = render_through(
            &mut MatrixConvolver::new(SampleRate::HZ_48000, &response).unwrap(),
            &response,
            &x,
        );
        assert!(
            y[length + tail..].iter().all(|v| v.abs() <= above),
            "{floor:?}: past the tail"
        );
        assert!(
            y[length + tail - 1].abs() > above,
            "{floor:?}: the tail is exact"
        );
        // Either path alone states a shorter tail, which the sum is still above the floor at.
        let Tail::Finite(alone) = paths[0].tail(floor) else {
            panic!("a finite tail");
        };
        assert!(alone.get() < tail);
    }
}

/// Each output of a matrix during a fade is the stated mix of the two matrices' own outputs, bit for
/// bit, in any cut of the stream, and the new one's alone from its end; a second move is refused.
#[test]
fn a_fade_is_the_mix_of_the_two_matrices_outputs() {
    let x = noise(3 * 400, 51);
    for zero_latency in [false, true] {
        let (_, first) = paths(3, 2, 16, zero_latency);
        let old = matrix_of(3, 2, &first);
        let reversed: Vec<_> = first.iter().rev().cloned().collect();
        let new = matrix_of(3, 2, &reversed);
        let alone = |response: &MatrixResponse<f64>| {
            render_through(
                &mut MatrixConvolver::new(SampleRate::HZ_48000, response).unwrap(),
                response,
                &x,
            )
        };
        let (a, b) = (alone(&old), alone(&new));
        let mut matrix =
            MatrixConvolver::with_longest(SampleRate::HZ_48000, &old, new.len()).unwrap();
        let frames = 150;
        matrix.fade_to(&new, Samples::new(frames)).unwrap();
        assert_eq!(
            matrix.fade_to(&old, Samples::ZERO),
            Err(ResponseRefused::Fading)
        );
        let y = render(counts(3), counts(2), &x, 47, |_, block| {
            matrix.process((&old, &new), block).unwrap()
        });
        assert!(!matrix.is_fading() && matrix.is_on(&new));
        for (n, ((&a, &b), &y)) in a.iter().zip(&b).zip(&y).enumerate() {
            let k = n % 400;
            let want = if k < frames {
                a + (k + 1) as f64 / (frames + 1) as f64 * (b - a)
            } else {
                b
            };
            assert_eq!(y.to_bits(), want.to_bits(), "output frame {n}");
        }
    }
}

/// `advance` across a fade of a matrix is the silence it stands for, bit for bit.
#[test]
fn advance_during_a_fade_is_the_silent_frames_it_stands_for() {
    let sound = noise(2 * 700, 52);
    let (_, first) = paths(2, 2, 8, true);
    let old = matrix_of(2, 2, &first);
    let reversed: Vec<_> = first.iter().rev().cloned().collect();
    let new = matrix_of(2, 2, &reversed);
    for n in [1, 30, 99, 100, 101, 400] {
        let mut ran =
            MatrixConvolver::with_longest(SampleRate::HZ_48000, &old, Samples::new(100)).unwrap();
        render_through(&mut ran, &old, &sound[..2 * 203]);
        ran.fade_to(&new, Samples::new(100)).unwrap();
        let mut skipped = ran.clone();
        render_through(&mut ran, (&old, &new), &vec![0.0; 2 * n]);
        skipped.advance((&old, &new), Samples::new(n)).unwrap();
        assert_eq!(skipped.is_fading(), ran.is_fading(), "gap {n}");
        let after = &sound[2 * 203..];
        assert_eq!(
            render_through(&mut skipped, (&old, &new), after),
            render_through(&mut ran, (&old, &new), after),
            "gap {n}"
        );
    }
}

/// A matrix refuses paths of two rates, and a matrix convolver a response of another rate than its
/// own, when built and when swapped.
#[test]
fn a_matrix_of_another_rate_is_refused() {
    let path = |rate| {
        let impulse_response = Planes::mono(&[1.0f64, 0.5]);
        Arc::new(
            PartitionedResponse::zero_latency(&impulse_response, rate, Samples::new(8)).unwrap(),
        )
    };
    let (here, there) = (path(SampleRate::HZ_48000), path(SampleRate::HZ_44100));
    assert_eq!(
        MatrixResponse::new(counts(2), counts(1), &[here.clone(), there.clone()]).unwrap_err(),
        MatrixResponseError::PathShape { path: 1 }
    );
    let (here, there) = (matrix_of(1, 1, &[here]), matrix_of(1, 1, &[there]));
    let want = ResponseRefused::Rate {
        rate: SampleRate::HZ_48000,
        found: SampleRate::HZ_44100,
    };
    let built = MatrixConvolver::new(SampleRate::HZ_48000, &there);
    assert_eq!(built.unwrap_err(), want);
    let mut matrix = MatrixConvolver::new(SampleRate::HZ_48000, &here).unwrap();
    assert_eq!(matrix.fade_to(&there, Samples::new(8)), Err(want));
    assert!(matrix.is_on(&here));
}
