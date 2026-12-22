use tutti_dsp_fixtures::{assert_close, channel, noise, render};
use tutti_units::Samples;

use super::*;
use tutti_dsp_fixtures::convolve;

fn partitions(ir: &[f64], partition: usize, zero_latency: bool) -> Arc<PartitionedResponse<f64>> {
    let ir = Planes::mono(ir);
    let p = Samples::new(partition);
    Arc::new(if zero_latency {
        PartitionedResponse::zero_latency(&ir, p).unwrap()
    } else {
        PartitionedResponse::new(&ir, p).unwrap()
    })
}

fn counts(n: usize) -> ChannelCount {
    ChannelCount::clamped(n)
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
        .map(|ir| partitions(ir, partition, zero))
        .collect();
    (irs, shared)
}

/// Output `o` is the sum over inputs `i` of input `i` convolved with the response of path `(i, o)`,
/// by the definition of the convolution, for a few shapes, with and without latency.
#[test]
fn each_output_is_the_sum_of_its_paths_by_definition() {
    for (inputs, outputs, zero) in [(1, 1, true), (2, 2, true), (3, 2, true), (2, 3, false)] {
        let (irs, shared) = paths(inputs, outputs, 8, zero);
        let mut matrix = MatrixConvolver::new(counts(inputs), counts(outputs), &shared).unwrap();
        let x = noise(inputs * 300, 7);
        let y = render(counts(inputs), counts(outputs), &x, 100, |_, b| {
            matrix.process(b).unwrap()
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
    let mut matrix =
        MatrixConvolver::new(ChannelCount::STEREO, ChannelCount::STEREO, &shared).unwrap();
    let mut x = vec![0.0; 2 * 128];
    x[128] = 1.0; // the right input
    let y = render(
        ChannelCount::STEREO,
        ChannelCount::STEREO,
        &x,
        128,
        |_, b| matrix.process(b).unwrap(),
    );
    for o in 0..2 {
        let out = channel(&y, ChannelCount::STEREO, o);
        assert_close(&out[..irs[2 + o].len()], &irs[2 + o], 1e-12);
    }
}

/// Any cut of the stream renders the same bits.
#[test]
fn any_cut_renders_the_same_bits() {
    let (_, shared) = paths(3, 2, 16, true);
    let x = noise(3 * 500, 3);
    let run = |cut| {
        let mut matrix = MatrixConvolver::new(counts(3), counts(2), &shared).unwrap();
        render(counts(3), counts(2), &x, cut, |_, b| {
            matrix.process(b).unwrap()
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
    let x = noise(2 * 400, 6);
    let (first, second) = (channel_halves(&x, 0), channel_halves(&x, 1));
    let mut matrix =
        MatrixConvolver::new(ChannelCount::STEREO, ChannelCount::STEREO, &shared).unwrap();
    render(
        ChannelCount::STEREO,
        ChannelCount::STEREO,
        &first,
        64,
        |_, b| matrix.process(b).unwrap(),
    );
    let mut copy = matrix.clone();
    let rest = |m: &mut MatrixConvolver<f64>| {
        render(
            ChannelCount::STEREO,
            ChannelCount::STEREO,
            &second,
            50,
            |_, b| m.process(b).unwrap(),
        )
    };
    let original = rest(&mut matrix);
    assert!(original.iter().any(|&y| y != 0.0));
    assert_eq!(rest(&mut copy), original);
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
    let x = noise(2 * 200, 1);
    let mut used =
        MatrixConvolver::new(ChannelCount::STEREO, ChannelCount::STEREO, &shared).unwrap();
    render(
        ChannelCount::STEREO,
        ChannelCount::STEREO,
        &noise(2 * 90, 2),
        90,
        |_, b| used.process(b).unwrap(),
    );
    used.reset();
    let mut silent =
        MatrixConvolver::new(ChannelCount::STEREO, ChannelCount::STEREO, &shared).unwrap();
    render(
        ChannelCount::STEREO,
        ChannelCount::STEREO,
        &[0.0; 2 * 90],
        90,
        |_, b| silent.process(b).unwrap(),
    );
    let a = render(
        ChannelCount::STEREO,
        ChannelCount::STEREO,
        &x,
        50,
        |_, b| used.process(b).unwrap(),
    );
    let b = render(
        ChannelCount::STEREO,
        ChannelCount::STEREO,
        &x,
        50,
        |_, b| silent.process(b).unwrap(),
    );
    assert_eq!(a, b);
}

/// The tail is the longest response's, and the output is silent after it.
#[test]
fn the_tail_is_the_longest_response() {
    let (irs, shared) = paths(2, 2, 8, true);
    let mut matrix =
        MatrixConvolver::new(ChannelCount::STEREO, ChannelCount::STEREO, &shared).unwrap();
    let longest = irs.iter().map(Vec::len).max().unwrap();
    assert_eq!(matrix.tail(), Tail::Finite(Samples::new(longest - 1)));
    let mut x = vec![0.0; 2 * 400];
    x[0] = 1.0;
    x[400] = 1.0;
    let y = render(
        ChannelCount::STEREO,
        ChannelCount::STEREO,
        &x,
        400,
        |_, b| matrix.process(b).unwrap(),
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
        MatrixConvolver::new(ChannelCount::EMPTY, ChannelCount::STEREO, &shared).unwrap_err(),
        MatrixConvolverError::NoChannels
    );
    assert_eq!(
        MatrixConvolver::new(ChannelCount::STEREO, counts(3), &shared).unwrap_err(),
        MatrixConvolverError::PathCount {
            inputs: 2,
            outputs: 3,
            expected: 6,
            found: 4
        }
    );
    let mixed = vec![
        partitions(&[1.0, 0.5], 8, true),
        partitions(&[1.0, 0.5], 8, false),
        partitions(&[1.0, 0.5], 8, true),
        partitions(&[1.0, 0.5], 8, true),
    ];
    assert_eq!(
        MatrixConvolver::new(ChannelCount::STEREO, ChannelCount::STEREO, &mixed).unwrap_err(),
        MatrixConvolverError::PathLatency { path: 1 }
    );
    let mut matrix =
        MatrixConvolver::new(ChannelCount::STEREO, ChannelCount::STEREO, &shared).unwrap();
    let input = [0.0f64; 3 * 8];
    let mut output = [0.0f64; 2 * 8];
    let mut block = Block::new(
        Planes::new(&input, counts(3)).unwrap(),
        PlanesMut::new(&mut output, counts(2)).unwrap(),
    )
    .unwrap();
    assert!(matrix.process(&mut block).is_err());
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
                let new = || {
                    MatrixConvolver::new(ChannelCount::STEREO, ChannelCount::STEREO, &responses)
                        .unwrap()
                };
                for n in [1, 7, 8, 9, 17, 61, 1000, (1 << 20) + 7] {
                    // The longest gap once: the mono test runs it over every length.
                    if n > 1 << 20 && (partition != 64 || len != 100) {
                        continue;
                    }
                    for reset in [false, true] {
                        let go = |m: &mut MatrixConvolver<f64>, x: &[f64]| -> Vec<u64> {
                            let half = x.len() / 2;
                            let mut y = vec![0.0; x.len()];
                            let mut block = Block::new(
                                Planes::new(x, ChannelCount::STEREO).unwrap(),
                                PlanesMut::new(&mut y, ChannelCount::STEREO).unwrap(),
                            )
                            .unwrap();
                            assert_eq!(block.frames(), Samples::new(half));
                            m.process(&mut block).unwrap();
                            y.iter().map(|v| v.to_bits()).collect()
                        };
                        let mut ran = new();
                        go(&mut ran, &sound[..2 * 1043]);
                        if reset {
                            ran.reset();
                        }
                        let mut whole = ran.clone();
                        let mut split = ran.clone();
                        go(&mut ran, &vec![0.0; 2 * n]);
                        whole.advance(Samples::new(n));
                        split.advance(Samples::new(n / 3));
                        split.advance(Samples::new(n - n / 3));
                        let after = &sound[2 * 1043..2 * (1043 + len + 2 * partition + 17)];
                        let want = go(&mut ran, after);
                        let case = format!(
                            "{len} taps, partition {partition}, zero latency {zero_latency}, \
                             gap {n}, reset {reset}"
                        );
                        assert_eq!(go(&mut whole, after), want, "{case}");
                        assert_eq!(go(&mut split, after), want, "split: {case}");
                    }
                }
            }
        }
    }
}
