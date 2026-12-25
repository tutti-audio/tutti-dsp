use core::num::NonZeroUsize;
use tutti_dsp_lti::TAIL_FLOOR;

use tutti_dsp_section::Pole;
use tutti_units::{PerTripDecay, SampleRate, Seconds};

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;
const LENGTHS: [usize; 4] = [1_031, 1_327, 1_523, 1_801];

fn frames(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn fdn(matrix: Matrix, low: f64, high: f64) -> Fdn {
    Fdn::new(
        LENGTHS
            .map(|m| {
                Line::new(
                    frames(m),
                    Absorption::from_rt60(
                        frames(m),
                        Some(Seconds::new(low)),
                        Some(Seconds::new(high)),
                        RATE,
                    )
                    .unwrap(),
                )
            })
            .to_vec(),
        matrix,
    )
}

fn network(stages: Vec<Stage>) -> Network {
    Network {
        sample_rate: RATE,
        stages,
    }
}

/// A loop whose lines absorb nothing is lossless and never falls; one that absorbs anything does not.
#[test]
fn a_loop_without_absorption_is_lossless_and_never_falls() {
    let lossless = Fdn::new(
        LENGTHS
            .map(|m| Line::new(frames(m), Absorption::LOSSLESS))
            .to_vec(),
        Matrix::Hadamard,
    );
    let n = network(vec![Stage::Fdn(lossless.clone())]);
    assert!(n.is_lossless());
    assert_eq!(n.tail(TAIL_FLOOR), Tail::Unbounded);
    assert_eq!(n.rt60(), [None; 2]);
    // One line that keeps a hair less than all it carries is no longer lossless, but the bound of the
    // tail needs every line to lose something a trip (a line that keeps all of it is a loop whose
    // energy the others can hand back): the tail of that network falls, and the bound cannot say when.
    let mut damped = lossless.clone();
    damped.lines[2].absorption = Absorption::new(PerTripDecay::new(0.999_999).unwrap(), Pole::ZERO);
    let n = network(vec![Stage::Fdn(damped.clone())]);
    assert!(!n.is_lossless());
    assert_eq!(n.tail(TAIL_FLOOR), Tail::Unknown);
    // With every line a hair under it is bounded, and the bound is a very long one.
    for line in &mut damped.lines {
        line.absorption = Absorption::new(PerTripDecay::new(0.999_999).unwrap(), Pole::ZERO);
    }
    let Tail::Finite(hair) = network(vec![Stage::Fdn(damped)]).tail(TAIL_FLOOR) else {
        panic!("finite")
    };
    assert!(hair.get() > 1_000_000_000, "{hair:?}");
    // A network with no loop is not lossless, and a network of no stage has no tail.
    assert!(!network(vec![]).is_lossless());
    assert_eq!(network(vec![]).tail(TAIL_FLOOR), Tail::None);
    assert_eq!(network(vec![]).rt60(), [Some(Seconds::ZERO); 2]);
}

/// Lines designed to one decay time fall in that time, at DC and at Nyquist, whichever matrix mixes
/// them; lines of two decay times fall as the slower does.
#[test]
fn the_network_decays_as_its_slowest_line_does() {
    let designed = network(vec![Stage::Fdn(fdn(Matrix::Householder, 2.0, 0.4))]);
    let [dc, nyquist] = designed.rt60().map(Option::unwrap);
    assert!((dc.get() / 2.0 - 1.0).abs() < 1e-9 && (nyquist.get() / 0.4 - 1.0).abs() < 1e-8);
    let mut mixed = fdn(Matrix::Hadamard, 2.0, 2.0);
    mixed.lines[1].absorption = Absorption::from_rt60(
        frames(LENGTHS[1]),
        Some(Seconds::new(5.0)),
        Some(Seconds::new(5.0)),
        RATE,
    )
    .unwrap();
    let [dc, _] = mixed.rt60(RATE).map(Option::unwrap);
    assert!((dc.get() / 5.0 - 1.0).abs() < 1e-9, "{dc:?}");
}

/// The tails of the stages add: taps end at the last reflection and one frame more (a fractional read
/// spreads it), an all-pass chain rings its echoes in turn, and a combs' network rings as long as its
/// longest comb. An input of one sign adds every echo, so each loop's tail is where its echoes' remainder
/// is under its share of the floor: an all-pass's echoes past the `n`th sum to `g^n / (1 - g)` (the
/// bound of either form), a comb's to `g^n / (1 - g)` of the first, and in series each stage takes its
/// share of the floor over the absolute sums of the others.
#[test]
fn the_tail_of_a_network_is_the_sum_of_the_tails_of_its_stages() {
    let tap = |delay: f64| Tap {
        delay: SampleSpan::new(delay).unwrap(),
        gain: Gain::UNITY,
        channel: ChannelIndex::new(0).unwrap(),
    };
    let taps = Stage::Taps(vec![tap(10.0), tap(250.25), tap(3.0)]);
    assert_eq!(
        network(vec![taps.clone()]).tail(TAIL_FLOOR),
        Tail::Finite(Samples::new(252))
    );
    let g = AllPassCoefficient::new(0.5).unwrap();
    let chain = Stage::AllPass(vec![
        AllPass {
            delay: frames(556),
            gain: g,
        },
        AllPass {
            delay: frames(441),
            gain: g,
        },
    ]);
    // The least trips `n` after which `g^n / (1 - g)` is under `level`.
    let trips = |g: f64, level: f64| {
        let n = ((level * (1.0 - g)).ln() / g.ln()).ceil() as usize;
        assert!(g.powi(n as i32) / (1.0 - g) <= level);
        assert!(n == 0 || g.powi(n as i32 - 1) / (1.0 - g) > level);
        n
    };
    // An all-pass has an absolute sum of `1 + 1 / (1 - g)`, 3: each of the two takes the floor over
    // two and over the other's 3.
    let chain_frames = |floor: f64| {
        let level = floor / (2.0 * 3.0);
        Samples::new(trips(0.5, level) * (556 + 441))
    };
    assert_eq!(
        network(vec![chain.clone()]).tail(TAIL_FLOOR),
        Tail::Finite(chain_frames(1e-3))
    );
    let combs = Stage::Fdn(fdn(Matrix::Identity, 2.0, 2.0));
    let Stage::Fdn(f) = &combs else { panic!() };
    // A comb of a gain and no filter has its first echo at its length and the next a length after
    // it: those past the `n`th are at `n` lengths and one more less one, and sum to `g^n / (1 - g)`.
    let comb_ring = |floor: f64| {
        f.lines
            .iter()
            .map(|l| {
                let g = l.absorption.gain().get();
                let n = trips(g, floor / f.lines.len() as f64);
                Samples::new((n + 1) * l.length.get() - 1)
            })
            .max()
            .unwrap()
    };
    assert_eq!(
        network(vec![combs.clone()]).tail(TAIL_FLOOR),
        Tail::Finite(comb_ring(1e-3))
    );
    // In series each stage takes its share of the floor over the absolute sums of the others: the taps
    // sum to 3, the chain to 9 and the combs to the sum of `1 / (1 - g)` of their lines.
    let comb_sum: f64 = f
        .lines
        .iter()
        .map(|l| 1.0 / (1.0 - l.absorption.gain().get()))
        .sum();
    let all = network(vec![taps, chain, combs.clone()]).tail(TAIL_FLOOR);
    let stage_floor = |others: f64| 1e-3 / (3.0 * others);
    let want_all = Samples::new(252)
        + chain_frames(stage_floor(3.0 * comb_sum))
        + comb_ring(stage_floor(3.0 * 9.0));
    assert_eq!(all, Tail::Finite(want_all));
}

/// A matrix a network cannot have is named.
#[test]
fn a_matrix_that_does_not_fit_its_lines_is_refused() {
    let mut f = fdn(Matrix::Hadamard, 1.0, 1.0);
    assert_eq!(f.validate(), Ok(()));
    f.lines.pop();
    assert_eq!(f.validate(), Err(MatrixError::NotPowerOfTwo(3)));
}

/// Every trip is as long as the line, the excursion of a modulated line (and a frame for its read) and
/// the delay of a processor in the feedback, so the tail is the echo train of that trip and a decay
/// time stretches by it.
#[test]
fn the_loop_delay_and_the_excursion_lengthen_every_trip() {
    let gain = PerTripDecay::new(0.5).unwrap();
    let line = Line::new(frames(1_000), Absorption::new(gain, Pole::ZERO));
    let comb = |line: Line, delay: usize| {
        Fdn::new(vec![line], Matrix::Identity).with_loop_delay(Samples::new(delay))
    };
    let tail = |f: &Fdn| f.tail(RATE, TAIL_FLOOR);
    // The echoes past the `n`th of a gain of one half sum to `0.5^n / 0.5`: eleven trips to a thousandth,
    // the first echo at the line's length and the others a trip later.
    let train = |tap: usize, trip: usize| Tail::Finite(Samples::new(11 * trip + tap - 1));
    assert_eq!(tail(&comb(line, 0)), train(1_000, 1_000));
    assert_eq!(tail(&comb(line, 200)), train(1_000, 1_200));
    // A line that moves has no exact echoes: the bound is past the exact train of its longest trip.
    let moving = line.with_excursion(Samples::new(30));
    for delay in [0, 200] {
        let (Tail::Finite(moved), Tail::Finite(longest)) =
            (tail(&comb(moving, delay)), train(1_031, 1_031 + delay))
        else {
            panic!("finite")
        };
        assert!(moved >= longest, "{moved:?} {longest:?}");
    }
    // The decay time is that of the longer trip, at any frequency.
    let [dc, nyquist] = comb(line, 0).rt60(RATE).map(Option::unwrap);
    let [dc_late, nyquist_late] = comb(line, 250).rt60(RATE).map(Option::unwrap);
    assert!((dc_late.get() / dc.get() - 1.25).abs() < 1e-12);
    assert!((nyquist_late.get() / nyquist.get() - 1.25).abs() < 1e-12);
    // Through a mixing matrix too, and a delay does not make a lossless loop finite.
    let mixed = |delay: usize| {
        Fdn::new(vec![line; 4], Matrix::Hadamard).with_loop_delay(Samples::new(delay))
    };
    let (Tail::Finite(a), Tail::Finite(b)) = (tail(&mixed(0)), tail(&mixed(300))) else {
        panic!("finite")
    };
    assert!(b.get() >= a.get() + 300);
    let lossless = Fdn::new(
        vec![Line::new(frames(1_000), Absorption::LOSSLESS)],
        Matrix::Identity,
    );
    assert_eq!(
        tail(&lossless.with_loop_delay(Samples::new(500))),
        Tail::Unbounded
    );
}

/// The impulse response of a chain of all-passes, each `(delay, g, lattice)`, over `len` frames: the
/// lattice `y[n] = -g x[n] + x[n - D] + g y[n - D]`, or the Freeverb form `v[n] = x[n] + g v[n - D]`,
/// `y[n] = v[n - D] - x[n]`.
fn chain_response(chain: &[(usize, f64, bool)], x: &[f64]) -> Vec<f64> {
    let mut signal = x.to_vec();
    for &(d, g, lattice) in chain {
        let input = signal.clone();
        let mut inner = vec![0.0; input.len()];
        for n in 0..input.len() {
            let back = |v: &[f64]| if n >= d { v[n - d] } else { 0.0 };
            if lattice {
                inner[n] = -g * input[n] + back(&input) + g * back(&signal);
                signal[n] = inner[n];
            } else {
                inner[n] = input[n] + g * back(&inner);
                signal[n] = back(&inner) - input[n];
            }
        }
        if lattice {
            signal = inner;
        }
    }
    signal
}

/// An all-pass of either form has `|h[0]| <= 1` and `|h[k D]| <= |g|^(k - 1)`, so the absolute sum is at
/// most `1 + 1 / (1 - |g|)` and the echoes past the `n`th at most `|g|^n / (1 - |g|)`: the lattice sums
/// to `1 + 2 g`, the Freeverb form to `1 + 1 / (1 - g)`, and the bound is not above the second's, which
/// an `(1 + 2 g)` per all-pass (the lattice's alone) falls short of.
#[test]
fn an_all_pass_sums_to_at_most_one_and_the_geometric_series_of_its_gain() {
    let d = 7;
    for g in [-0.7, -0.2, 0.1, 0.5, 0.7, 0.9] {
        let mut x = vec![0.0; 4_000];
        x[0] = 1.0;
        for lattice in [true, false] {
            let h = chain_response(&[(d, g, lattice)], &x);
            let bound = 1.0 + 1.0 / (1.0 - g.abs());
            let sum: f64 = h.iter().map(|v| v.abs()).sum();
            assert!(
                sum <= bound * (1.0 + 1e-9),
                "{g} {lattice}: {sum} past {bound}"
            );
            let want = if lattice {
                1.0 + 2.0 * g.abs()
            } else {
                1.0 + 1.0 / (1.0 - g.abs())
            };
            assert!(
                g < 0.0 && lattice || (sum - want).abs() < 1e-6 * want,
                "{g} {lattice}: {sum} against {want}"
            );
            for n in 0..30usize {
                let rest: f64 = h[(n * d + 1)..].iter().map(|v| v.abs()).sum();
                assert!(
                    rest <= g.abs().powi(n as i32) / (1.0 - g.abs()) * (1.0 + 1e-9),
                    "{g} {lattice} {n}: {rest}"
                );
            }
        }
    }
    // The Freeverb form at one half sums to 3, above `1 + 2 g` = 2.
    let mut x = vec![0.0; 400];
    x[0] = 1.0;
    let h = chain_response(&[(5, 0.5, false)], &x);
    assert!((h.iter().map(|v| v.abs()).sum::<f64>() - 3.0).abs() < 1e-9);
}

/// The tail of an all-pass chain covers the worst input of either form, at -60 and -120 dB and gains up
/// to 0.9: the input of the response's signs, reversed, adds every echo past the tail, and the output
/// is under the floor of the input's peak after it. A tail that is the exact echo train of the
/// first-echo figure (`g^n` under the floor, not `g^n / (1 - g)`) is past by the worst input.
#[test]
fn the_all_pass_chain_tail_covers_the_worst_input() {
    for floor in [TAIL_FLOOR, tutti_units::Db::new(-120.0)] {
        for g in [0.3, 0.5, 0.7, 0.9] {
            let coefficient = AllPassCoefficient::new(g).unwrap();
            let delays = [37usize, 29];
            let stage = Stage::AllPass(
                delays
                    .map(|delay| AllPass {
                        delay: frames(delay),
                        gain: coefficient,
                    })
                    .to_vec(),
            );
            let Tail::Finite(tail) = network(vec![stage]).tail(floor) else {
                panic!("finite")
            };
            let tail = tail.get();
            let length = tail;
            for lattice in [true, false] {
                let chain: Vec<(usize, f64, bool)> =
                    delays.iter().map(|&d| (d, g, lattice)).collect();
                let mut x = vec![0.0; 2 * tail + 2 * length];
                x[0] = 1.0;
                let h = chain_response(&chain, &x);
                let worst = tutti_dsp_fixtures::ring_longest_input(&h, tail, length);
                let mut padded = worst.clone();
                padded.resize(2 * length + tail, 0.0);
                let out = chain_response(&chain, &padded);
                tutti_dsp_fixtures::assert_tail_covers(
                    &format!("g {g} lattice {lattice} {floor:?}"),
                    &worst,
                    tail,
                    floor,
                    &[&out],
                );
            }
        }
    }
}
