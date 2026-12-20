use core::num::NonZeroUsize;
use tutti_dsp_lti::TAIL_FLOOR;

use tutti_dsp_delay_line::echo_train;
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
    Network { rate: RATE, stages }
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
    // One line that keeps a hair less than all it carries is no longer lossless.
    let mut damped = lossless;
    damped.lines[2].absorption = Absorption::new(PerTripDecay::new(0.999_999).unwrap(), Pole::ZERO);
    let n = network(vec![Stage::Fdn(damped)]);
    assert!(!n.is_lossless());
    assert!(matches!(n.tail(TAIL_FLOOR), Tail::Finite(_)));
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
/// spreads it), an all-pass chain rings its echo trains in turn, and a combs' network rings as long
/// as its longest echo train.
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
    // A coefficient of one half falls 60 dB in 10 trips: the first echo and ten more.
    let train = |d: usize| Samples::new(11 * (d + 2));
    let want = train(556) + train(441);
    assert_eq!(
        network(vec![chain.clone()]).tail(TAIL_FLOOR),
        Tail::Finite(want)
    );
    let combs = Stage::Fdn(fdn(Matrix::Identity, 2.0, 2.0));
    let Tail::Finite(ring) = network(vec![combs.clone()]).tail(TAIL_FLOOR) else {
        panic!("finite")
    };
    // The slowest comb is the longest line (the same decay time on every line falls fewest trips there).
    let g = Absorption::from_rt60(
        frames(1_801),
        Some(Seconds::new(2.0)),
        Some(Seconds::new(2.0)),
        RATE,
    )
    .unwrap()
    .gain()
    .get();
    let trips = (-60.0f64 / (20.0 * g.log10())).ceil() as usize;
    assert_eq!(ring, Samples::new((1 + trips) * (1_801 + 2)));
    let all = network(vec![taps, chain, combs]).tail(TAIL_FLOOR);
    assert_eq!(all, Tail::Finite(Samples::new(252) + want + ring));
}

/// A matrix a network cannot have is named.
#[test]
fn a_matrix_that_does_not_fit_its_lines_is_refused() {
    let mut f = fdn(Matrix::Hadamard, 1.0, 1.0);
    assert_eq!(f.validate(), Ok(()));
    f.lines.pop();
    assert_eq!(f.validate(), Err(MatrixError::NotPowerOfTwo(3)));
}

/// Every trip is as long as the line, the excursion of a modulated line, the delay of a processor in the
/// feedback and the group delay of the loop filter, so the tail is the echo train of that trip and a
/// decay time stretches by it.
#[test]
fn the_loop_delay_and_the_excursion_lengthen_every_trip() {
    let gain = PerTripDecay::new(0.5).unwrap();
    let line = Line::new(frames(1_000), Absorption::new(gain, Pole::ZERO));
    let comb = |line: Line, delay: usize| {
        Fdn::new(vec![line], Matrix::Identity).with_loop_delay(Samples::new(delay))
    };
    let train = |trip: usize| Tail::Finite(echo_train(trip, 0.5));
    assert_eq!(comb(line, 0).tail(TAIL_FLOOR), train(1_000));
    assert_eq!(comb(line, 200).tail(TAIL_FLOOR), train(1_200));
    assert_eq!(
        comb(line.with_excursion(Samples::new(30)), 0).tail(TAIL_FLOOR),
        train(1_030)
    );
    assert_eq!(
        comb(line.with_excursion(Samples::new(30)), 200).tail(TAIL_FLOOR),
        train(1_230)
    );
    // The decay time is that of the longer trip, at any frequency.
    let [dc, nyquist] = comb(line, 0).rt60(RATE).map(Option::unwrap);
    let [dc_late, nyquist_late] = comb(line, 250).rt60(RATE).map(Option::unwrap);
    assert!((dc_late.get() / dc.get() - 1.25).abs() < 1e-12);
    assert!((nyquist_late.get() / nyquist.get() - 1.25).abs() < 1e-12);
    // Through a mixing matrix too, and a delay does not make a lossless loop finite.
    let mixed = |delay: usize| {
        Fdn::new(vec![line; 4], Matrix::Hadamard).with_loop_delay(Samples::new(delay))
    };
    let (Tail::Finite(a), Tail::Finite(b)) =
        (mixed(0).tail(TAIL_FLOOR), mixed(300).tail(TAIL_FLOOR))
    else {
        panic!("finite")
    };
    assert!(b.get() >= a.get() + 300);
    let lossless = Fdn::new(
        vec![Line::new(frames(1_000), Absorption::LOSSLESS)],
        Matrix::Identity,
    );
    assert_eq!(
        lossless.with_loop_delay(Samples::new(500)).tail(TAIL_FLOOR),
        Tail::Unbounded
    );
}
