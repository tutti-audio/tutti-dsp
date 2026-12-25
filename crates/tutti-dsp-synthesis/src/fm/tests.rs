use core::f64::consts::TAU;

use tutti_buffers::MaxBlock;
use tutti_dsp_fir::OversamplingFactor;
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Amplitude, FrequencyRatio, Hz, ModulationIndex, SampleRate, Samples};

use super::*;
use tutti_dsp_fixtures::lock_in;

const RATE: SampleRate = SampleRate::HZ_48000;
/// A window of whole periods of every multiple of 10 Hz at 48 kHz.
const WINDOW: usize = 4800;
const BLOCK: usize = 1024;

fn ratio(x: f64) -> OperatorFrequency {
    OperatorFrequency::Ratio(FrequencyRatio::new(x).unwrap())
}

fn operator(k: u8) -> Operator {
    Operator::new(k).unwrap()
}

fn count(n: u8) -> OperatorCount {
    OperatorCount::new(n).unwrap()
}

fn controls(frequency: f64, index: f64, feedback: f64) -> FmControls {
    FmControls {
        frequency: Hz::new(frequency),
        level: Amplitude::UNITY,
        index: ModulationIndex::new(index).unwrap(),
        feedback: ModulationIndex::new(feedback).unwrap(),
    }
}

/// `frames` frames of `voice` in blocks of at most [`BLOCK`].
fn render(voice: &mut FmVoice<f64>, frames: usize) -> Vec<f64> {
    let mut out = vec![0.0; frames];
    for chunk in out.chunks_mut(BLOCK) {
        voice.process(chunk).unwrap();
    }
    out
}

fn voice(patch: FmPatch, factor: OversamplingFactor, c: &FmControls) -> FmVoice<f64> {
    let mut v = FmVoice::<f64>::new(
        patch,
        Oversampling::new(factor),
        RATE,
        MaxBlock::new(Samples::new(BLOCK)).unwrap(),
        Samples::ZERO,
    )
    .unwrap();
    v.retarget(c);
    v
}

/// The stack's next sample at the controls its ramps are at.
fn tick(stack: &mut Stack<f64>) -> f64 {
    let one = Samples::new(1);
    let level = stack.level.block(one).value_at(0);
    let index = stack.index.block(one).value_at(0);
    let feedback = stack.feedback.block(one).value_at(0);
    stack.tick(level, index, feedback)
}

/// `J_n(x)` from its series `sum (-1)^m / (m! (m + n)!) (x / 2)^(2m + n)`, for an integer `n`.
fn bessel_j(n: i32, x: f64) -> f64 {
    if n < 0 {
        return if n % 2 == 0 { 1.0 } else { -1.0 } * bessel_j(-n, x);
    }
    let n = n as u32;
    let mut term = (x / 2.0).powi(n as i32) / (1..=n).map(f64::from).product::<f64>();
    let mut sum = term;
    for m in 1..60 {
        term *= -(x / 2.0).powi(2) / (f64::from(m) * f64::from(m + n));
        sum += term;
    }
    sum
}

/// The half-bands' ripple for their default 100 dB, `10^(-100/20)` a stage and twice that by
/// Kaiser's estimate, over the stages of `factor`: the error of a line of at most unit
/// amplitude after the down-sampler.
fn ripple(factor: OversamplingFactor) -> f64 {
    2.0 * 1e-5 * f64::from(factor.get().trailing_zeros())
}

/// The amplitude `J`, signed, of the line at `hz` in a window of whole periods of `x[n] = J sin(w
/// (n - delay))`: the line reads `(re, im) = (-J sin(w delay), -J cos(w delay))`.
fn line(window: &[f64], hz: f64, delay: f64) -> f64 {
    let (re, im) = lock_in(window, Hz::new(hz), RATE);
    let wd = TAU * hz * delay / RATE.get();
    -im * wd.cos() - re * wd.sin()
}

/// `sin(2 pi fc t + I sin(2 pi fm t)) = sum_k J_k(I) sin(2 pi (fc + k fm) t)`: a two-operator
/// chain (modulator at `fm`, carrier at `fc`, both unit level) has the line at `fc + k fm` at
/// the amplitude `J_k(I)`, signed. The window is whole periods of every line, so a line is read
/// without leakage, and the output's delay is the down-sampler's linear-phase delay. The bound
/// is the half-bands' ripple (a line's amplitude is at most 1); the lines past `|k| = 8` are
/// under `1e-6`, and a line below 0 Hz folds onto one of them.
#[test]
fn the_sidebands_of_two_operator_pm_are_bessel_functions_of_the_index() {
    let (fm, fc) = (1_000.0, 10_000.0);
    let patch = FmPatch::new(Algorithm::chain(count(2))).with_operators(&[
        OperatorSpec::new(ratio(1.0)),
        OperatorSpec::new(ratio(10.0)),
    ]);
    for factor in [OversamplingFactor::X2, OversamplingFactor::X4] {
        for index in [0.5, 1.5, 2.4] {
            let mut v = voice(patch, factor, &controls(fm, index, 0.0));
            let delay = v.delay().get();
            let out = render(&mut v, 2 * WINDOW);
            for k in -8..=8 {
                let got = line(&out[WINDOW..], fc + f64::from(k) * fm, delay);
                let want = bessel_j(k, index);
                assert!(
                    (got - want).abs() <= ripple(factor),
                    "factor {factor:?} index {index} line {k}: {got} against {want}"
                );
            }
        }
    }
}

/// The same law at an index of 4, where the sidebands run to the 12th: the lines from `k = -6`
/// (4 kHz) to `k = 12` (22 kHz) are `J_k(4)`; the ones below fold at 0 Hz onto lines of lower
/// order, which is why the window starts there.
#[test]
fn the_sidebands_at_a_large_index_are_bessel_functions_up_to_the_twelfth() {
    let (fm, fc) = (1_000.0, 10_000.0);
    let patch = FmPatch::new(Algorithm::chain(count(2))).with_operators(&[
        OperatorSpec::new(ratio(1.0)),
        OperatorSpec::new(ratio(10.0)),
    ]);
    let factor = OversamplingFactor::X4;
    let mut v = voice(patch, factor, &controls(fm, 4.0, 0.0));
    let delay = v.delay().get();
    let out = render(&mut v, 2 * WINDOW);
    for k in -6..=12 {
        let got = line(&out[WINDOW..], fc + f64::from(k) * fm, delay);
        let want = bessel_j(k, 4.0);
        assert!(
            (got - want).abs() <= ripple(factor),
            "line {k}: {got} against {want}"
        );
    }
}

/// At index 0 the carrier is a sine of unit amplitude at its frequency and nothing else:
/// J_0(0) = 1 and J_k(0) = 0.
#[test]
fn at_index_zero_the_carrier_is_a_unit_sine() {
    let patch = FmPatch::new(Algorithm::chain(count(2))).with_operators(&[
        OperatorSpec::new(ratio(1.0)),
        OperatorSpec::new(ratio(10.0)),
    ]);
    let mut v = voice(patch, OversamplingFactor::X2, &controls(1_000.0, 0.0, 0.0));
    let delay = v.delay().get();
    let out = render(&mut v, 2 * WINDOW);
    let window = &out[WINDOW..];
    for (hz, want) in [
        (10_000.0, 1.0),
        (9_000.0, 0.0),
        (11_000.0, 0.0),
        (1_000.0, 0.0),
    ] {
        assert!(
            (line(window, hz, delay) - want).abs() <= ripple(OversamplingFactor::X2),
            "line {hz}"
        );
    }
}

/// An operator with no feedback is `sin(2 pi n f / fs)`, `n` counted from phase 0.
#[test]
fn without_feedback_an_operator_is_the_sine_of_its_phase() {
    let patch = FmPatch::new(Algorithm::parallel(count(1)))
        .with_operators(&[OperatorSpec::new(ratio(1.0))]);
    let mut stack = Stack::<f64>::new(patch, Samples::ZERO);
    stack.retarget(&controls(1_234.5, 0.0, 0.0), RATE);
    for n in 0..4_000 {
        let want = (TAU * 1_234.5 * f64::from(n) / RATE.get()).sin();
        assert!((tick(&mut stack) - want).abs() < 1e-10, "sample {n}");
    }
}

/// The feedback is the average of the last two outputs:
/// `y[n] = sin(2 pi n f / fs + beta (y[n-1] + y[n-2]) / 2)`, from `y[-1] = y[-2] = 0`.
#[test]
fn self_feedback_is_the_average_of_the_last_two_outputs() {
    let route = Route {
        modulator: operator(0),
        target: operator(0),
    };
    let algorithm = Algorithm::try_from((count(1), &[route][..], &[operator(0)][..])).unwrap();
    let patch = FmPatch::new(algorithm).with_operators(&[OperatorSpec::new(ratio(1.0))]);
    let beta = 1.0;
    let mut stack = Stack::<f64>::new(patch, Samples::ZERO);
    stack.retarget(&controls(1_000.0, 0.0, beta), RATE);
    let (mut y1, mut y2) = (0.0_f64, 0.0_f64);
    for n in 0..200 {
        let want = (TAU * 1_000.0 * f64::from(n) / RATE.get() + beta * (y1 + y2) / 2.0).sin();
        let got = tick(&mut stack);
        assert!((got - want).abs() < 1e-9, "sample {n}");
        (y2, y1) = (y1, want);
    }
}

/// An operator's output is a sine, so a voice of one carrier is within `[-1, 1]` for every
/// feedback, however large: the feedback moves the phase and never the amplitude.
#[test]
fn the_fed_back_operator_stays_within_unit_amplitude_for_every_feedback() {
    let route = Route {
        modulator: operator(0),
        target: operator(0),
    };
    let algorithm = Algorithm::try_from((count(1), &[route][..], &[operator(0)][..])).unwrap();
    let patch = FmPatch::new(algorithm).with_operators(&[OperatorSpec::new(ratio(1.0))]);
    for beta in [0.0, 0.25, 1.0, 2.0, 4.0, 16.0, 1_000.0, 1e9] {
        let mut stack = Stack::<f64>::new(patch, Samples::ZERO);
        stack.retarget(&controls(997.0, 0.0, beta), RATE);
        for n in 0..20_000 {
            let y = tick(&mut stack);
            assert!(y.abs() <= 1.0, "beta {beta} sample {n}: {y}");
        }
    }
}

/// With the feedback at 0 the self-routed operator is the same pure sine as without the route,
/// through the oversampling too: unit amplitude at its frequency, nothing at its harmonics.
#[test]
fn zero_feedback_is_a_pure_sine_through_the_oversampling() {
    let route = Route {
        modulator: operator(0),
        target: operator(0),
    };
    let algorithm = Algorithm::try_from((count(1), &[route][..], &[operator(0)][..])).unwrap();
    let patch = FmPatch::new(algorithm).with_operators(&[OperatorSpec::new(ratio(1.0))]);
    let mut v = voice(patch, OversamplingFactor::X2, &controls(2_000.0, 0.0, 0.0));
    let delay = v.delay().get();
    let out = render(&mut v, 2 * WINDOW);
    let window = &out[WINDOW..];
    for (hz, want) in [(2_000.0, 1.0), (4_000.0, 0.0), (6_000.0, 0.0)] {
        assert!(
            (line(window, hz, delay) - want).abs() <= ripple(OversamplingFactor::X2),
            "line {hz}"
        );
    }
}

/// A fixed-frequency operator plays its own frequency whatever the voice's.
#[test]
fn a_fixed_operator_ignores_the_voice_frequency() {
    let patch = FmPatch::new(Algorithm::parallel(count(1))).with_operators(&[OperatorSpec::new(
        OperatorFrequency::Fixed(Hz::new(3_000.0)),
    )]);
    let mut v = voice(patch, OversamplingFactor::X2, &controls(440.0, 0.0, 0.0));
    let delay = v.delay().get();
    let out = render(&mut v, 2 * WINDOW);
    let got = line(&out[WINDOW..], 3_000.0, delay);
    assert!((got - 1.0).abs() <= ripple(OversamplingFactor::X2), "{got}");
}

/// Carriers sum at their levels, and a modulator is not heard: three operators in parallel at
/// levels 0.5, 0.25 and 0.125 have lines of exactly those amplitudes, and an algorithm with
/// operator 0 as a modulator only has no line at its frequency.
#[test]
fn carriers_are_heard_at_their_levels_and_modulators_are_not() {
    let specs = [
        OperatorSpec {
            level: Amplitude::new(0.5).unwrap(),
            ..OperatorSpec::new(ratio(1.0))
        },
        OperatorSpec {
            level: Amplitude::new(0.25).unwrap(),
            ..OperatorSpec::new(ratio(2.0))
        },
        OperatorSpec {
            level: Amplitude::new(0.125).unwrap(),
            ..OperatorSpec::new(ratio(3.0))
        },
    ];
    let mut v = voice(
        FmPatch::new(Algorithm::parallel(count(3))).with_operators(&specs),
        OversamplingFactor::X2,
        &controls(1_000.0, 0.0, 0.0),
    );
    let delay = v.delay().get();
    let out = render(&mut v, 2 * WINDOW);
    for (hz, want) in [(1_000.0, 0.5), (2_000.0, 0.25), (3_000.0, 0.125)] {
        let got = line(&out[WINDOW..], hz, delay);
        assert!(
            (got - want).abs() <= ripple(OversamplingFactor::X2),
            "line {hz}"
        );
    }
    let muted = Algorithm::try_from((count(2), &[][..], &[operator(1)][..])).unwrap();
    let mut v = voice(
        FmPatch::new(muted)
            .with_operators(&[OperatorSpec::new(ratio(1.0)), OperatorSpec::new(ratio(2.0))]),
        OversamplingFactor::X2,
        &controls(1_000.0, 0.0, 0.0),
    );
    let out = render(&mut v, 2 * WINDOW);
    let (re, im) = lock_in(&out[WINDOW..], Hz::new(1_000.0), RATE);
    assert!(re.hypot(im) <= ripple(OversamplingFactor::X2));
}

#[test]
fn an_algorithm_refuses_what_cannot_be_evaluated() {
    let route = |modulator, target| Route {
        modulator: operator(modulator),
        target: operator(target),
    };
    assert_eq!(
        Algorithm::try_from((count(3), &[route(2, 1)][..], &[operator(2)][..])),
        Err(AlgorithmError::Backwards { route: route(2, 1) })
    );
    assert_eq!(
        Algorithm::try_from((count(2), &[route(0, 2)][..], &[operator(1)][..])),
        Err(AlgorithmError::NoSuchOperator {
            operator: operator(2),
            count: count(2)
        })
    );
    assert_eq!(
        Algorithm::try_from((count(2), &[][..], &[operator(3)][..])),
        Err(AlgorithmError::NoSuchOperator {
            operator: operator(3),
            count: count(2)
        })
    );
    assert_eq!(
        Algorithm::try_from((count(2), &[route(0, 1)][..], &[][..])),
        Err(AlgorithmError::NoCarrier)
    );
}

/// A chain has operator `k - 1` modulating `k` with the last operator the carrier; a parallel
/// algorithm modulates nothing and hears everything.
#[test]
fn the_chain_and_the_parallel_algorithm_have_their_routes() {
    let chain = Algorithm::chain(count(4));
    for j in 0..4 {
        for k in 0..4 {
            assert_eq!(
                chain.has_route(operator(j), operator(k)),
                k == j + 1,
                "{j} -> {k}"
            );
        }
        assert_eq!(chain.is_carrier(operator(j)), j == 3);
    }
    let parallel = Algorithm::parallel(count(6));
    for j in 0..6 {
        assert!(parallel.is_carrier(operator(j)));
        assert!(!parallel.has_route(operator(j), operator(5)));
    }
}

/// The specs go to operators in order up to the count: one past it is unused, and an operator
/// without one is at the voice's frequency at unity level.
#[test]
fn a_patch_gives_its_specs_to_the_operators_in_order_up_to_the_count() {
    let spec = |r| OperatorSpec::new(ratio(r));
    let unset = OperatorSpec::new(ratio(1.0));
    let two = Algorithm::chain(count(2));
    let long = FmPatch::new(two).with_operators(&[spec(3.0), spec(5.0), spec(7.0)]);
    assert_eq!(long.operators[..3], [spec(3.0), spec(5.0), unset]);
    let short = FmPatch::new(two).with_operators(&[spec(3.0)]);
    assert_eq!(short.operators[..2], [spec(3.0), unset]);
}

/// The counts and the place of an operator are range-checked and never clamp.
#[test]
fn the_operator_types_keep_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: OperatorCount::new,
        get: OperatorCount::get,
        valid: &[1, 3, 6],
        invalid: &[0, 7, u8::MAX],
    });
    check_range_contract(&RangeContract {
        new: Operator::new,
        get: Operator::get,
        valid: &[0, 3, 5],
        invalid: &[6, u8::MAX],
    });
}

/// Any cut of the stream into blocks renders the same samples, bit for bit: the operators' phases
/// and the half-band filters' lines run on across a block.
#[test]
fn any_cut_of_the_stream_into_blocks_renders_the_same_samples() {
    let patch = FmPatch::new(Algorithm::chain(count(3))).with_operators(&[
        OperatorSpec::new(ratio(1.0)),
        OperatorSpec::new(ratio(2.0)),
        OperatorSpec::new(ratio(1.0)),
    ]);
    let c = controls(777.0, 1.5, 0.0);
    let mut whole = voice(patch, OversamplingFactor::X4, &c);
    let reference = render(&mut whole, 3_000);
    for size in [1, 7, 37, 500] {
        let mut v = voice(patch, OversamplingFactor::X4, &c);
        let mut out = vec![0.0; 3_000];
        for chunk in out.chunks_mut(size) {
            v.process(chunk).unwrap();
        }
        assert_eq!(out, reference, "blocks of {size}");
    }
}

/// A block longer than the one the voice was built for is refused, and nothing is rendered.
#[test]
fn a_block_past_the_prepared_length_is_refused() {
    let patch = FmPatch::new(Algorithm::parallel(count(1)));
    let mut v = voice(patch, OversamplingFactor::X2, &controls(440.0, 0.0, 0.0));
    let mut out = vec![0.5; BLOCK + 1];
    let refused = v.process(&mut out).unwrap_err();
    assert_eq!(refused.max, Samples::new(BLOCK));
    assert!(out.iter().all(|&y| y == 0.5));
}

/// A NaN that reaches the feedback does not stay: the block that wrote it is passed on, and the
/// voice recovers with the next, whatever the feedback. No control writes one, so the test puts it
/// there.
#[test]
fn a_nan_in_the_recursion_is_gone_after_the_block_that_wrote_it() {
    let route = |modulator, target| Route {
        modulator: operator(modulator),
        target: operator(target),
    };
    let algorithm = Algorithm::try_from((
        count(3),
        &[route(0, 2), route(1, 2), route(2, 2)][..],
        &[operator(2)][..],
    ))
    .unwrap();
    let patch = FmPatch::new(algorithm);
    let mut v: FmVoice<f32> = patch
        .voice(
            Oversampling::new(OversamplingFactor::X2),
            RATE,
            MaxBlock::new(Samples::new(BLOCK)).unwrap(),
            Samples::ZERO,
        )
        .unwrap();
    let mut block = vec![0.0f32; 256];
    v.retarget(&FmControls {
        frequency: Hz::new(1_000.0),
        feedback: ModulationIndex::new(1.0).unwrap(),
        ..FmControls::DEFAULT
    });
    v.stack.history[2] = [f32::NAN; 2];
    v.process(&mut block).unwrap();
    assert!(
        block.iter().any(|y| y.is_nan()),
        "the block carries the NaN"
    );
    v.retarget(&FmControls {
        frequency: Hz::new(1_000.0),
        feedback: ModulationIndex::new(1.0).unwrap(),
        ..FmControls::DEFAULT
    });
    for _ in 0..3 {
        v.process(&mut block).unwrap();
        assert!(block.iter().all(|y| y.is_finite() && y.abs() <= 1.0 + 1e-5));
    }
}

/// A clone is a voice of its own at the same place: the two render the same samples, and moving
/// one does not move the other.
#[test]
fn a_clone_renders_what_the_original_does_and_not_in_step() {
    let patch = FmPatch::new(Algorithm::chain(count(2)));
    let mut a = voice(patch, OversamplingFactor::X2, &controls(500.0, 2.0, 0.0));
    render(&mut a, 300);
    let mut b = a.clone();
    assert_eq!(render(&mut a, 200), render(&mut b, 200));
    render(&mut b, 100);
    let mut c = voice(patch, OversamplingFactor::X2, &controls(500.0, 2.0, 0.0));
    render(&mut c, 500);
    assert_eq!(render(&mut a, 100), render(&mut c, 100));
}

/// The value of a ramp from `from` to `to` over `steps` frames at frame `i` after the retarget:
/// frame 0 is step 1, and from step `steps` on it is `to`.
fn ramped(from: f64, to: f64, steps: usize, i: usize) -> f64 {
    from + (to - from) * ((i + 1).min(steps) as f64 / steps as f64)
}

fn smoothed(
    patch: FmPatch,
    factor: OversamplingFactor,
    c: &FmControls,
    steps: usize,
) -> FmVoice<f64> {
    let mut v = FmVoice::<f64>::new(
        patch,
        Oversampling::new(factor),
        RATE,
        MaxBlock::new(Samples::new(BLOCK)).unwrap(),
        Samples::new(steps),
    )
    .unwrap();
    v.retarget(c);
    v
}

/// **A level step reaches its target on the ramp's last frame, with no jump.** The sine of one
/// carrier at 1 kHz, whose level goes from 1 to 1/4 over 200 frames, is the sine times the line
/// `1 - 0.75 (i + 1) / 200` from the first frame (a step of at most 0.00375 from 1, not 0.75) and
/// is exactly `sin / 4` from frame 199 on.
#[test]
fn a_level_step_is_a_line_that_lands_on_its_last_frame() {
    let patch = FmPatch::new(Algorithm::parallel(count(1)))
        .with_operators(&[OperatorSpec::new(ratio(1.0))]);
    let mut stack = Stack::<f64>::new(patch, Samples::new(200));
    stack.retarget(&controls(1_000.0, 0.0, 0.0), RATE);
    stack.retarget(
        &FmControls {
            level: Amplitude::new(0.25).unwrap(),
            ..controls(1_000.0, 0.0, 0.0)
        },
        RATE,
    );
    for i in 0..400 {
        let sine = (TAU * 1_000.0 * i as f64 / RATE.get()).sin();
        let want = sine * ramped(1.0, 0.25, 200, i);
        assert!((tick(&mut stack) - want).abs() <= 1e-12, "frame {i}");
    }
}

/// The index is the same line: `y = sin(2 pi fc t + I(i) sin(2 pi fm t))` with `I` going from 0 to
/// 2 over 200 frames, in a chain whose modulator is at 1 kHz and carrier at 3 kHz.
#[test]
fn an_index_step_is_a_line_that_lands_on_its_last_frame() {
    let patch = FmPatch::new(Algorithm::chain(count(2)))
        .with_operators(&[OperatorSpec::new(ratio(1.0)), OperatorSpec::new(ratio(3.0))]);
    let mut stack = Stack::<f64>::new(patch, Samples::new(200));
    stack.retarget(&controls(1_000.0, 0.0, 0.0), RATE);
    stack.retarget(&controls(1_000.0, 2.0, 0.0), RATE);
    for i in 0..400 {
        let t = i as f64 / RATE.get();
        let want = (TAU * 3_000.0 * t + ramped(0.0, 2.0, 200, i) * (TAU * 1_000.0 * t).sin()).sin();
        assert!((tick(&mut stack) - want).abs() <= 1e-9, "frame {i}");
    }
}

/// The feedback is the same line, in the recursion
/// `y[n] = sin(2 pi f n / fs + beta(n) (y[n-1] + y[n-2]) / 2)`, `beta` going from 0 to 3 over 100
/// frames.
#[test]
fn a_feedback_step_is_a_line_that_lands_on_its_last_frame() {
    let route = Route {
        modulator: operator(0),
        target: operator(0),
    };
    let algorithm = Algorithm::try_from((count(1), &[route][..], &[operator(0)][..])).unwrap();
    let patch = FmPatch::new(algorithm).with_operators(&[OperatorSpec::new(ratio(1.0))]);
    let mut stack = Stack::<f64>::new(patch, Samples::new(100));
    stack.retarget(&controls(1_000.0, 0.0, 0.0), RATE);
    stack.retarget(&controls(1_000.0, 0.0, 3.0), RATE);
    let (mut y1, mut y2) = (0.0_f64, 0.0_f64);
    for i in 0..300 {
        let beta = ramped(0.0, 3.0, 100, i);
        let want = (TAU * 1_000.0 * i as f64 / RATE.get() + beta * (y1 + y2) / 2.0).sin();
        assert!((tick(&mut stack) - want).abs() <= 1e-9, "frame {i}");
        (y2, y1) = (y1, want);
    }
}

/// A voice's `steps` are base-rate frames: at 4x oversampling the ramps run 4 steps per base frame
/// so that the level of a 1 kHz carrier, 1 to 0 over 480 frames, is the closed form read at the
/// voice's delay. A ramp of 480 oversampled frames would end four times early and differ by up to
/// 0.75 at frame 200. The bound is the half-bands' ripple plus the lowpass's smoothing of the
/// ramp's two corners.
#[test]
fn a_voice_counts_its_steps_in_base_frames() {
    let patch = FmPatch::new(Algorithm::parallel(count(1)))
        .with_operators(&[OperatorSpec::new(ratio(1.0))]);
    let mut v = smoothed(
        patch,
        OversamplingFactor::X4,
        &controls(1_000.0, 0.0, 0.0),
        480,
    );
    v.retarget(&FmControls {
        level: Amplitude::new(0.0).unwrap(),
        ..controls(1_000.0, 0.0, 0.0)
    });
    let out = render(&mut v, 1_000);
    let delay = v.delay().get();
    for (n, &y) in out.iter().enumerate().skip(100) {
        let t = n as f64 - delay;
        let level = ramped(1.0, 0.0, 480, t.floor() as usize);
        let want = (TAU * 1_000.0 * t / RATE.get()).sin() * level;
        assert!((y - want).abs() <= 5e-3, "frame {n}: {y} against {want}");
    }
    assert!(out[900..].iter().all(|y| y.abs() <= 1e-4));
}

/// The ramps are closed forms: the stream cut into blocks of 1, 7, 37 or 500 frames while the level,
/// index and feedback move is the stream in one, bit for bit.
#[test]
fn a_moving_ramp_renders_the_same_samples_in_any_cut() {
    let route = |modulator, target| Route {
        modulator: operator(modulator),
        target: operator(target),
    };
    let algorithm = Algorithm::try_from((
        count(2),
        &[route(0, 1), route(1, 1)][..],
        &[operator(1)][..],
    ))
    .unwrap();
    let patch = FmPatch::new(algorithm)
        .with_operators(&[OperatorSpec::new(ratio(1.0)), OperatorSpec::new(ratio(2.0))]);
    let moving = FmControls {
        level: Amplitude::new(0.3).unwrap(),
        ..controls(777.0, 1.5, 0.8)
    };
    let mut whole = smoothed(
        patch,
        OversamplingFactor::X2,
        &controls(777.0, 0.0, 0.0),
        700,
    );
    whole.retarget(&moving);
    let reference = render(&mut whole, 1_500);
    for size in [1, 7, 37, 500] {
        let mut v = smoothed(
            patch,
            OversamplingFactor::X2,
            &controls(777.0, 0.0, 0.0),
            700,
        );
        v.retarget(&moving);
        let mut out = vec![0.0; 1_500];
        for chunk in out.chunks_mut(size) {
            v.process(chunk).unwrap();
        }
        assert_eq!(out, reference, "blocks of {size}");
    }
}

/// `jump_to_target` takes the ramps to their targets: the voice then renders what a voice that
/// was built at those controls with no steps renders.
#[test]
fn jump_to_target_skips_the_transition() {
    let patch = FmPatch::new(Algorithm::chain(count(2)))
        .with_operators(&[OperatorSpec::new(ratio(1.0)), OperatorSpec::new(ratio(2.0))]);
    let target = FmControls {
        level: Amplitude::new(0.5).unwrap(),
        ..controls(600.0, 1.0, 0.0)
    };
    let mut jumped = smoothed(
        patch,
        OversamplingFactor::X2,
        &controls(600.0, 0.0, 0.0),
        480,
    );
    jumped.retarget(&target);
    jumped.jump_to_target();
    let mut direct = voice(patch, OversamplingFactor::X2, &target);
    assert_eq!(render(&mut jumped, 800), render(&mut direct, 800));
}

/// A voice feeds the oversampler the stack's ramped samples: its output is the stack, ticked one
/// frame at a time through the ramps at the oversampled rate (whose closed forms the three tests
/// above pin), taken down by the same half-bands. A chain with a self-feedback, its level, index
/// and feedback all moving over 50 base frames, makes each of the three ramps change the samples.
#[test]
fn a_voice_runs_the_stacks_ramps_through_the_oversampler() {
    let route = |modulator, target| Route {
        modulator: operator(modulator),
        target: operator(target),
    };
    let algorithm = Algorithm::try_from((
        count(2),
        &[route(0, 1), route(1, 1)][..],
        &[operator(1)][..],
    ))
    .unwrap();
    let patch = FmPatch::new(algorithm)
        .with_operators(&[OperatorSpec::new(ratio(1.0)), OperatorSpec::new(ratio(2.0))]);
    let start = controls(900.0, 0.5, 0.2);
    let target = FmControls {
        level: Amplitude::new(0.4).unwrap(),
        ..controls(900.0, 2.5, 1.5)
    };
    let mut v = smoothed(patch, OversamplingFactor::X2, &start, 50);
    v.retarget(&target);
    let out = render(&mut v, 200);

    let plan = Oversampling::new(OversamplingFactor::X2)
        .plan(RATE)
        .unwrap();
    let mut oversampler = plan.oversampler::<f64>(
        ChannelCount::MONO,
        MaxBlock::new(Samples::new(BLOCK)).unwrap(),
    );
    let mut stack = Stack::<f64>::new(patch, Samples::new(100));
    stack.retarget(&start, plan.high_rate());
    stack.retarget(&target, plan.high_rate());
    let mut high = oversampler.open(Samples::new(200)).unwrap();
    for y in high.plane_mut(0) {
        *y = tick(&mut stack);
    }
    let mut want = vec![0.0; 200];
    oversampler
        .downsample(&mut PlanesMut::mono(&mut want))
        .unwrap();
    assert_eq!(out, want);
}

/// A two-operator chain whose modulator is at a fixed 300 Hz, and a carrier that follows the voice.
fn moving_patch() -> FmPatch {
    FmPatch::new(Algorithm::chain(count(2))).with_operators(&[
        OperatorSpec::new(OperatorFrequency::Fixed(Hz::new(300.0))),
        OperatorSpec::new(ratio(1.0)),
    ])
}

/// Renders `frames` frames with `frequency` in octaves and `index` in radians, in blocks of the
/// `cuts` in turn.
fn drive(voice: &mut FmVoice<f64>, frequency: &[f64], index: &[f64], cuts: &[usize]) -> Vec<f64> {
    let mut out = vec![0.0; frequency.len()];
    let (mut at, mut k) = (0, 0);
    while at < out.len() {
        let end = out.len().min(at + cuts[k % cuts.len()]);
        k += 1;
        let signals = FmSignals {
            frequency: Modulation {
                law: Offset::Octaves,
                frames: &frequency[at..end],
            },
            index: Modulation {
                law: Offset::Linear,
                frames: &index[at..end],
            },
        };
        voice.process_modulated(signals, &mut out[at..end]).unwrap();
        at = end;
    }
    out
}

/// Constant offsets of an octave and of 0.75 rad are the voice set there, bit for bit, and signals
/// of zeros are `process`; a fixed operator does not follow the frequency.
#[test]
fn offsets_of_frequency_and_index_are_the_controls_moved() {
    let base = controls(440.0, 1.0, 0.2);
    let fresh = |c: &FmControls| voice(moving_patch(), OversamplingFactor::X4, c);
    let (zeros, one, more) = (vec![0.0; 2_000], vec![1.0; 2_000], vec![0.75; 2_000]);
    let plain = render(&mut fresh(&base), 2_000);
    assert_eq!(drive(&mut fresh(&base), &zeros, &zeros, &[512]), plain);
    let mut moved = fresh(&base);
    assert_eq!(
        drive(&mut moved, &one, &more, &[512]),
        render(&mut fresh(&controls(880.0, 1.75, 0.2)), 2_000)
    );
    // The offsets end with their call: the voice's own controls are as they were.
    moved.restart();
    assert_eq!(render(&mut moved, 2_000), plain);
    // An index that the offset takes under 0 is 0.
    assert_eq!(
        drive(&mut fresh(&base), &zeros, &vec![-5.0; 2_000], &[512]),
        render(&mut fresh(&controls(440.0, 0.0, 0.2)), 2_000)
    );
}

/// A signal is read frame by frame: a step at frame 700 leaves the output before it as it was and
/// shows within the delay of the filters. Cut anywhere, the output is the same bits.
#[test]
fn a_signal_is_read_every_frame_at_any_block_size() {
    let base = controls(440.0, 1.0, 0.0);
    let fresh = || voice(moving_patch(), OversamplingFactor::X2, &base);
    let zeros = vec![0.0; 1_500];
    let step: Vec<f64> = (0..1_500).map(|i| f64::from(i >= 700)).collect();
    let plain = drive(&mut fresh(), &zeros, &zeros, &[1_024]);
    let reach = 700 + 2 * fresh().delay().get().ceil() as usize + 2;
    for (frequency, index) in [(&step, &zeros), (&zeros, &step)] {
        let out = drive(&mut fresh(), frequency, index, &[1_024]);
        assert_eq!(out[..700], plain[..700]);
        assert_ne!(out[700..reach], plain[700..reach]);
    }
    let sweep: Vec<f64> = (0..1_500).map(|i| (i as f64 / 61.0).sin()).collect();
    let whole = drive(&mut fresh(), &sweep, &sweep, &[1_024]);
    for cuts in [&[1][..], &[7], &[3, 130, 1, 11]] {
        assert_eq!(drive(&mut fresh(), &sweep, &sweep, cuts), whole, "{cuts:?}");
    }
}

#[test]
fn a_short_signal_or_a_long_block_renders_nothing() {
    let mut v = voice(
        moving_patch(),
        OversamplingFactor::X2,
        &controls(440.0, 1.0, 0.0),
    );
    let (zeros, mut out) = (vec![0.0; 2 * BLOCK], vec![0.5; 2 * BLOCK]);
    let signals = |n: usize| FmSignals {
        frequency: Modulation {
            law: Offset::Octaves,
            frames: &zeros[..n],
        },
        index: Modulation {
            law: Offset::Linear,
            frames: &zeros[..n],
        },
    };
    assert!(matches!(
        v.process_modulated(signals(63), &mut out[..64]),
        Err(FmProcessError::Signal(_))
    ));
    assert!(matches!(
        v.process_modulated(signals(2 * BLOCK), &mut out),
        Err(FmProcessError::TooLong(_))
    ));
    assert!(out.iter().all(|&y| y == 0.5));
}

/// A depth past `1e6` rad plays as `1e6`, so the sums of modulations stay finite in `f32`: the
/// index, the feedback, the modulators' levels and the index's offsets, with every operator routed
/// to every one above it and to itself.
#[test]
fn a_depth_past_the_limit_plays_as_the_limit() {
    const FRAMES: usize = 256;
    let routed = core::array::from_fn(|k| ((2u16 << k) - 1) as u8);
    let algorithm = Algorithm {
        count: count(6),
        modulated_by: routed,
        carriers: 1 << 5,
    };
    let play = |depth: f64, offset: f32| {
        let mut specs = [OperatorSpec::new(ratio(1.0)); 6];
        for (k, spec) in specs.iter_mut().take(5).enumerate() {
            *spec = OperatorSpec::new(ratio(1.0 + 0.5 * k as f64));
            spec.level = Amplitude::new(depth).unwrap();
        }
        let mut v = FmVoice::<f32>::new(
            FmPatch::new(algorithm).with_operators(&specs),
            Oversampling::new(OversamplingFactor::X2),
            RATE,
            MaxBlock::new(Samples::new(FRAMES)).unwrap(),
            Samples::ZERO,
        )
        .unwrap();
        v.retarget(&controls(440.0, depth, depth));
        let mut steady = vec![0.0f32; FRAMES];
        v.process(&mut steady).unwrap();
        v.retarget(&controls(440.0, 0.0, 1.0));
        let index: Vec<f32> = (0..FRAMES)
            .map(|n| if n % 3 == 0 { -offset } else { offset })
            .collect();
        let frequency = [0.0f32; FRAMES];
        let signals = FmSignals {
            frequency: Modulation {
                law: Offset::Linear,
                frames: &frequency,
            },
            index: Modulation {
                law: Offset::Linear,
                frames: &index,
            },
        };
        let mut moved = vec![0.0f32; FRAMES];
        v.process_modulated(signals, &mut moved).unwrap();
        steady.extend(moved);
        steady
    };
    let limit = play(1e6, 1e6);
    assert!(limit.iter().any(|&y| y != 0.0));
    for (depth, offset) in [(f64::MAX, 3e38), (1e39, f32::MAX)] {
        let out = play(depth, offset);
        for (n, (y, want)) in out.iter().zip(&limit).enumerate() {
            assert!(y.is_finite(), "frame {n}: {y}");
            assert_eq!(y, want, "frame {n}");
        }
    }
}
