use super::*;
use crate::testing::{Polar, impulse, run};
use tutti_dsp_fixtures::{assert_close, assert_tail_covers, noise, tail_stimuli};
use tutti_dsp_lti::TAIL_FLOOR;

const RATE: SampleRate = SampleRate::HZ_48000;

fn stage(f: f64) -> OrthogonalAllPass<f64> {
    OrthogonalAllPass::new(Hz::new(f), RATE).unwrap()
}

fn energy(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum()
}

/// A stage at a frozen frequency is the direct-form all-pass of that frequency: the same transfer
/// function, so the same output from silence, and `From` is the same coefficients.
#[test]
fn a_frozen_stage_is_the_first_order_all_pass() {
    let x = noise(4_000, 5);
    for f in [20.0, 300.0, 800.0, 7_000.0, 23_000.0] {
        let orthogonal = stage(f);
        let direct = FirstOrder::<f64>::allpass(Hz::new(f), RATE).unwrap();
        assert_close(&run(&orthogonal, &x), &run(&direct, &x), 1e-12);
        let from: FirstOrder<f64> = orthogonal.into();
        assert!((from.b0 - direct.b0).abs() < 1e-14 && (from.a1 - direct.a1).abs() < 1e-14);
        assert_eq!(from.b1, 1.0);
    }
}

/// Smith's all-pass: gain 1 at every frequency and a quarter turn behind at the break frequency,
/// read from the impulse response by the DTFT.
#[test]
fn the_stage_has_unit_gain_and_a_quarter_turn_at_its_break_frequency() {
    let f = 2_000.0;
    let h = impulse(&stage(f), 20_000);
    let response_magnitude = |hz: f64| {
        let w = 2.0 * core::f64::consts::PI * hz / RATE.get();
        let (mut re, mut im) = (0.0, 0.0);
        for (n, &v) in h.iter().enumerate() {
            re += v * <f64 as Real>::cos(w * n as f64);
            im -= v * <f64 as Real>::sin(w * n as f64);
        }
        num_complex::Complex64::new(re, im)
    };
    for hz in [0.0, 100.0, 2_000.0, 9_000.0, 24_000.0] {
        assert!(
            (response_magnitude(hz).modulus() - 1.0).abs() < 1e-9,
            "{hz} Hz"
        );
    }
    let quarter = response_magnitude(f).argument();
    assert!(
        (quarter + core::f64::consts::FRAC_PI_2).abs() < 1e-9,
        "{quarter}"
    );
}

/// The rotation keeps the energy of the input and the word at each frame, whatever the coefficient
/// is at that frame, even when it jumps across the whole band between frames.
#[test]
fn a_frame_keeps_the_energy_of_the_input_and_the_word_at_any_coefficient() {
    let x = noise(20_000, 3);
    let mut state = OrthogonalAllPassState::default();
    for (n, &x) in x.iter().enumerate() {
        // A coefficient from one end of the band to the other, in no order.
        let f = [20.0, 22_000.0, 5_000.0, 90.0][n % 4] * (1.0 + (n % 7) as f64 / 100.0);
        let section = stage(f);
        let before = x * x + state.get() * state.get();
        let y = section.tick(&mut state, x);
        let after = y * y + state.get() * state.get();
        assert!(
            (after - before).abs() <= 1e-12 * before.max(1.0),
            "frame {n}"
        );
    }
}

/// The pair is on the unit circle at every design, down to the lowest frequency (where `1 - c^2`
/// cancels), and `r` is positive.
#[test]
fn a_design_is_on_the_unit_circle() {
    for f in [0.01, 1.0, 20.0, 1_000.0, 20_000.0, 23_999.0] {
        let s = stage(f);
        assert!((s.c * s.c + s.r * s.r - 1.0).abs() < 1e-14, "{f} Hz");
        assert!(s.r > 0.0);
    }
}

/// A blend of two designs is on the circle at every point and ends on them.
#[test]
fn a_blend_stays_on_the_circle_and_ends_on_its_designs() {
    let (a, b) = (stage(40.0), stage(21_000.0));
    assert_eq!(a.lerp(&b, 0, 16), a);
    assert_eq!(a.lerp(&b, 16, 16), b);
    for k in 0..=16 {
        let m = a.lerp(&b, k, 16);
        assert!((m.c * m.c + m.r * m.r - 1.0).abs() < 1e-14, "step {k}");
    }
    // Two sections a half turn apart blend through nothing, and take the target.
    let (plus, minus) = (
        OrthogonalAllPass::<f64>::IDENTITY,
        OrthogonalAllPass { c: -1.0, r: 0.0 },
    );
    assert_eq!(plus.lerp(&minus, 8, 16), minus);
}

/// The identity passes its input unchanged and has no tail.
#[test]
fn the_identity_passes_its_input() {
    let x = noise(500, 7);
    assert_eq!(run(&OrthogonalAllPass::<f64>::IDENTITY, &x), x);
    assert_eq!(
        <OrthogonalAllPass<f64> as Section>::IDENTITY.tail(Db::new(-60.0)),
        Tail::None
    );
}

/// The loop `v = x + g y`, `y = A(v)` around a chain of eight stages whose frequency is designed again
/// every frame by a sine at `lfo` Hz across 20 Hz to 23 kHz. It returns the l2 norm of the output.
fn swept_loop(direct: bool, lfo: f64, input: &[f64], g: f64) -> f64 {
    let mut orthogonal = [OrthogonalAllPassState::default(); 8];
    let mut first_order = [Default::default(); 8];
    let mut last = 0.0f64;
    let mut sum = 0.0;
    for (n, &x) in input.iter().enumerate() {
        let phase = <f64 as Real>::sin(2.0 * core::f64::consts::PI * lfo * n as f64 / RATE.get());
        let f = 20.0 + (23_000.0 - 20.0) * (phase * 0.5 + 0.5);
        let v = x + g * last;
        last = if direct {
            let s = FirstOrder::<f64>::allpass(Hz::new(f), RATE).unwrap();
            first_order.iter_mut().fold(v, |v, st| s.tick(st, v))
        } else {
            let s = stage(f);
            orthogonal.iter_mut().fold(v, |v, st| s.tick(st, v))
        };
        sum += last * last;
    }
    <f64 as Real>::sqrt(sum)
}

/// The reason the stage exists: in a loop of gain 0.99 around eight stages swept at an audio rate,
/// the output of the orthogonal form stays under the bound `|x| / (1 - g)` that its losslessness gives, and the
/// direct form, with the coefficient designed again each frame, does not: its output is not a number
/// or is a million times that bound, at every one of the rates measured.
#[test]
fn the_direct_form_leaves_the_bound_in_the_swept_loop_and_the_orthogonal_form_does_not() {
    let g = 0.99;
    let x = noise(96_000, 11);
    let bound = energy(&x).sqrt() / (1.0 - g);
    for lfo in [1_000.0, 12_000.0] {
        let kept = swept_loop(false, lfo, &x, g);
        assert!(
            kept <= bound * (1.0 + 1e-9),
            "{lfo} Hz: {kept} over {bound}"
        );
        let direct = swept_loop(true, lfo, &x, g);
        assert!(
            !direct.is_finite() || direct > 1e6 * bound,
            "{lfo} Hz: the direct form stayed at {direct} (bound {bound})"
        );
    }
}

/// The reported tail covers the impulse, a noise burst and a step to the floor, and is not absurdly
/// long: the response is still above the floor of its peak some frames before the tail ends.
#[test]
fn the_tail_covers_the_ring_out() {
    for f in [30.0, 500.0, 6_000.0] {
        let section = OrthogonalAllPass::<f32>::new(Hz::new(f), RATE).unwrap();
        let Tail::Finite(tail) = section.tail(TAIL_FLOOR) else {
            panic!("a finite tail")
        };
        for (name, input) in tail_stimuli(2_000) {
            let mut state = OrthogonalAllPassState::default();
            let mut y: Vec<f32> = input.clone();
            y.resize(input.len() + tail.get() + 4_000, 0.0);
            for v in &mut y {
                *v = section.tick(&mut state, *v);
            }
            assert_tail_covers(
                &format!("{f} Hz {name}"),
                &input,
                tail.get(),
                TAIL_FLOOR,
                &[&y],
            );
        }
        let run = |x: &[f32]| {
            let mut state = OrthogonalAllPassState::default();
            vec![
                x.iter()
                    .map(|&v| section.tick(&mut state, v))
                    .collect::<Vec<f32>>(),
            ]
        };
        let h = run(&tutti_dsp_fixtures::impulse::<f32>(2 * tail.get() + 1)).remove(0);
        tutti_dsp_fixtures::assert_tail_covers_worst_input(
            &format!("{f} Hz"),
            &[&h],
            tail.get(),
            TAIL_FLOOR,
            tail.get(),
            run,
        );
    }
}

/// A word that is not a number is not finite, and a fresh one is silent.
#[test]
fn the_state_reads_back_its_word() {
    let section = stage(1_000.0);
    let mut state = OrthogonalAllPassState::default();
    assert_eq!(state.get(), 0.0);
    let y = section.tick(&mut state, 2.0);
    assert_eq!(y, section.c * 2.0);
    assert_eq!(state.get(), section.r * 2.0);
    assert!(OrthogonalAllPass::<f64>::is_finite(&state));
    state.0 = f64::NAN;
    assert!(!<OrthogonalAllPass<f64> as Section>::is_finite(&state));
}

/// A break frequency outside `(0, Nyquist)` is refused.
#[test]
fn a_break_frequency_outside_zero_to_nyquist_is_refused() {
    for f in [0.0, -5.0, 24_000.0, 30_000.0, f64::NAN] {
        assert!(
            matches!(
                OrthogonalAllPass::<f64>::new(Hz::new(f), RATE),
                Err(DesignError::Cutoff { .. })
            ),
            "{f}"
        );
    }
}

/// `distance` is the sum of the absolute changes of `c` and `r`, and it is not finite when one is
/// not.
#[test]
fn the_distance_is_the_sum_of_the_coefficient_changes() {
    let from = OrthogonalAllPass::<f64> { c: 0.5, r: 0.25 };
    let to = OrthogonalAllPass::<f64> { c: -0.25, r: 0.5 };
    // 0.75 + 0.25.
    assert_eq!(from.distance(&to), 1.0);
    assert_eq!(to.distance(&from), 1.0);
    assert_eq!(from.distance(&from), 0.0);
    assert!(
        !from
            .distance(&OrthogonalAllPass {
                c: f64::NAN,
                r: 0.5
            })
            .is_finite()
    );
}
