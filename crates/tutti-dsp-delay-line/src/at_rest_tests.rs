//! `is_at_rest` of the runners that hold a delay line or a feedback state: it is true exactly when
//! every state the next frame reads is 0, the loops that fade land there under flush-to-zero, and a
//! runner that skipped the silence it was at rest for gives the bits of one that ran it.

use core::num::NonZeroUsize;

use tutti_dsp_fixtures::wide_signal;
use tutti_dsp_section::{OnePole, negligible};
use tutti_units::{AllPassCoefficient, Bipolar, ReadPosition, Samples};

use crate::testing::read_position;
use crate::{
    AllPassFilter, AllPassForm, CombFilter, CombForm, DelayLine, InterpolationMode, ThiranAllPass,
    ThiranOrder,
};

fn non_zero(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

/// The frames a loop of `delay` frames at `gain` takes to bring a peak of 1 under `negligible::<f32>()`
/// (the trips to it at the longest trip a modulated read takes, `reach`) and the frames a line then takes
/// to hold only zeros.
fn landing_bound(gain: f64, reach: usize, line: usize) -> usize {
    let trips = (f64::from(negligible::<f32>()).ln() / gain.ln()).ceil() as usize;
    trips * reach + line
}

/// A delay of `base` frames moved over `2.5` frames at a period of 37 frames.
fn swung(base: usize, n: usize) -> ReadPosition {
    read_position(base as f64 - 2.0 + 1.5 * (n as f64 * 0.17).sin())
}

#[test]
fn a_line_is_at_rest_until_a_nonzero_word_and_again_after_its_length_of_zeros() {
    let mut line = DelayLine::<f32>::new(Samples::new(5));
    let length = line.capacity().get() + crate::LagrangeOrder::MAX_FRAMES;
    assert!(line.is_at_rest(), "a new line");
    line.push(0.0);
    assert!(line.is_at_rest(), "a zero is no sound");
    line.push(1.0);
    assert!(!line.is_at_rest());
    for n in 1..length {
        line.push(0.0);
        assert!(!line.is_at_rest(), "{n} zeros of {length}");
    }
    line.push(0.0);
    assert!(line.is_at_rest(), "{length} zeros");
    // An add of a nonzero word to a line at rest ends it, a zero does not.
    line.add(Samples::new(2), 0.0);
    assert!(line.is_at_rest());
    line.add(Samples::new(2), 0.5);
    assert!(!line.is_at_rest());
    // The count starts again at a nonzero word in the middle of the zeros.
    for _ in 0..length - 1 {
        line.push(0.0);
    }
    line.push(2.0);
    for _ in 0..length - 1 {
        line.push(0.0);
    }
    assert!(!line.is_at_rest());
    line.push(0.0);
    assert!(line.is_at_rest());
    line.push(3.0);
    line.reset();
    assert!(line.is_at_rest(), "a reset line");
}

#[test]
fn a_word_under_negligible_is_written_as_zero_and_a_word_over_it_is_kept_to_the_bit() {
    let level = negligible::<f32>();
    let mut line = DelayLine::<f32>::new(Samples::new(3));
    for x in [level * 0.5, -level * 0.5, f32::MIN_POSITIVE, 1e-30] {
        line.push(x);
        assert_eq!(line.read_whole(Samples::new(0)).to_bits(), 0, "{x}");
    }
    assert!(line.is_at_rest(), "words under negligible are zeros");
    for x in [level, -level, level * 2.0, 1e-3, -0.75, f32::MAX] {
        line.push(x);
        assert_eq!(line.read_whole(Samples::new(0)).to_bits(), x.to_bits());
    }
    // A word that is not a number is kept, so that the line's finiteness check sees it.
    line.push(f32::NAN);
    assert!(line.read_whole(Samples::new(0)).is_nan());
    assert!(!line.is_finite());
}

/// The snap changes no bit of a signal that stays over `negligible`: a line fed one reads every delay
/// and every mode as a plain buffer of the words does.
#[test]
fn the_snap_changes_no_bit_of_a_signal_over_negligible() {
    let words: Vec<f32> = wide_signal(300)
        .iter()
        .map(|&w| {
            // Within a factor of 1e-4 of full scale, a long way over the level.
            let w = w as f32;
            if w.abs() < 1e-4 {
                1e-4_f32.copysign(w)
            } else {
                w
            }
        })
        .collect();
    for mode in [
        InterpolationMode::Nearest,
        InterpolationMode::Linear,
        InterpolationMode::CubicHermite,
    ] {
        let mut line = DelayLine::<f32>::new(Samples::new(40));
        let mut model = vec![0.0f32; 300 + 48];
        for (n, &x) in words.iter().enumerate() {
            line.push(x);
            model[n] = x;
            for d in 0..30 {
                let plain = if n >= d { model[n - d] } else { 0.0 };
                let whole = line.read(ReadPosition::from_samples(Samples::new(d)), mode);
                if d >= 3 {
                    assert_eq!(
                        whole.to_bits(),
                        plain.to_bits(),
                        "{mode:?} delay {d} at {n}"
                    );
                }
            }
        }
    }
}

/// Runs a runner on a burst of full scale noise and then silence until it `is_at_rest`, under
/// flush-to-zero, and returns the frames of silence it took.
fn frames_to_rest<R>(
    runner: &mut R,
    tick: impl Fn(&mut R, f32, usize) -> f32,
    at_rest: impl Fn(&R) -> bool,
    limit: usize,
) -> usize {
    flush_denormals::with_no_denormals(|| {
        let burst = wide_signal(400);
        let mut n = 0;
        for &x in &burst {
            tick(runner, x as f32, n);
            n += 1;
        }
        assert!(!at_rest(runner), "a runner that has just heard noise rings");
        let mut frames = 0;
        while !at_rest(runner) {
            assert!(frames < limit, "still ringing after {frames} frames");
            let y = tick(runner, 0.0, n);
            assert!(y.is_finite());
            n += 1;
            frames += 1;
        }
        // At rest, silence gives exactly 0 and the runner stays at rest.
        for _ in 0..3_000 {
            assert_eq!(tick(runner, 0.0, n).to_bits(), 0);
            n += 1;
        }
        assert!(at_rest(runner));
        frames
    })
}

#[test]
fn a_comb_at_the_highest_gain_with_its_read_moving_and_damped_reaches_rest() {
    let g = 0.99;
    for form in [CombForm::Feedback, CombForm::Feedforward] {
        for damping in [0.0, 0.5, 0.9] {
            let mut comb = CombFilter::<f32>::new(form, non_zero(40), Bipolar::new(g).unwrap());
            comb.retarget_damping(OnePole::from_coefficient(1.0 - damping));
            assert!(comb.is_at_rest());
            let bound = landing_bound(g, 40 + 8, 40 + 16);
            let frames = frames_to_rest(
                &mut comb,
                |c, x, n| c.tick_at(x, swung(40, n), InterpolationMode::CubicHermite),
                CombFilter::is_at_rest,
                bound,
            );
            assert!(
                frames <= bound,
                "{form:?} damping {damping}: {frames} against {bound}"
            );
        }
    }
}

#[test]
fn a_frozen_comb_never_comes_to_rest() {
    let mut comb =
        CombFilter::<f32>::new(CombForm::Feedback, non_zero(8), Bipolar::new(0.5).unwrap());
    comb.set_frozen(true);
    for x in [1.0f32, 0.0, 0.0] {
        comb.tick(x);
    }
    for _ in 0..100_000 {
        comb.tick(0.0);
    }
    assert!(!comb.is_at_rest());
}

#[test]
fn an_all_pass_at_the_highest_coefficient_with_its_read_moving_reaches_rest() {
    let g = 0.99;
    for form in [AllPassForm::Lattice, AllPassForm::Freeverb] {
        let mut ap =
            AllPassFilter::<f32>::new(form, non_zero(40), AllPassCoefficient::new(g).unwrap());
        assert!(ap.is_at_rest());
        let bound = landing_bound(g, 40 + 8, 40 + 16);
        let frames = frames_to_rest(
            &mut ap,
            |c, x, n| c.tick_at(x, swung(40, n), InterpolationMode::CubicHermite),
            AllPassFilter::is_at_rest,
            bound,
        );
        assert!(frames <= bound, "{form:?}: {frames} against {bound}");
    }
}

#[test]
fn a_thiran_all_pass_reaches_rest() {
    for (order, delay) in [(1u8, 1.4), (3, 3.3), (8, 9.5), (12, 13.5)] {
        let mut filter = ThiranAllPass::<f32>::new(
            ThiranOrder::new(order).unwrap(),
            tutti_units::SampleSpan::new(delay).unwrap(),
        )
        .unwrap();
        assert!(filter.is_at_rest());
        let frames = frames_to_rest(
            &mut filter,
            |f, x, _| f.tick(x),
            ThiranAllPass::is_at_rest,
            50_000,
        );
        assert!(frames < 50_000, "order {order} delay {delay}");
    }
}

/// A runner that skipped silence it was at rest for gives the bits of one that ran the silence, once sound
/// returns: at rest the silence leaves every state as it is.
#[test]
fn a_comb_that_skipped_its_silence_gives_the_bits_of_one_that_ran_it() {
    flush_denormals::with_no_denormals(|| {
        let mut ran = CombFilter::<f32>::new(
            CombForm::Feedback,
            non_zero(40),
            Bipolar::new(0.95).unwrap(),
        );
        ran.retarget_damping(OnePole::from_coefficient(0.5));
        for (n, &x) in wide_signal(300).iter().enumerate() {
            ran.tick_at(x as f32, swung(40, n), InterpolationMode::CubicHermite);
        }
        let mut n = 300;
        while !ran.is_at_rest() {
            ran.tick_at(0.0, swung(40, n), InterpolationMode::CubicHermite);
            n += 1;
        }
        let mut skipped = ran.clone();
        for k in 0..5_000 {
            ran.tick_at(0.0, swung(40, n + k), InterpolationMode::CubicHermite);
        }
        n += 5_000;
        let back = wide_signal(600);
        for (k, &x) in back.iter().enumerate() {
            let a = ran.tick_at(x as f32, swung(40, n + k), InterpolationMode::CubicHermite);
            let b = skipped.tick_at(x as f32, swung(40, n + k), InterpolationMode::CubicHermite);
            assert_eq!(a.to_bits(), b.to_bits(), "frame {k}");
        }
    });
}
