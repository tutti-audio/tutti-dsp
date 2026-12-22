use num_complex::Complex64;
use tutti_buffers::ChannelCount;
use tutti_dsp_fixtures::{
    assert_tail_covers, channel, dtft, impulse, noise, render, sine, tail_stimuli,
};
use tutti_dsp_section::DesignError;
use tutti_units::{Hz, Real, SampleRate, Samples, Tail};

use super::*;
use crate::testing::{RATE, analog, controls, lock_in, magnitude};
use crate::{LadderCoefficients, LadderSaturation, LadderState, LadderType};

const TYPES: [LadderType; 4] = [
    LadderType::LP12,
    LadderType::LP24,
    LadderType::HP12,
    LadderType::HP24,
];

fn ladder<F: Float>(width: ChannelCount, c: &LadderControls) -> Ladder<F> {
    Ladder::new(width, RATE, c, Samples::new(32)).unwrap()
}

/// The render's response is the analog ladder `1 / ((1 + s)^4 + k)` through the bilinear
/// transform prewarped at the cutoff, to 1e-9: the DTFT of the impulse response of the linear
/// model, for every tap, drive 1.7, resonances to 0.9 (where the impulse response has decayed
/// to rounding in 60000 frames at the lowest cutoff).
#[test]
fn the_linear_render_is_the_bilinear_image_of_the_analog_ladder_to_1e_9() {
    for ladder_type in TYPES {
        for cutoff in [500.0, 3_000.0, 12_000.0] {
            for resonance in [0.0, 0.5, 0.9] {
                let mut c = controls(ladder_type, cutoff, resonance, LadderSaturation::Linear);
                c.drive = tutti_units::Drive::new(1.7);
                let mut ladder = ladder::<f64>(ChannelCount::MONO, &c);
                ladder.jump_to_target();
                let h = render(
                    ChannelCount::MONO,
                    ChannelCount::MONO,
                    &impulse::<f64>(60_000),
                    4_096,
                    |_, b| ladder.process(b).unwrap(),
                );
                for f in [37.0, 400.0, 1_800.0, 6_000.0, 15_000.0, 23_000.0] {
                    let w = core::f64::consts::TAU * f / RATE.get();
                    let (re, im) = dtft(&h, w);
                    let want = analog(ladder_type, cutoff, resonance, 1.7, f, RATE);
                    let err = magnitude(Complex64::new(re, im) - want);
                    assert!(
                        err <= 1e-9 * magnitude(want).max(1.0),
                        "{ladder_type:?} fc {cutoff} res {resonance} at {f}: {err:e} off {want}"
                    );
                }
            }
        }
    }
}

/// The saturated models reduce to the linear one for a small signal: a sine of amplitude `1e-4`
/// through each tap is the analog response to a relative `1e-6`. The `tanh` takes `A^2 / 3` of
/// a signal of size `A` (`tanh x = x - x^3 / 3`), and the loop and the taps of a resonance of
/// 0.5 at most double the signal in the loop, so the error is under `1e-7` of it.
#[test]
fn the_saturated_models_reduce_to_the_linear_ladder_for_a_small_signal() {
    let amplitude = 1e-4;
    let (cutoff, resonance) = (1_000.0, 0.5);
    for saturation in [LadderSaturation::Input, LadderSaturation::PerStage] {
        for ladder_type in TYPES {
            for f in [250.0, 1_000.0, 4_000.0] {
                let mut ladder = ladder::<f64>(
                    ChannelCount::MONO,
                    &controls(ladder_type, cutoff, resonance, saturation),
                );
                ladder.jump_to_target();
                let input: Vec<f64> = sine(48_000, Hz::new(f), RATE)
                    .iter()
                    .map(|v| v * amplitude)
                    .collect();
                let y = render(
                    ChannelCount::MONO,
                    ChannelCount::MONO,
                    &input,
                    512,
                    |_, b| ladder.process(b).unwrap(),
                );
                // Whole periods of `f` from 4 000 frames on, past the ring-out of the stages.
                let got = lock_in(&y[24_000..], f, RATE);
                // A sine at phase 0 reads `(0, -A)` and so the response is the reading over `-j A`.
                let h = got / Complex64::new(0.0, -amplitude);
                let want = analog(ladder_type, cutoff, resonance, 1.0, f, RATE);
                let err = magnitude(h - want);
                assert!(
                    err <= 1e-6 * magnitude(want).max(1.0),
                    "{saturation:?} {ladder_type:?} at {f}: {err:e} off {want}"
                );
            }
        }
    }
}

/// At a resonance of 1 the linear ladder is marginal: the poles `1 + k L^4 = 0` are on the unit
/// circle at the cutoff, so the output after the other poles' ring-out is a sinusoid at the
/// cutoff that neither decays nor grows. It satisfies `y[n + 1] + y[n - 1] = 2 cos(w) y[n]`,
/// `w = 2 pi fc / fs`, to 1e-9 of its peak at 5 000, 50 000 and 500 000 frames, and its peak
/// over 960 frames is the same at all three to 1e-6.
#[test]
fn the_linear_ladder_oscillates_at_the_cutoff_at_a_resonance_of_one() {
    let cutoff = 1_000.0;
    let mut ladder = ladder::<f64>(
        ChannelCount::MONO,
        &controls(LadderType::LP24, cutoff, 1.0, LadderSaturation::Linear),
    );
    ladder.jump_to_target();
    let y = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &impulse::<f64>(500_960),
        4_096,
        |_, b| ladder.process(b).unwrap(),
    );
    let two_cos = 2.0 * <f64 as Real>::cos(core::f64::consts::TAU * cutoff / RATE.get());
    let peak = |from: usize| {
        y[from..from + 960]
            .iter()
            .fold(0.0f64, |p, v| p.max(v.abs()))
    };
    let reference = peak(5_000);
    assert!(reference > 1e-3, "it rings: {reference}");
    for from in [5_000, 50_000, 500_000] {
        let worst = (from + 1..from + 959)
            .map(|n| (y[n + 1] + y[n - 1] - two_cos * y[n]).abs())
            .fold(0.0f64, f64::max);
        assert!(worst <= 1e-9 * reference, "frame {from}: {worst:e}");
        assert!((peak(from) / reference - 1.0).abs() < 1e-6, "frame {from}");
    }
}

/// The saturated ladder at a resonance of 1 (`k = 4`, where the linear loop is marginal) rings at
/// the cutoff and does not grow: the saturator only lowers the loop gain, so the oscillation is
/// sustained for a small kick (peak over the last 960 frames of two seconds within `1e-6` above and
/// not below half of the peak at 5 000 frames) and falls for a large one, and the zero
/// crossings of the last second are 2000 within 1% (a memoryless saturator in the loop leaves
/// the phase condition, and so the frequency, where the linear loop has it).
#[test]
fn a_saturated_ladder_rings_at_the_cutoff_and_does_not_grow() {
    let cutoff = 1_000.0;
    let peak = |y: &[f64], from: usize| {
        y[from..from + 960]
            .iter()
            .fold(0.0f64, |p, v| p.max(v.abs()))
    };
    for saturation in [LadderSaturation::Input, LadderSaturation::PerStage] {
        let run = |amplitude: f64| {
            let mut ladder = ladder::<f64>(
                ChannelCount::MONO,
                &controls(LadderType::LP24, cutoff, 1.0, saturation),
            );
            ladder.jump_to_target();
            let mut kick = impulse::<f64>(96_000);
            kick[0] = amplitude;
            render(
                ChannelCount::MONO,
                ChannelCount::MONO,
                &kick,
                1_000,
                |_, b| ladder.process(b).unwrap(),
            )
        };
        let small = run(1e-3);
        let (first, last) = (peak(&small, 5_000), peak(&small, 95_040));
        assert!(
            last <= first * (1.0 + 1e-6) && last >= 0.5 * first,
            "{saturation:?}: {first} then {last}"
        );
        let crossings = small[48_000..]
            .windows(2)
            .filter(|w| (w[0] < 0.0) != (w[1] < 0.0))
            .count();
        assert!(
            (crossings as f64 / 2_000.0 - 1.0).abs() < 0.01,
            "{saturation:?}: {crossings} crossings"
        );
        let large = run(1.0);
        let (first, last) = (peak(&large, 5_000), peak(&large, 95_040));
        assert!(last < first, "{saturation:?}: {first} then {last}");
    }
}

/// The slope is 24 dB per octave for the 24 dB taps and 12 for the 12 dB taps: a rate of 192 kHz
/// puts the pair of tones far from the corner (and from Nyquist, where the bilinear transform
/// bends the response): the tones at 16 and 32 times a 100 Hz cutoff for the low-passes, at 1/32
/// and 1/16 of a 3 200 Hz cutoff for the high-passes. The ratio of the analog response there is
/// `((1 + 4 x^2) / (1 + x^2))^2` (`x = 32`, 24.07 dB) for the 24 dB low-pass, so the render's slope
/// is within 0.1 dB of its figure, and the figure within 0.1 dB of 24.
#[test]
fn the_slope_is_twenty_four_decibels_per_octave() {
    let rate = SampleRate::HZ_192000;
    for (ladder_type, cutoff, db, tones) in [
        (LadderType::LP24, 100.0, 24.0, [1_600.0, 3_200.0]),
        (LadderType::LP12, 100.0, 12.0, [1_600.0, 3_200.0]),
        (LadderType::HP24, 3_200.0, -24.0, [100.0, 200.0]),
        (LadderType::HP12, 3_200.0, -12.0, [100.0, 200.0]),
    ] {
        let gain = |f: f64| {
            let mut ladder = Ladder::<f64>::new(
                ChannelCount::MONO,
                rate,
                &controls(ladder_type, cutoff, 0.0, LadderSaturation::Linear),
                Samples::new(1),
            )
            .unwrap();
            let frames = 192_000;
            let x = sine(frames, Hz::new(f), rate);
            let y = render(ChannelCount::MONO, ChannelCount::MONO, &x, 4_096, |_, b| {
                ladder.process(b).unwrap()
            });
            // Whole periods of the tone from frame 96 000 on (the ring-out of a 100 Hz ladder is
            // 30 000 frames at 60 dB).
            magnitude(lock_in(&y[96_000..], f, rate))
        };
        let slope = 20.0 * <f64 as Real>::log10(gain(tones[0]) / gain(tones[1]));
        let figure = 20.0
            * <f64 as Real>::log10(
                magnitude(analog(ladder_type, cutoff, 0.0, 1.0, tones[0], rate))
                    / magnitude(analog(ladder_type, cutoff, 0.0, 1.0, tones[1], rate)),
            );
        assert!(
            (slope - figure).abs() < 0.1,
            "{ladder_type:?}: {slope} against {figure}"
        );
        assert!(
            (slope - db).abs() < 0.1,
            "{ladder_type:?}: {slope} against {db}"
        );
    }
}

/// A cutoff that moves at audio rate leaves every model bounded. The cutoff sweeps 30 Hz to 12 kHz
/// geometrically as a sine of 2 kHz or of 7.3 kHz in its logarithm, redesigned every frame (the
/// per-voice use, `LadderCoefficients::new` and `tick`) and also every 4 frames with the ramp of a
/// `Ladder` between, over noise in `-1..1` at the highest resonance (0.9 for the linear model,
/// whose frozen peak gain is 10, and 1 for the saturated ones). The saturators hold each stage
/// input under 1 and a trapezoidal stage of gain at most 1 holds its output there, so a low-pass
/// tap is under 1 and the binomial mixes under their weights' sum, 4 and 16; the measured peaks
/// are 0.76 for the low-passes, 2.2 for the high-passes and 4 for the linear model, so the
/// bounds below are under their l1 figures and over the measured by a factor of 2 or more. A
/// bound that a time-varying stage gain is not proved to keep is a test and not a proof.
#[test]
fn the_ladder_is_bounded_under_audio_rate_cutoff_modulation() {
    let frames = 48_000;
    let x = noise(frames, 31);
    for (saturation, resonance) in [
        (LadderSaturation::Linear, 0.9),
        (LadderSaturation::Input, 1.0),
        (LadderSaturation::PerStage, 1.0),
    ] {
        for ladder_type in TYPES {
            let bound = match (saturation, ladder_type) {
                (LadderSaturation::Linear, _) => 10.0,
                (_, LadderType::LP12 | LadderType::LP24) => 1.0,
                (_, LadderType::HP12) => 4.0,
                (_, _) => 16.0,
            };
            for lfo in [2_000.0, 7_300.0] {
                let cutoff_at = |n: usize| {
                    let phase = core::f64::consts::TAU * lfo * n as f64 / RATE.get();
                    30.0 * <f64 as Real>::exp(
                        <f64 as Real>::ln(400.0) * 0.5 * (1.0 + <f64 as Real>::sin(phase)),
                    )
                };
                // One design a frame, ticked.
                let mut state = LadderState::default();
                let mut worst = 0.0f64;
                for (n, &v) in x.iter().enumerate() {
                    let set = LadderCoefficients::<f64>::new(
                        &controls(ladder_type, cutoff_at(n), resonance, saturation),
                        RATE,
                    )
                    .unwrap();
                    let y = set.tick(&mut state, v);
                    assert!(
                        y.is_finite(),
                        "{saturation:?} {ladder_type:?} {lfo}: frame {n}"
                    );
                    worst = worst.max(y.abs());
                }
                assert!(
                    worst <= bound,
                    "{saturation:?} {ladder_type:?} {lfo}: {worst} over {bound}"
                );
                // One design every 4 frames, the ramp between.
                let mut ladder = Ladder::<f64>::new(
                    ChannelCount::MONO,
                    RATE,
                    &controls(ladder_type, cutoff_at(0), resonance, saturation),
                    Samples::new(4),
                )
                .unwrap();
                ladder.jump_to_target();
                let mut y = Vec::new();
                for start in (0..frames).step_by(4) {
                    ladder
                        .retarget(&controls(
                            ladder_type,
                            cutoff_at(start + 4),
                            resonance,
                            saturation,
                        ))
                        .unwrap();
                    y.extend(render(
                        ChannelCount::MONO,
                        ChannelCount::MONO,
                        &x[start..start + 4],
                        4,
                        |_, b| ladder.process(b).unwrap(),
                    ));
                }
                let worst = y.iter().fold(0.0f64, |p, v| p.max(v.abs()));
                assert!(
                    y.iter().all(|v| v.is_finite()) && worst <= bound,
                    "{saturation:?} {ladder_type:?} {lfo} ramped: {worst}"
                );
            }
        }
    }
}

/// A NaN or an infinity in the input does not latch: the block that carried it is passed on and
/// the next block is finite and renders as a ladder built after it (the state was reset).
#[test]
fn a_nan_does_not_latch() {
    for saturation in [
        LadderSaturation::Linear,
        LadderSaturation::Input,
        LadderSaturation::PerStage,
    ] {
        for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let c = controls(LadderType::LP24, 1_000.0, 0.7, saturation);
            let mut ladder = ladder::<f64>(ChannelCount::STEREO, &c);
            ladder.jump_to_target();
            let mut fresh = ladder.clone();
            fresh.reset();
            let mut bad = noise(2 * 64, 5);
            bad[10] = poison;
            let _ = render(
                ChannelCount::STEREO,
                ChannelCount::STEREO,
                &bad,
                64,
                |_, b| ladder.process(b).unwrap(),
            );
            let clean = noise(2 * 64, 6);
            let after = render(
                ChannelCount::STEREO,
                ChannelCount::STEREO,
                &clean,
                64,
                |_, b| ladder.process(b).unwrap(),
            );
            let want = render(
                ChannelCount::STEREO,
                ChannelCount::STEREO,
                &clean,
                64,
                |_, b| fresh.process(b).unwrap(),
            );
            assert!(
                after.iter().all(|v| v.is_finite()),
                "{saturation:?} {poison}"
            );
            // `tanh` takes an infinity to 1, so the input-saturated loop's state stays finite and
            // has nothing to reset: the filter answers the step it saw. Everywhere else the state
            // is not finite, the poisoned channel is reset and so renders as a fresh one; the other
            // channel keeps its state, so only the first compares.
            if !(saturation == LadderSaturation::Input && poison.is_infinite()) {
                assert_eq!(after[..64], want[..64], "{saturation:?} {poison}");
            }
        }
    }
}

/// A NaN in one channel resets that channel and leaves the other as it was.
#[test]
fn a_nan_resets_only_its_channel() {
    let c = controls(LadderType::LP24, 1_000.0, 0.7, LadderSaturation::PerStage);
    let mut both_channels = ladder::<f64>(ChannelCount::STEREO, &c);
    both_channels.jump_to_target();
    let mut alone = ladder::<f64>(ChannelCount::MONO, &c);
    alone.jump_to_target();
    let right = noise(64, 9);
    let mut input = noise(64, 8);
    input[3] = f64::NAN;
    input.extend(&right);
    let both = render(
        ChannelCount::STEREO,
        ChannelCount::STEREO,
        &input,
        64,
        |_, b| both_channels.process(b).unwrap(),
    );
    let want = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &right,
        64,
        |_, b| alone.process(b).unwrap(),
    );
    assert_eq!(channel(&both, ChannelCount::STEREO, 1), &want[..]);
}

/// The output is the same bits however the stream is cut into blocks, with a design in flight:
/// cuts of 1, 7, 64 and 513 frames of two channels while the ramp moves.
#[test]
fn any_cut_into_blocks_renders_the_same_bits() {
    for saturation in [
        LadderSaturation::Linear,
        LadderSaturation::Input,
        LadderSaturation::PerStage,
    ] {
        let render_cut = |cut: usize| {
            let mut ladder = ladder::<f64>(
                ChannelCount::STEREO,
                &controls(LadderType::HP24, 300.0, 0.3, saturation),
            );
            ladder.jump_to_target();
            ladder
                .retarget(&controls(LadderType::LP24, 6_000.0, 0.95, saturation))
                .unwrap();
            render(
                ChannelCount::STEREO,
                ChannelCount::STEREO,
                &tutti_dsp_fixtures::planar(2, 2_000),
                cut,
                |_, b| ladder.process(b).unwrap(),
            )
        };
        let whole = render_cut(2_000);
        for cut in [1, 7, 64, 513] {
            assert_eq!(render_cut(cut), whole, "{saturation:?} cut {cut}");
        }
    }
}

/// A cutoff outside `(0, Nyquist)` is refused, by the build and by a retarget, and a refused
/// retarget leaves the ladder aimed where it was.
#[test]
fn a_cutoff_outside_zero_and_nyquist_is_refused() {
    let controls_at = |hz: f64| controls(LadderType::LP24, hz, 0.5, LadderSaturation::Input);
    for hz in [0.0, -10.0, 24_000.0, 30_000.0, f64::NAN, f64::INFINITY] {
        assert!(
            matches!(
                Ladder::<f32>::new(ChannelCount::MONO, RATE, &controls_at(hz), Samples::new(8)),
                Err(DesignError::Cutoff { .. })
            ),
            "{hz}"
        );
    }
    let mut ladder = ladder::<f32>(ChannelCount::MONO, &controls_at(1_000.0));
    let target = ladder.filter.target();
    assert!(ladder.retarget(&controls_at(0.0)).is_err());
    assert_eq!(ladder.filter.target(), target);
}

/// The declared tail covers the ring-out: after an impulse, a noise burst and a step, at
/// resonances 0 to 0.95, drives 1 and 8, every model and tap, the render is under `TAIL_FLOOR`
/// of its peak by the tail's end; and `tail_at` of the controls the ladder is aimed at is its
/// `tail`. At a resonance of 1 the tail is unbounded.
#[test]
fn the_tail_covers_the_ring_out() {
    let burst = 4_800;
    for saturation in [
        LadderSaturation::Linear,
        LadderSaturation::Input,
        LadderSaturation::PerStage,
    ] {
        for ladder_type in TYPES {
            for (cutoff, resonance, drive) in [
                (1_000.0, 0.0, 1.0),
                (300.0, 0.5, 8.0),
                (4_000.0, 0.95, 1.0),
                (60.0, 0.8, 1.0),
            ] {
                let mut c = controls(ladder_type, cutoff, resonance, saturation);
                c.drive = tutti_units::Drive::new(drive);
                let mut ladder = ladder::<f32>(ChannelCount::MONO, &c);
                ladder.jump_to_target();
                let floor = tutti_dsp_lti::TAIL_FLOOR;
                let Tail::Finite(tail) = ladder.tail(floor) else {
                    panic!(
                        "{saturation:?} {ladder_type:?} {cutoff} {resonance}: {:?}",
                        ladder.tail(floor)
                    );
                };
                assert_eq!(ladder.tail_at(&c, floor).unwrap(), ladder.tail(floor));
                for (what, stimulus) in tail_stimuli(burst) {
                    let mut x = stimulus.clone();
                    let input_frames = x.len();
                    x.resize(input_frames + tail.get() + 2_000, 0.0);
                    ladder.reset();
                    let y = render(ChannelCount::MONO, ChannelCount::MONO, &x, 1_024, |_, b| {
                        ladder.process(b).unwrap()
                    });
                    assert_tail_covers(
                        &format!(
                            "{saturation:?} {ladder_type:?} fc {cutoff} res {resonance} drive {drive} {what}"
                        ),
                        &stimulus,
                        tail.get(),
                        floor,
                        &[&y],
                    );
                }
            }
        }
    }
    let mut ladder = ladder::<f32>(
        ChannelCount::MONO,
        &controls(LadderType::LP24, 1_000.0, 1.0, LadderSaturation::Linear),
    );
    assert_eq!(ladder.tail(tutti_dsp_lti::TAIL_FLOOR), Tail::Unbounded);
    ladder.reset();
}
