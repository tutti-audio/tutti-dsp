use super::*;
use crate::testing::{cents, frames_to_rest, peak_near};
use assert_no_alloc::assert_no_alloc;
use tutti_dsp_fir::OversamplingFactor;
use tutti_dsp_fixtures::{assert_tail_covers, dtft_magnitude, noise};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

fn highest(hz: f64) -> HighestPitch {
    HighestPitch::new(Hz::new(hz)).unwrap()
}

/// The controls of a bore at `bore` Hz with the lips set for its harmonic `n`.
fn controls(bore: f64, n: u32) -> BrassControls {
    BrassControls {
        frequency: Hz::new(bore),
        lip: BrassControls::lip_for(Hz::new(bore * f64::from(n))),
        ..BrassControls::DEFAULT
    }
}

/// A brass at 48 kHz with its loop at the sample rate, over the whole range.
fn brass(c: &BrassControls) -> Brass<f64> {
    at_factor(None, c)
}

/// A steady blow of `frames` frames; the last 8192.
fn steady(c: &BrassControls, pressure: f64, frames: usize) -> Vec<f64> {
    let mut x = vec![pressure; frames];
    brass(c).process(&mut x);
    x.split_off(frames - 8_192)
}

/// The Hann-windowed level of `x` at `frequency` Hz at 48 kHz.
fn level(x: &[f64], frequency: f64) -> f64 {
    let len = x.len() as f64;
    let windowed: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(n, &v)| v * (0.5 - 0.5 * (TAU * n as f64 / len).cos()))
        .collect();
    dtft_magnitude(&windowed, TAU * frequency / 48_000.0) * 4.0 / len
}

#[test]
fn the_lip_damping_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: LipDamping::new,
        get: LipDamping::get,
        valid: &[0.02, 0.05, 0.1, 0.2],
        invalid: &[0.019, 0.0, -0.05, 0.201, f64::NAN, f64::INFINITY],
    });
}

/// Above the threshold the note is steady: its level late in a two-second blow is its level a third
/// of a second before. Below it the instrument is silent. A loose lip needs more pressure.
#[test]
fn a_note_speaks_above_the_threshold_and_dies_below_it() {
    for (damping, silent, speaking) in [(0.05, 0.04, 0.12), (0.2, 0.08, 0.2)] {
        for (bore, n) in [(55.0, 1), (116.5, 4), (233.0, 2), (466.0, 1)] {
            let c = BrassControls {
                damping: LipDamping::new(damping).unwrap(),
                ..controls(bore, n)
            };
            for pressure in [speaking, 0.5] {
                let mut x = vec![pressure; 96_000];
                brass(&c).process(&mut x);
                let early = level(&x[72_000..80_192], bore * f64::from(n));
                let late = level(&x[87_808..], bore * f64::from(n));
                assert!(late > 1e-4, "{bore} Hz, {n}, {damping}, {pressure}: {late}");
                assert!(
                    (late / early - 1.0).abs() < 0.02,
                    "{bore} Hz, {n}, {damping}, {pressure}: {early} then {late}"
                );
            }
            let quiet = steady(&c, silent, 96_000);
            let top = quiet.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            assert!(top < 1e-5, "{bore} Hz, {n}, {damping}: {top}");
        }
    }
}

/// The cents from harmonic `n` of `bore` to the strongest partial near it, `seconds` into a blow at
/// `pressure` at `rate`, and that partial's frequency.
fn pitch(
    c: &BrassControls,
    top: f64,
    rate: f64,
    note: f64,
    pressure: f64,
    seconds: f64,
) -> (f64, f64, Vec<f64>) {
    let mut b = Brass::<f64>::new(
        LowestPitch::DEFAULT,
        highest(top),
        SampleRate::new(rate).unwrap(),
    );
    b.retarget(c);
    let frames = (rate * seconds) as usize;
    let mut x = vec![pressure; frames];
    b.process(&mut x);
    let y = x.split_off(frames - 8_192);
    let w = TAU * note / rate;
    let got = peak_near(&y, w);
    (cents(got, w), got / TAU * rate, y)
}

/// Lips set for a harmonic sound it within 3.5 cents at soft and loud pressures, and its neighbours
/// in the series are not what sounds: partials 1 to 8 of `bores`, with a bell pole of `pole`, in a
/// horn built for `top` or, with no `top`, for the note itself. The pressure moves the pitch under
/// 3.5 cents, and under 6 in an oversampled loop with a bell darker than -0.5. The note is read two
/// seconds in for a bore under 116.5 Hz; from there up half a second in, or 0.6 in an oversampled
/// loop.
fn sounds_its_harmonics(rate: f64, pole: f64, bores: &[f64], top: Option<f64>) {
    for &bore in bores {
        for n in 1..=8 {
            let note = bore * f64::from(n);
            let top = top.unwrap_or(note);
            let factor = factor_for(
                playable(highest(top), SampleRate::new(rate).unwrap()),
                SampleRate::new(rate).unwrap(),
            );
            let seconds = match factor {
                _ if bore < 116.5 => 2.0,
                None => 0.5,
                Some(_) => 0.6,
            };
            let c = BrassControls {
                reflection: ReflectionPole::new(pole).unwrap(),
                ..controls(bore, n)
            };
            // The highest notes under a dark bell need more breath in a loop at 4 times the rate.
            let dark_top = factor == Some(OversamplingFactor::X4) && pole < -0.5 && note > 3_300.0;
            let [soft, loud] = [if dark_top { 0.5 } else { 0.2 }, 4.0].map(|pressure| {
                let (off, at, y) = pitch(&c, top, rate, note, pressure, seconds);
                let what = format!("{bore} Hz, {n}, {pressure} at {rate}, {pole}, {factor:?}");
                assert!(off.abs() < 3.5, "{what}: {off} cents");
                // The level is read at the frequency a 48 kHz render would give it.
                let own = level(&y, at * 48_000.0 / rate);
                // The bell radiates in proportion to its pole.
                assert!(own > 2e-4 * pole.abs(), "{what}: {own}");
                // Those of the first harmonic are its own partials.
                if n > 1 {
                    for other in [at - bore, at + bore] {
                        let beside = level(&y, other * 48_000.0 / rate);
                        assert!(beside < 0.05 * own, "{what}: {beside} by {own}");
                    }
                }
                off
            });
            let drift = if factor.is_some() && pole < -0.5 {
                6.0
            } else {
                3.5
            };
            assert!((soft - loud).abs() < drift, "{bore} Hz, {n}: {soft} {loud}");
        }
    }
}

#[test]
fn the_lips_sound_the_harmonic_of_a_low_bore() {
    sounds_its_harmonics(48_000.0, -0.5, &[55.0, 58.1, 87.0], None);
}

#[test]
fn the_lips_sound_the_harmonic_of_a_middle_bore() {
    sounds_its_harmonics(48_000.0, -0.5, &[116.5, 174.0, 241.46], None);
}

#[test]
fn the_lips_sound_the_harmonic_of_a_high_bore() {
    sounds_its_harmonics(48_000.0, -0.5, &[282.61, 395.37, 441.15, 466.0], None);
}

/// The bell's dispersion is made up too, from no filtering at all to a dark bell.
#[test]
fn the_pitch_holds_with_a_dark_and_a_bright_bell() {
    for pole in [-0.8, -0.0001] {
        sounds_its_harmonics(
            48_000.0,
            pole,
            &[55.0, 116.5, 282.61, 395.37, 441.15, 466.0],
            None,
        );
    }
}

#[test]
fn the_pitch_holds_at_44_1_khz() {
    for pole in [-0.5, -0.8] {
        sounds_its_harmonics(44_100.0, pole, &[58.1, 116.5, 395.37, 466.0], None);
    }
}

#[test]
fn the_pitch_holds_at_96_khz() {
    for pole in [-0.5, -0.8] {
        sounds_its_harmonics(96_000.0, pole, &[58.1, 116.5, 395.37, 466.0], None);
    }
}

/// A horn built for an eighth of the sample rate runs every note at 4 times it, and keeps the bound.
#[test]
fn the_pitch_holds_in_a_horn_built_to_the_highest_pitch() {
    for (rate, pole) in [(48_000.0, -0.8), (44_100.0, -0.5), (48_000.0, -0.0001)] {
        sounds_its_harmonics(rate, pole, &[117.7, 452.4, 465.8], Some(rate / 8.0));
    }
}

/// A loop at 8 times the rate, which no range asks for, keeps the bound too.
#[test]
fn eight_times_oversampled_a_brass_keeps_its_pitch() {
    for (bore, n, pole) in [
        (117.7, 2, -0.8),
        (466.0, 3, -0.8),
        (465.8, 4, -0.8),
        (233.0, 4, -0.5),
    ] {
        let c = BrassControls {
            reflection: ReflectionPole::new(pole).unwrap(),
            ..controls(bore, n)
        };
        for pressure in [1.0, 4.0] {
            let mut b = Brass::<f64>::with_oversampling(
                LowestPitch::DEFAULT,
                highest(6_000.0),
                SampleRate::HZ_48000,
                Some(OversamplingFactor::X8),
            );
            b.retarget(&c);
            let mut x = vec![pressure; 28_800];
            b.process(&mut x);
            let w = TAU * bore * f64::from(n) / 48_000.0;
            let off = cents(peak_near(&x[x.len() - 8_192..], w), w);
            assert!(off.abs() < 3.5, "{bore} Hz, {n}, {pressure}: {off}");
        }
    }
}

/// Past 0.2 of pressure the highest notes under a dark bell speak in a loop at 4 times the rate.
#[test]
fn the_top_note_under_a_dark_bell_needs_more_breath() {
    let c = BrassControls {
        reflection: ReflectionPole::new(-0.8).unwrap(),
        ..controls(465.8, 8)
    };
    let note = 465.8 * 8.0;
    let level_at = |pressure| {
        let (_, at, y) = pitch(&c, note, 48_000.0, note, pressure, 0.6);
        level(&y, at)
    };
    assert!(level_at(0.2) < 2e-5);
    assert!(level_at(0.5) > 2e-4);
}

/// A loose lip pulls further than the bore makes up: within 9 cents at a damping of 0.1 and 45 at
/// 0.2, where the low bore's fundamental under a loud blow is over 30 sharp.
#[test]
fn a_loose_lip_widens_the_pitch_bound() {
    for (damping, bound) in [(0.1, 9.0), (0.2, 45.0)] {
        for bore in [55.0, 58.1, 116.5, 441.15, 466.0] {
            for n in [1, 2, 4] {
                let c = BrassControls {
                    damping: LipDamping::new(damping).unwrap(),
                    ..controls(bore, n)
                };
                for pressure in [0.5, 4.0] {
                    let (off, ..) =
                        pitch(&c, 1_800.0, 48_000.0, bore * f64::from(n), pressure, 2.0);
                    assert!(off.abs() < bound, "{bore} Hz, {n}, {damping}: {off}");
                    if damping == 0.2 && bore == 55.0 && n == 1 && pressure == 4.0 {
                        assert!(off > 30.0, "{off}");
                    }
                }
            }
        }
    }
}

/// Lips moved 150 cents above those of `lip_for` take the fourth harmonic over 30 cents sharp;
/// moved 150 cents below they flatten it by under 5, the outward-striking valve staying above the
/// bore's resonance.
#[test]
fn lips_below_the_note_barely_flatten_it() {
    let note = 466.0;
    let off_at = |moved: f64| {
        let c = controls(116.5, 4);
        let c = BrassControls {
            lip: Hz::new(c.lip.get() * (moved / 1_200.0).exp2()),
            ..c
        };
        pitch(&c, 1_200.0, 48_000.0, note, 0.8, 1.0).0
    };
    let [below, at, above] = [-150.0, 0.0, 150.0].map(off_at);
    assert!(below - at < 0.0 && below - at > -5.0, "{at} then {below}");
    assert!(above - at > 30.0, "{at} then {above}");
}

/// Up to the twelfth harmonic the lips of `lip_for` sound the one they are set for; the fourteenth
/// of a 116.5 Hz bore sounds its thirteenth.
#[test]
fn the_highest_harmonics_crowd_together() {
    let strongest = |bore: f64, n: u32| {
        let y = steady(&controls(bore, n), 1.0, 96_000);
        (1..=20u32)
            .max_by(|&a, &b| {
                level(&y, bore * f64::from(a)).total_cmp(&level(&y, bore * f64::from(b)))
            })
            .unwrap()
    };
    for bore in [55.0, 116.5, 233.0] {
        for n in 9..=12 {
            assert_eq!(strongest(bore, n), n, "{bore} Hz");
        }
    }
    assert_eq!(strongest(116.5, 14), 13);
}

/// The level of the `n`th harmonic over the pressure, two seconds into a blow of lips with a
/// damping of 0.02, and its cents off, in `b`.
fn sharp_blow(mut b: Brass<f64>, rate: f64, n: u32, note: f64, pressure: f64) -> (f64, f64) {
    b.retarget(&BrassControls {
        damping: LipDamping::new(0.02).unwrap(),
        ..controls(note / f64::from(n), n)
    });
    let mut x = vec![pressure; (2.0 * rate) as usize];
    b.process(&mut x);
    let y = x.split_off(x.len() - 8_192);
    let w = TAU * note / rate;
    let got = peak_near(&y, w);
    (level(&y, got / TAU * 48_000.0) / pressure, cents(got, w))
}

/// At a damping of 0.02 and a pressure of 0.2 the eighth harmonic speaks, in tune, all the way up
/// at 44.1 and 48 kHz, in a horn built for any top: `new` takes the factor that leaves no period
/// short enough for the gap. A bore over 466 Hz speaks too, outside the pitch bound.
#[test]
fn a_sharp_lip_speaks_high_on_the_eighth_harmonic() {
    for rate in [44_100.0, 48_000.0] {
        let sample_rate = SampleRate::new(rate).unwrap();
        for top in [1_850.0, 2_000.0, 4_000.0, rate / 8.0] {
            for note in [1_700.0, 1_860.0, 2_000.0, 3_700.0, top] {
                if note > top {
                    continue;
                }
                let b = Brass::new(LowestPitch::DEFAULT, highest(top), sample_rate);
                let (level, off) = sharp_blow(b, rate, 8, note, 0.2);
                assert!(level > 0.05, "{note} of {top} Hz at {rate}: {level}");
                let bound = if note <= 8.0 * 466.0 { 4.0 } else { 6.0 };
                assert!(off.abs() < bound, "{note} of {top} Hz at {rate}: {off}");
            }
        }
    }
}

/// Why the factor exists: in a loop at the sample rate the eighth harmonic of sharp lips has a gap
/// where its period is under some 26 frames. At a pressure of 0.2 it speaks below 1.86 kHz at
/// 48 kHz (1.7 kHz at 44.1 kHz) and not from there to 2 kHz, though at 0.25 it does.
#[test]
fn at_the_sample_rate_a_sharp_lip_has_a_gap() {
    for (rate, speaking, silent) in [
        (48_000.0, 1_840.0, [1_860.0, 1_920.0, 2_000.0]),
        (44_100.0, 1_680.0, [1_700.0, 1_860.0, 2_000.0]),
    ] {
        let blow = |note: f64, pressure: f64| {
            let b = Brass::with_oversampling(
                LowestPitch::DEFAULT,
                highest(2_000.0),
                SampleRate::new(rate).unwrap(),
                None,
            );
            sharp_blow(b, rate, 8, note, pressure).0
        };
        assert!(blow(speaking, 0.2) > 0.05, "{speaking} Hz at {rate}");
        for note in silent {
            assert!(blow(note, 0.2) < 0.01, "{note} Hz at {rate}");
            assert!(blow(note, 0.25) > 0.05, "{note} Hz at {rate}");
        }
    }
    let b = Brass::with_oversampling(
        LowestPitch::DEFAULT,
        highest(2_000.0),
        SampleRate::new(96_000.0).unwrap(),
        None,
    );
    assert!(sharp_blow(b, 96_000.0, 8, 2_000.0, 0.2).0 > 0.05);
}

/// The factor by the top of the range over the rate: a period at the top of at least 26.1 frames of
/// the loop, 1.84 kHz at 48 kHz without one and 3.68 kHz at twice. A top over `fs / 8` counts as
/// that. A factor of 1 has no latency.
#[test]
fn the_top_of_the_range_chooses_the_factor() {
    use OversamplingFactor::{X2, X4};
    for (top, rate, want) in [
        (1_839.0, 48_000.0, None),
        (1_840.0, 48_000.0, Some(X2)),
        (3_678.0, 48_000.0, Some(X2)),
        (3_679.0, 48_000.0, Some(X4)),
        (20_000.0, 48_000.0, Some(X4)),
        (1_689.0, 44_100.0, None),
        (1_690.0, 44_100.0, Some(X2)),
        (2_000.0, 96_000.0, None),
    ] {
        let b = Brass::<f32>::new(
            LowestPitch::DEFAULT,
            highest(top),
            SampleRate::new(rate).unwrap(),
        );
        assert_eq!(b.oversampling(), want, "{top} Hz at {rate}");
        assert_eq!(b.latency().is_zero(), want.is_none());
    }
}

/// A brass at 48 kHz with its loop at `factor` times it, over the whole range.
fn at_factor(factor: Option<OversamplingFactor>, c: &BrassControls) -> Brass<f64> {
    let mut b = Brass::with_oversampling(
        LowestPitch::DEFAULT,
        highest(6_000.0),
        SampleRate::HZ_48000,
        factor,
    );
    b.retarget(c);
    b
}

/// An oversampled brass is the same instrument: the bell keeps its corner in Hz, so the first
/// twelve partials of a low note, to past the corner of a dark bell, are within 1 dB of the level
/// they have at the sample rate, and its attack comes later by the latency.
#[test]
fn oversampled_a_brass_keeps_its_tone_and_is_late_by_its_latency() {
    let c = BrassControls {
        reflection: ReflectionPole::new(-0.8).unwrap(),
        ..controls(116.5, 2)
    };
    let blow = |factor| {
        let mut x = vec![0.6; 48_000];
        let mut b = at_factor(factor, &c);
        b.process(&mut x);
        (x, b.latency().get().get())
    };
    let (plain, _) = blow(None);
    for factor in [OversamplingFactor::X2, OversamplingFactor::X4] {
        let (y, latency) = blow(Some(factor));
        for k in 1..=12 {
            let [a, b] = [&plain, &y].map(|x| level(&x[x.len() - 8_192..], 233.0 * f64::from(k)));
            let db = 20.0 * (b / a).log10();
            assert!(db.abs() < 1.0, "{factor:?}, partial {k}: {db} dB");
        }
        // When the first trip round the bore reaches the bell, to half its first height.
        let arrives = |x: &[f64]| {
            let peak = x[..600].iter().fold(0.0f64, |a, v| a.max(v.abs()));
            x.iter().position(|v| v.abs() > 0.5 * peak).unwrap()
        };
        let lag = arrives(&y) - arrives(&plain);
        assert!(
            lag.abs_diff(latency) <= 1,
            "{factor:?}: {lag} against {latency}"
        );
    }
}

/// A pitch above the range's top moves to it; one that is not finite is the lowest.
#[test]
fn a_brass_pitch_above_the_range_moves_to_its_top() {
    let loop_of = |f: f64| {
        let mut b = Brass::<f64>::new(LowestPitch::DEFAULT, highest(1_000.0), SampleRate::HZ_48000);
        b.retarget(&BrassControls {
            frequency: Hz::new(f),
            ..BrassControls::DEFAULT
        });
        (b.tap, b.interpolator.weight.to_bits())
    };
    assert_eq!(loop_of(1_500.0), loop_of(1_000.0));
    assert_ne!(loop_of(900.0), loop_of(1_000.0));
    assert_eq!(loop_of(f64::INFINITY), loop_of(20.0));
}

/// The bore is one period at the fundamental, lengthened by the pull it makes up: the whole delay,
/// the interpolator's phase delay and the bell's, less the lead of the DC blocker, all at the note,
/// add up to `fs / f0` and that pull.
#[test]
fn the_bore_is_one_period_and_the_pull_long() {
    for (f0, n, a, d) in [
        (20.0, 1, -0.99, 0.02),
        (116.5, 4, -0.5, 0.05),
        (466.0, 2, -0.3, 0.2),
        (1_000.0, 1, -0.99, 0.2),
    ] {
        let b = brass(&BrassControls {
            reflection: ReflectionPole::new(a).unwrap(),
            damping: LipDamping::new(d).unwrap(),
            ..controls(f0, n)
        });
        let w = TAU * f0 / 48_000.0;
        let note = w * f64::from(n);
        let c = b.interpolator.weight;
        let fraction = (c * note.sin()).atan2(1.0 - c + c * note.cos()) / note;
        let pole = b.pole;
        let lead =
            note.sin().atan2(1.0 - note.cos()) - (pole * note.sin()).atan2(1.0 - pole * note.cos());
        let total = b.tap.span().get() + fraction + pole_phase_delay(a, note) - lead / note;
        let want = 48_000.0 / f0 + pull(48_000.0 / f0, f64::from(n), note, a, d, 1.0);
        assert!((total - want).abs() < 1e-6, "{f0} Hz: {total} {want}");
    }
}

/// Harder blowing puts more into the upper partials: for partials 1 to 4 of a 116.5 Hz bore the
/// spectral centroid rises at each step of the pressure, and at 4 is at least 1.4 times that at 0.2.
#[test]
fn more_pressure_brightens_the_tone() {
    for n in 1..=4 {
        let c = controls(116.5, n);
        let note = 116.5 * f64::from(n);
        let centroid = [0.2, 1.0, 4.0].map(|pressure| {
            let y = steady(&c, pressure, 24_000);
            let at = peak_near(&y, TAU * note / 48_000.0) / TAU * 48_000.0;
            let (mut moment, mut power) = (0.0, 0.0);
            for k in (1..=24).take_while(|&k| at * f64::from(k) < 20_000.0) {
                let a = level(&y, at * f64::from(k));
                moment += f64::from(k) * a * a;
                power += a * a;
            }
            moment / power
        });
        assert!(
            centroid[0] < centroid[1] && centroid[1] < centroid[2],
            "{n}: {centroid:?}"
        );
        assert!(centroid[2] > 1.4 * centroid[0], "{n}: {centroid:?}");
    }
}

/// With the breath stopped the instrument is under the floor of the pressure past its tail, after a
/// steady blow and after a rough one of either sign. The tail is no shorter than the frames a shut
/// bore takes to carry its largest wave, the pressure over `1 - g`, under the floor.
#[test]
fn the_brass_is_silent_past_its_tail_once_the_breath_stops() {
    for (bore, n, a, factor) in [
        (116.5, 4, -0.05, None),
        (466.0, 2, -0.3, None),
        (233.0, 4, -0.99, None),
        (466.0, 2, -0.3, Some(OversamplingFactor::X4)),
        (233.0, 4, -0.99, Some(OversamplingFactor::X2)),
    ] {
        let c = BrassControls {
            reflection: ReflectionPole::new(a).unwrap(),
            ..controls(bore, n)
        };
        let rough: Vec<f64> = noise(12_000, 9).iter().map(|v| v.signum()).collect();
        for blow in [vec![1.0; 12_000], rough] {
            for floor in [Db::new(-60.0), Db::new(-120.0)] {
                let mut b = at_factor(factor, &c);
                b.process(&mut blow.clone());
                assert_eq!(b.tail(floor), Tail::Unknown);
                let mut y = vec![0.0; 1];
                b.process(&mut y);
                let Tail::Finite(tail) = b.tail(floor) else {
                    panic!("a finite tail")
                };
                let tail = tail.get();
                let largest = 1.0 / (1.0 - BORE_GAIN);
                let decay =
                    48_000.0 / bore * (floor.to_amplitude().get() / largest).ln() / BORE_GAIN.ln();
                assert!(
                    tail as f64 > 1.3 * decay,
                    "{bore} Hz, {a}, {floor:?}: {tail} against {decay}"
                );
                y.resize(tail + 4_800, 0.0);
                b.process(&mut y[1..]);
                let peak = vec![1.0; blow.len()];
                assert_tail_covers(
                    &format!("{bore} Hz, {a}, {floor:?}"),
                    &peak,
                    tail,
                    floor,
                    &[&y],
                );
            }
        }
    }
}

/// After a steady blow at a pressure of 1 the tail is 7 to 35 times the ring left above the floor.
#[test]
fn the_tail_is_some_times_the_ring_of_a_steady_blow() {
    for (bore, n, a) in [
        (55.0, 2, -0.5),
        (116.5, 4, -0.05),
        (116.5, 2, -0.95),
        (233.0, 4, -0.99),
        (466.0, 2, -0.3),
        (466.0, 1, -0.3),
        (2_000.0, 1, -0.5),
    ] {
        let c = BrassControls {
            reflection: ReflectionPole::new(a).unwrap(),
            ..controls(bore, n)
        };
        for (floor, factor) in [
            (Db::new(-60.0), None),
            (Db::new(-120.0), None),
            (Db::new(-60.0), Some(OversamplingFactor::X4)),
        ] {
            let mut b = at_factor(factor, &c);
            b.process(&mut vec![1.0; 48_000]);
            b.tick(0.0);
            let Tail::Finite(tail) = b.tail(floor) else {
                panic!("a finite tail")
            };
            let tail = tail.get();
            let level = floor.to_amplitude().get();
            let mut y = vec![0.0; tail];
            b.process(&mut y);
            let ring = y.iter().rposition(|v| v.abs() > level).unwrap_or(0);
            let times = tail as f64 / ring as f64;
            assert!(
                (7.0..35.0).contains(&times),
                "{bore} Hz, {a}, {floor:?}: {tail} is {times} times {ring}"
            );
        }
    }
}

/// Lips kept shut give back all that reaches them, which is the most the bound allows for: the bore
/// then rings past a third of its tail at -120 dB, and no further than the tail.
#[test]
fn a_bore_with_shut_lips_rings_past_a_third_of_its_tail() {
    for (bore, a) in [(233.0, -0.5), (466.0, -0.3)] {
        let c = BrassControls {
            reflection: ReflectionPole::new(a).unwrap(),
            ..controls(bore, 2)
        };
        let floor = Db::new(-120.0);
        let mut b = brass(&c);
        b.process(&mut vec![1.0; 12_000]);
        b.tick(0.0);
        let Tail::Finite(tail) = b.tail(floor) else {
            panic!("a finite tail")
        };
        let tail = tail.get();
        let y: Vec<f64> = (0..tail + 4_800)
            .map(|_| {
                b.lift = -REST_OPENING;
                b.tick(0.0)
            })
            .collect();
        let level = floor.to_amplitude().get();
        let last = y.iter().rposition(|v| v.abs() > level).unwrap_or(0);
        assert!(last <= tail, "{bore} Hz: {last} past {tail}");
        assert!(last * 3 > tail, "{bore} Hz: {tail} is far past {last}");
    }
}

/// An oversampled instrument is at rest only once its half-bands are too: with the loop emptied
/// under a half-band that still rings, it is not.
#[test]
fn an_oversampled_brass_is_not_at_rest_while_its_half_bands_ring() {
    let mut b = at_factor(Some(OversamplingFactor::X4), &controls(466.0, 2));
    b.process(&mut vec![0.7; 4_800]);
    b.bore.reset();
    b.interpolator.reset();
    b.reflect_state = FirstOrderState::default();
    (b.last, b.blocked, b.lift) = (0.0, 0.0, 0.0);
    b.lip_state = SvfState::default();
    assert!(!b.is_at_rest());
    assert!((0..36).any(|_| b.tick(0.0) != 0.0));
}

/// After a blow the instrument comes to rest, and gives exactly nothing from then on.
#[test]
fn the_brass_comes_to_rest_after_the_breath_stops() {
    for top in [1_800.0, 6_000.0] {
        flush_denormals::with_no_denormals(|| {
            let mut b = Brass::<f32>::new(LowestPitch::DEFAULT, highest(top), SampleRate::HZ_48000);
            assert!(b.is_at_rest());
            let mut x = vec![0.0f32; 4_800];
            b.process(&mut x);
            assert!(x.iter().all(|&y| y == 0.0) && b.is_at_rest());
            let frames = frames_to_rest(
                &mut b,
                |b, x| b.process(x),
                Brass::is_at_rest,
                4_800,
                960_000,
            );
            assert!(frames.is_some());
            let mut silence = vec![0.0f32; 4_800];
            b.process(&mut silence);
            assert!(silence.iter().all(|&y| y == 0.0));
        });
    }
}

/// The DC blocker ends its own ring, so at the default bell the instrument comes to rest with no
/// flush-to-zero too.
#[test]
fn the_brass_comes_to_rest_with_no_flush_to_zero() {
    let mut b = Brass::<f32>::new(LowestPitch::DEFAULT, highest(1_800.0), SampleRate::HZ_48000);
    let frames = frames_to_rest(
        &mut b,
        |b, x| b.process(x),
        Brass::is_at_rest,
        4_800,
        960_000,
    );
    assert!(frames.is_some());
}

/// A reset instrument gives, bit for bit, what a new one at its controls gives, and is at rest.
#[test]
fn a_reset_brass_is_a_new_one() {
    let c = controls(116.5, 3);
    for factor in [None, Some(OversamplingFactor::X4)] {
        let mut b = at_factor(factor, &c);
        b.process(&mut vec![0.8; 3_000]);
        assert!(!b.is_at_rest());
        b.reset();
        assert!(b.is_at_rest());
        assert!(matches!(b.tail(Db::new(-60.0)), Tail::Finite(_)));
        let (mut again, mut fresh) = (vec![0.8; 3_000], vec![0.8; 3_000]);
        b.process(&mut again);
        at_factor(factor, &c).process(&mut fresh);
        let bits = |y: &[f64]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&again), bits(&fresh), "{factor:?}");
    }
}

/// `advance` ends a blow as a frame of no pressure does, and on an instrument at rest it leaves what
/// running silence leaves.
#[test]
fn advance_is_running_silence_on_a_brass_at_rest() {
    let c = BrassControls::DEFAULT;
    let mut b = brass(&c);
    b.tick(0.7);
    b.advance(Samples::new(0));
    assert_eq!(b.tail(Db::new(-60.0)), Tail::Unknown);
    b.advance(Samples::new(1));
    assert!(matches!(b.tail(Db::new(-60.0)), Tail::Finite(_)));
    let (mut ran, mut skipped) = (brass(&c), brass(&c));
    ran.process(&mut vec![0.0; 1_000]);
    skipped.advance(Samples::new(1_000));
    let (mut x, mut y) = (vec![0.7; 1_000], vec![0.7; 1_000]);
    ran.process(&mut x);
    skipped.process(&mut y);
    assert_eq!(x, y);
}

/// A NaN or an infinity in the pressure does not latch: the instrument is reset after the block, and
/// the next one is a new instrument's bit for bit.
#[test]
fn a_non_finite_pressure_resets_the_brass() {
    let c = BrassControls::DEFAULT;
    for (bad, factor) in [
        (f64::NAN, None),
        (f64::INFINITY, Some(OversamplingFactor::X2)),
        (f64::NEG_INFINITY, Some(OversamplingFactor::X4)),
    ] {
        let mut b = at_factor(factor, &c);
        let mut x = vec![0.7; 2_000];
        x[1_000] = bad;
        b.process(&mut x);
        assert!(b.is_finite(), "{bad}");
        let (mut after, mut fresh) = (vec![0.7; 2_000], vec![0.7; 2_000]);
        b.process(&mut after);
        at_factor(factor, &c).process(&mut fresh);
        assert!(fresh.iter().any(|&y| y != 0.0));
        let bits = |y: &[f64]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&after), bits(&fresh), "{bad}");
    }
}

/// At the corners of the controls and under a hostile pressure, far past any mouth's and of either
/// sign, every output is finite and the instrument stays bounded by what it is blown with.
#[test]
fn every_output_is_finite_at_the_corners() {
    let pressures: Vec<f32> = noise(2_000, 5).iter().map(|&v| 1e4 * v as f32).collect();
    for frequency in [0.0, f64::NAN, 1.0, 100.0, 1e9] {
        for lip in [-1.0, f64::INFINITY, 1.0, 1e9] {
            for (damping, pole) in [(0.02, -0.99), (0.2, 0.0), (0.02, -0.5)] {
                let c = BrassControls {
                    frequency: Hz::new(frequency),
                    lip: Hz::new(lip),
                    damping: LipDamping::new(damping).unwrap(),
                    reflection: ReflectionPole::new(pole).unwrap(),
                };
                let mut b =
                    Brass::<f32>::new(LowestPitch::DEFAULT, highest(1_800.0), SampleRate::HZ_48000);
                b.retarget(&c);
                for blow in [pressures.clone(), vec![1e4; 2_000], vec![-1e4; 2_000]] {
                    let mut x = blow;
                    for p in &mut x {
                        *p = b.tick(*p);
                    }
                    assert!(x.iter().all(|y| y.is_finite() && y.abs() < 1e7), "{c:?}");
                }
            }
        }
    }
}

/// Nothing but `new` allocates.
#[test]
fn the_per_block_methods_do_not_allocate() {
    for factor in [None, Some(OversamplingFactor::X8)] {
        let mut b = at_factor(factor, &BrassControls::DEFAULT);
        let mut x = vec![0.7; 512];
        assert_no_alloc(|| {
            b.retarget(&controls(87.0, 3));
            b.process(&mut x);
            b.tick(0.0);
            let _ = b.tail(Db::new(-60.0));
            let _ = (b.is_at_rest(), b.is_finite());
            b.advance(Samples::new(64));
            b.reset();
        });
    }
}

/// A `Param` of the lip damping holds its number: a clone reads what was stored, and a write outside
/// the range is refused.
#[cfg(feature = "param")]
#[test]
fn the_lip_damping_is_a_param_value_with_its_own_range() {
    use tutti_param::{Param, ParamValue};

    let damping = |v| LipDamping::new(v).unwrap();
    let control = Param::new(damping(0.05));
    let reader = control.clone();
    control.store(damping(0.1));
    assert_eq!(reader.load(), damping(0.1));
    assert!(LipDamping::checked_from_cell(0.2).is_some());
    assert_eq!(LipDamping::checked_from_cell(0.5), None);
    assert_eq!(LipDamping::checked_from_cell(f64::NAN), None);
    assert_eq!(LipDamping::from_cell(0.5).to_cell(), 0.2);
}
