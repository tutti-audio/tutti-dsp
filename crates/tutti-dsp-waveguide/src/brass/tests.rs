use super::*;
use crate::testing::{cents, frames_to_rest, peak_near};
use assert_no_alloc::assert_no_alloc;
use tutti_dsp_fixtures::{assert_tail_covers, dtft_magnitude, noise};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

/// The controls of a bore at `bore` Hz with the lips set for its harmonic `n`.
fn controls(bore: f64, n: u32) -> BrassControls {
    BrassControls {
        frequency: Hz::new(bore),
        lip: BrassControls::lip_for(Hz::new(bore * f64::from(n))),
        ..BrassControls::DEFAULT
    }
}

fn brass(c: &BrassControls) -> Brass<f64> {
    let mut b = Brass::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    b.retarget(c);
    b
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
    rate: f64,
    note: f64,
    pressure: f64,
    seconds: f64,
) -> (f64, f64, Vec<f64>) {
    let mut b = Brass::<f64>::new(LowestPitch::DEFAULT, SampleRate::new(rate).unwrap());
    b.retarget(c);
    let frames = (rate * seconds) as usize;
    let mut x = vec![pressure; frames];
    b.process(&mut x);
    let y = x.split_off(frames - 8_192);
    let w = TAU * note / rate;
    let got = peak_near(&y, w);
    (cents(got, w), got / TAU * rate, y)
}

/// Lips set for a harmonic sound it within 3.5 cents at soft and loud pressures, over which the
/// pitch moves under 3.5 cents, and its neighbours in the series are not what sounds: partials 1 to 8
/// of `bores`, up to 2 kHz, with a bell pole of `pole`. The note is read two seconds in for a bore
/// under 116.5 Hz and half a second in from there up.
fn sounds_its_harmonics(rate: f64, pole: f64, bores: &[f64]) {
    for &bore in bores {
        let seconds = if bore < 116.5 { 2.0 } else { 0.5 };
        for n in 1..=8 {
            let note = bore * f64::from(n);
            if note > 2_000.0 {
                continue;
            }
            let c = BrassControls {
                reflection: ReflectionPole::new(pole).unwrap(),
                ..controls(bore, n)
            };
            let [soft, loud] = [0.2, 4.0].map(|pressure| {
                let (off, at, y) = pitch(&c, rate, note, pressure, seconds);
                let what = format!("{bore} Hz, {n}, {pressure} at {rate}, {pole}");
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
            assert!((soft - loud).abs() < 3.5, "{bore} Hz, {n}: {soft} {loud}");
        }
    }
}

#[test]
fn the_lips_sound_the_harmonic_of_a_low_bore() {
    sounds_its_harmonics(48_000.0, -0.5, &[55.0, 58.1, 87.0]);
}

#[test]
fn the_lips_sound_the_harmonic_of_a_middle_bore() {
    sounds_its_harmonics(48_000.0, -0.5, &[116.5, 174.0, 241.46]);
}

#[test]
fn the_lips_sound_the_harmonic_of_a_high_bore() {
    sounds_its_harmonics(48_000.0, -0.5, &[282.61, 395.37, 441.15, 466.0]);
}

/// The bell's dispersion is made up too, from no filtering at all to a dark bell.
#[test]
fn the_pitch_holds_with_a_dark_and_a_bright_bell() {
    for pole in [-0.8, -0.0001] {
        sounds_its_harmonics(
            48_000.0,
            pole,
            &[55.0, 116.5, 282.61, 395.37, 441.15, 466.0],
        );
    }
}

#[test]
fn the_pitch_holds_at_44_1_khz() {
    for pole in [-0.5, -0.8] {
        sounds_its_harmonics(44_100.0, pole, &[58.1, 116.5, 395.37, 466.0]);
    }
}

#[test]
fn the_pitch_holds_at_96_khz() {
    for pole in [-0.5, -0.8] {
        sounds_its_harmonics(96_000.0, pole, &[58.1, 116.5, 395.37, 466.0]);
    }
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
                    let (off, ..) = pitch(&c, 48_000.0, bore * f64::from(n), pressure, 2.0);
                    assert!(off.abs() < bound, "{bore} Hz, {n}, {damping}: {off}");
                    if damping == 0.2 && bore == 55.0 && n == 1 && pressure == 4.0 {
                        assert!(off > 30.0, "{off}");
                    }
                }
            }
        }
    }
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
        let want = 48_000.0 / f0 + pull(48_000.0 / f0, f64::from(n), note, a, d);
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
    for (bore, n, a) in [(116.5, 4, -0.05), (466.0, 2, -0.3), (233.0, 4, -0.99)] {
        let c = BrassControls {
            reflection: ReflectionPole::new(a).unwrap(),
            ..controls(bore, n)
        };
        let rough: Vec<f64> = noise(12_000, 9).iter().map(|v| v.signum()).collect();
        for blow in [vec![1.0; 12_000], rough] {
            for floor in [Db::new(-60.0), Db::new(-120.0)] {
                let mut b = brass(&c);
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
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let mut b = brass(&c);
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

/// After a blow the instrument comes to rest, and gives exactly nothing from then on.
#[test]
fn the_brass_comes_to_rest_after_the_breath_stops() {
    flush_denormals::with_no_denormals(|| {
        let mut b = Brass::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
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

/// The DC blocker ends its own ring, so at the default bell the instrument comes to rest with no
/// flush-to-zero too.
#[test]
fn the_brass_comes_to_rest_with_no_flush_to_zero() {
    let mut b = Brass::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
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
    let mut b = brass(&c);
    b.process(&mut vec![0.8; 3_000]);
    assert!(!b.is_at_rest());
    b.reset();
    assert!(b.is_at_rest());
    assert!(matches!(b.tail(Db::new(-60.0)), Tail::Finite(_)));
    let (mut again, mut fresh) = (vec![0.8; 3_000], vec![0.8; 3_000]);
    b.process(&mut again);
    brass(&c).process(&mut fresh);
    let bits = |y: &[f64]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&again), bits(&fresh));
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
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut b = brass(&c);
        let mut x = vec![0.7; 2_000];
        x[1_000] = bad;
        b.process(&mut x);
        assert!(b.is_finite(), "{bad}");
        let (mut after, mut fresh) = (vec![0.7; 2_000], vec![0.7; 2_000]);
        b.process(&mut after);
        brass(&c).process(&mut fresh);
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
                let mut b = Brass::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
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
    let mut b = brass(&BrassControls::DEFAULT);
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
