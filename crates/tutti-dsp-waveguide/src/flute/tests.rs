use super::*;
use crate::testing::{cents, frames_to_rest, peak};
use tutti_dsp_fixtures::{assert_tail_covers, dtft_magnitude, noise};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

fn controls(frequency: f64, jet: f64) -> FluteControls {
    FluteControls {
        frequency: Hz::new(frequency),
        jet: JetRatio::new(jet).unwrap(),
        ..FluteControls::DEFAULT
    }
}

fn flute(c: &FluteControls) -> Flute<f64> {
    let mut f = Flute::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    f.retarget(c);
    f
}

/// One second of a steady blow; the last 16 384 frames.
fn steady(c: &FluteControls, pressure: f64) -> Vec<f64> {
    let mut x = vec![pressure; 48_000];
    flute(c).process(&mut x);
    x[31_616..].to_vec()
}

/// The frequency, in Hz at 48 kHz, of the largest peak within 3% of `near`, and the level there.
fn partial(x: &[f64], near: f64) -> (f64, f64) {
    let w = TAU * near / 48_000.0;
    let at = peak(x, 0.97 * w, 1.03 * w);
    (at / TAU * 48_000.0, dtft_magnitude(x, at) / x.len() as f64)
}

#[test]
fn the_jet_ratio_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: JetRatio::new,
        get: JetRatio::get,
        valid: &[0.05, 0.25, 0.5, 1.0],
        invalid: &[0.049, 0.0, -0.5, 1.001, f64::NAN, f64::INFINITY],
    });
    check_range_contract(&RangeContract {
        new: JetOffset::new,
        get: JetOffset::get,
        valid: &[0.05, 0.25, 1.0],
        invalid: &[0.049, 0.0, -0.25, 1.001, f64::NAN, f64::INFINITY],
    });
}

/// At a pressure of 1 and the jet a quarter of a period late, every semitone from C4 to C7, and the
/// notes at the ends of the range, sounds its own pitch within 2 cents, at 44.1 and 96 kHz.
#[test]
fn a_blown_flute_sounds_its_tuned_pitch() {
    let octaves = (0..=36).map(|n| 261.625_565 * 2f64.powf(f64::from(n) / 12.0));
    let notes: Vec<f64> = octaves
        .chain([27.5, 55.0, 110.0, 4_186.0, 5_400.0])
        .collect();
    for rate in [44_100.0, 96_000.0] {
        for &f0 in &notes {
            let mut f = Flute::<f64>::new(LowestPitch::DEFAULT, SampleRate::new(rate).unwrap());
            f.retarget(&controls(f0, 0.25));
            // The lowest notes build up over tens of periods.
            let seconds = if f0 < 200.0 { 2.0 } else { 0.5 };
            let mut x = vec![1.0; (rate * seconds) as usize];
            f.process(&mut x);
            let y = &x[x.len() - 16_384.max(x.len() / 4)..];
            let w = TAU * f0 / rate;
            let at = peak(y, 0.97 * w, 1.03 * w);
            let level = dtft_magnitude(y, at) / y.len() as f64;
            assert!(level > 5e-3, "{f0} Hz at {rate}: level {level}");
            assert!(
                cents(at, w).abs() < 2.0,
                "{f0} Hz at {rate}: {}",
                cents(at, w)
            );
        }
    }
}

/// Each C from 261 to 2093 Hz sounds its own pitch from a pressure of 0.55 to one of 1.75; at 0.5
/// the lower three sound their third mode.
#[test]
fn a_flute_sounds_its_note_from_a_soft_blow_to_a_hard_one() {
    for f0 in [261.625_565, 523.251_13, 1_046.502_3, 2_093.004_5] {
        let near = |pressure: f64, mode: f64| {
            let y = steady(&controls(f0, 0.25), pressure);
            let w = TAU * f0 * mode / 48_000.0;
            let at = peak(&y, 0.95 * w, 1.05 * w);
            dtft_magnitude(&y, at) / y.len() as f64
        };
        for pressure in [0.55, 1.75] {
            let (note, third) = (near(pressure, 1.0), near(pressure, 3.0));
            assert!(
                note > 1e-2 && note > third,
                "{f0} Hz at {pressure}: {note} {third}"
            );
        }
        if f0 < 2_000.0 {
            assert!(near(0.5, 3.0) > 10.0 * near(0.5, 1.0), "{f0} Hz at 0.5");
        }
    }
}

/// A jet an eighth of the period late sounds the octave, and one of a twelfth the third mode, each
/// near its harmonic; the fundamental is under a hundredth of it.
#[test]
fn a_shorter_jet_climbs_the_modes() {
    for (jet, mode) in [(0.125, 2), (0.08, 3)] {
        let y = steady(&controls(440.0, jet), 1.0);
        let (got, level) = partial(&y, 440.0 * f64::from(mode));
        assert!(level > 1e-2, "{jet}: level {level}");
        assert!(
            cents(got, 440.0 * f64::from(mode)).abs() < 25.0,
            "{jet}: {got}"
        );
        let under = dtft_magnitude(&y, TAU * 440.0 / 48_000.0) / y.len() as f64;
        assert!(under < 0.01 * level, "{jet}: {under} against {level}");
    }
}

/// A finite pressure under 0 is no blow: bit for bit a pressure of 0.
#[test]
fn a_pressure_under_zero_is_none() {
    let (mut a, mut b) = (
        flute(&FluteControls::DEFAULT),
        flute(&FluteControls::DEFAULT),
    );
    let (mut x, mut y) = (vec![1.0; 2_000], vec![1.0; 2_000]);
    a.process(&mut x);
    b.process(&mut y);
    let (mut x, mut y) = (vec![0.0; 500], vec![-1.0; 500]);
    a.process(&mut x);
    b.process(&mut y);
    assert!(x.iter().any(|&v| v != 0.0));
    let bits = |y: &[f64]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&x), bits(&y));
    assert!(matches!(b.tail(Db::new(-60.0)), Tail::Finite(_)));
}

/// `advance` ends a blow as a frame of no pressure does, and on a flute at rest it leaves what
/// running silence leaves, bit for bit.
#[test]
fn advance_is_running_silence_on_a_flute_at_rest() {
    let mut f = flute(&FluteControls::DEFAULT);
    f.tick(0.7);
    f.advance(Samples::new(0));
    assert_eq!(f.tail(Db::new(-60.0)), Tail::Unknown);
    f.advance(Samples::new(1));
    assert!(matches!(f.tail(Db::new(-60.0)), Tail::Finite(_)));
    let c = FluteControls {
        noise: Normalized::new(0.3).unwrap(),
        ..FluteControls::DEFAULT
    };
    let (mut ran, mut skipped) = (flute(&c), flute(&c));
    ran.process(&mut vec![0.0; 1_000]);
    skipped.advance(Samples::new(1_000));
    let (mut a, mut b) = (vec![0.7; 1_000], vec![0.7; 1_000]);
    ran.process(&mut a);
    skipped.process(&mut b);
    assert_eq!(a, b);
}

/// With the breath stopped, the flute is under the floor of the pressure past its tail, and at -120
/// dB rings a fair part of it: the figure is at most 6 times the ring. Blown with a steady and with a noisy
/// pressure, with and without turbulence, at -60 and -120 dB.
#[test]
fn the_flute_is_silent_past_its_tail_once_the_breath_stops() {
    for (f0, offset, turbulence) in [
        (55.0, 0.25, 0.0),
        (440.0, 0.25, 1.0),
        (440.0, 1.0, 0.0),
        (2_000.0, 0.5, 0.5),
    ] {
        let c = FluteControls {
            offset: JetOffset::new(offset).unwrap(),
            noise: Normalized::new(turbulence).unwrap(),
            ..controls(f0, 0.25)
        };
        let rough: Vec<f64> = noise(24_000, 9)
            .iter()
            .map(|&v: &f64| if v > 0.0 { 1.0 } else { 0.5 })
            .collect();
        let soft = vec![0.01; 24_000];
        for blow in [vec![1.0; 24_000], rough, soft] {
            let largest = blow.iter().copied().fold(0.0, f64::max);
            for floor in [Db::new(-60.0), Db::new(-120.0)] {
                let mut f = flute(&c);
                let mut x = blow.clone();
                f.process(&mut x);
                assert_eq!(f.tail(floor), Tail::Unknown);
                let mut y = vec![0.0; 1];
                f.process(&mut y);
                let Tail::Finite(tail) = f.tail(floor) else {
                    panic!("a finite tail")
                };
                let tail = tail.get();
                y.resize(tail + tail / 2 + 2, 0.0);
                f.process(&mut y[1..]);
                let what = format!("{f0} Hz, {offset}, {floor:?}");
                let peak = vec![largest; blow.len()];
                assert_tail_covers(&what, &peak, tail, floor, &[&y]);
                let level = floor.to_amplitude().get() * largest;
                let last = y.iter().rposition(|v| v.abs() > level).unwrap_or(0);
                // At -120 dB the figure is near the ring of a note that sounds; the soft blow
                // starts none, and the figure then counts a state the output barely shows.
                if floor == Db::new(-120.0) && largest == 1.0 {
                    assert!(last * 6 > tail, "{what}: tail {tail} is far past {last}");
                }
            }
        }
    }
}

/// A flute with no noise and no pressure is silent, and after a blow it comes to rest.
#[test]
fn a_flute_comes_to_rest_after_the_breath_stops() {
    flush_denormals::with_no_denormals(|| {
        let mut f = Flute::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
        assert!(f.is_at_rest());
        let mut x = vec![0.0f32; 4_800];
        f.process(&mut x);
        assert!(x.iter().all(|&y| y == 0.0) && f.is_at_rest());
        let frames = frames_to_rest(
            &mut f,
            |f, x| f.process(x),
            Flute::is_at_rest,
            4_800,
            960_000,
        );
        assert!(frames.is_some());
        let mut silence = vec![0.0f32; 4_800];
        f.process(&mut silence);
        assert!(silence.iter().all(|&y| y == 0.0));
    });
}

/// A reset at a block's end of a flute at rest changes nothing that follows, so a render that
/// resets there and one whose cut passes over the rest are the same bit for bit. The second note
/// draws the noise after the first's, not the first's again, and `restart` with `reset` is a new
/// flute.
#[test]
fn a_reset_keeps_the_breaths_place_in_its_noise() {
    let c = FluteControls {
        noise: Normalized::new(0.3).unwrap(),
        ..FluteControls::DEFAULT
    };
    let bits = |y: &[f32]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    flush_denormals::with_no_denormals(|| {
        let new = || {
            let mut f = Flute::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
            f.retarget(&c);
            f
        };
        let note = vec![0.7f32; 2_000];
        let rest = {
            let mut f = new();
            f.process(&mut note.clone());
            frames_to_rest(&mut f, |f, x| f.process(x), Flute::is_at_rest, 480, 960_000)
                .expect("the flute comes to rest")
        };
        let mut signal = note.clone();
        signal.resize(note.len() + rest, 0.0);
        let cut = signal.len();
        signal.extend_from_slice(&note);

        // One cut at the end of the rest, where the flute is reset.
        let mut reset = signal.clone();
        let mut f = new();
        let (before, after) = reset.split_at_mut(cut);
        f.process(before);
        assert!(f.is_at_rest());
        f.reset();
        f.process(after);
        // No cut there, and no reset.
        let mut run_on = signal.clone();
        new().process(&mut run_on);
        assert_eq!(bits(&reset), bits(&run_on));

        let mut first = note.clone();
        new().process(&mut first);
        assert_ne!(bits(&reset[cut..]), bits(&first));
        f.reset();
        f.restart();
        let mut again = note.clone();
        f.process(&mut again);
        assert_eq!(bits(&again), bits(&first));
    });
}

/// A `Param` of the jet ratio and of the offset holds its number: a clone reads what was
/// stored, and a write outside the range is refused.
#[cfg(feature = "param")]
#[test]
fn the_jet_and_the_offset_are_param_values_with_their_own_ranges() {
    use tutti_param::{Param, ParamValue};

    fn check<P: ParamValue + core::fmt::Debug>(start: P, next: P, edge: f64, past: f64) {
        let control = Param::new(start);
        let reader = control.clone();
        control.store(next);
        assert_eq!(reader.load(), next);
        assert_eq!(P::checked_from_cell(next.to_cell()), Some(next));
        assert!(P::checked_from_cell(edge).is_some());
        assert_eq!(P::checked_from_cell(past), None);
        assert_eq!(P::checked_from_cell(f64::NAN), None);
        assert_eq!(P::from_cell(past).to_cell(), edge);
    }

    let jet = |v| JetRatio::new(v).unwrap();
    check(jet(0.25), jet(0.125), 1.0, 1.5);
    let offset = |v| JetOffset::new(v).unwrap();
    check(offset(0.25), offset(0.5), 1.0, 1.5);
}

/// A NaN or an infinity in the pressure does not latch: the flute is reset after the block, and
/// the next one, noise and all, is a fresh flute's bit for bit.
#[test]
fn a_non_finite_pressure_resets_the_flute() {
    let c = FluteControls {
        noise: Normalized::new(0.3).unwrap(),
        ..FluteControls::DEFAULT
    };
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut f = flute(&c);
        let mut x = vec![0.7; 2_000];
        x[1_000] = bad;
        f.process(&mut x);
        assert!(f.is_finite(), "{bad}");
        let (mut after, mut fresh) = (vec![0.7; 2_000], vec![0.7; 2_000]);
        f.process(&mut after);
        flute(&c).process(&mut fresh);
        assert!(fresh.iter().any(|&y| y != 0.0));
        let bits = |y: &[f64]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&after), bits(&fresh), "{bad}");
    }
}

/// The turbulence changes the tone and is the same from the same start; with none the flute draws
/// nothing from it.
#[test]
fn the_breath_noise_is_seeded() {
    let quiet = steady(&FluteControls::DEFAULT, 0.7);
    let c = FluteControls {
        noise: Normalized::new(0.2).unwrap(),
        ..FluteControls::DEFAULT
    };
    let rough = steady(&c, 0.7);
    assert_eq!(rough, steady(&c, 0.7));
    let apart = quiet
        .iter()
        .zip(&rough)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(apart > 0.01, "{apart}");
}
