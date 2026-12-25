//! Each resonator's tail after its loop changed while it rang.

use crate::testing::PLAIN_WAVEGUIDE;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::{Amplitude, Db, Hz, Normalized, SampleRate, Samples, Seconds, Tail};

use super::{HALF_DB, Since};
use crate::{
    BowedControls, BowedString, Brass, BrassControls, Clarinet, ClarinetControls, DecayPoint,
    DoubleReed, DoubleReedControls, Flute, FluteControls, HammerControls, HighestPitch,
    LowestPitch, ReflectionPole, StrikeSpeed, StringCount, StringDecay, StruckControls,
    StruckString, WaveguideControls, WaveguideString,
};

const RATE: SampleRate = SampleRate::HZ_48000;

/// Asserts the figure after a change is no shorter than the changed loop's own at half the floor,
/// which `fresh` is, and that the sound, `next` run on no input, is under `floor` of `peak` past it.
fn assert_counts(
    name: &str,
    stated: Tail,
    fresh: Tail,
    peak: f64,
    floor: Db,
    mut next: impl FnMut() -> f64,
) {
    let stated = stated.samples().expect("a finite tail").get();
    let fresh = fresh.samples().expect("a finite tail").get();
    assert!(stated >= fresh, "{name} {floor:?}: {stated} under {fresh}");
    let level = floor.to_amplitude().get() * peak;
    let rung =
        (0..stated + 20_000).fold(0, |rung, n| if next().abs() > level { n + 1 } else { rung });
    assert!(rung <= stated, "{name} {floor:?}: {rung} against {stated}");
}

fn half(floor: Db) -> Db {
    Db::new(floor.get() - HALF_DB)
}

fn sine(frequency: f64, n: u32) -> f64 {
    (TAU * frequency * f64::from(n) / RATE.get()).sin()
}

/// The state is read once after a change, and again after something its figure does not bound, for
/// another floor, or while the figure is not known.
#[test]
fn a_figure_is_kept_until_something_excites_the_state() {
    let mut since = Since::default();
    since.input(1.0);
    since.design(false, true);
    let asked = core::cell::Cell::new(0);
    let ask = |since: &Since, floor: Db, figure: Tail| {
        since.tail(
            floor,
            |_| Tail::None,
            |_| {
                asked.set(asked.get() + 1);
                figure
            },
        )
    };
    let [short, long] = [10, 20].map(|n| Tail::Finite(Samples::new(n)));
    assert_eq!(ask(&since, TAIL_FLOOR, Tail::Unknown), Tail::Unknown);
    assert_eq!(ask(&since, TAIL_FLOOR, short), short);
    assert_eq!(ask(&since, TAIL_FLOOR, long), short);
    assert_eq!(asked.get(), 2);
    since.excite();
    assert_eq!(ask(&since, TAIL_FLOOR, long), long);
    assert_eq!(ask(&since, Db::new(-120.0), short), short);
    since.design(false, false);
    assert_eq!(ask(&since, Db::new(-120.0), long), short);
    since.design(false, true);
    assert_eq!(ask(&since, Db::new(-120.0), long), long);
    since.design(true, true);
    assert!(!since.changed());
}

/// A reflection the caller drives in is read into the figure, not left to one kept from before it.
#[test]
fn a_waveguide_string_reads_its_state_again_after_a_reflection() {
    let controls = |decay| WaveguideControls {
        frequency: Hz::new(100.0),
        decay: Some(Seconds::new(decay)),
        ..PLAIN_WAVEGUIDE
    };
    let mut s = WaveguideString::<f64>::new(LowestPitch::DEFAULT, RATE);
    s.retarget(&controls(1.0));
    s.tick(1.0);
    for _ in 0..200_000 {
        s.tick(0.0);
    }
    s.retarget(&controls(0.5));
    let before = s.tail(TAIL_FLOOR);
    for n in 0..4_800 {
        s.tick_reflected(1.0e6 * sine(100.0, n), 0.0);
    }
    let level = Amplitude::clamped(half(TAIL_FLOOR).to_amplitude().get());
    let state = s.tail_now(level);
    let stated = s.tail(TAIL_FLOOR);
    assert!(
        before != state && before.max(state) == state,
        "{before:?} against {state:?}"
    );
    assert_eq!(stated.max(state), stated, "{stated:?} under {state:?}");
}

#[test]
fn a_waveguide_string_counts_what_an_earlier_decay_left() {
    let controls = |decay| WaveguideControls {
        frequency: Hz::new(100.0),
        decay: Some(Seconds::new(decay)),
        ..PLAIN_WAVEGUIDE
    };
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        let mut s = WaveguideString::<f64>::new(LowestPitch::DEFAULT, RATE);
        s.retarget(&controls(1_000.0));
        for n in 0..1_200_000 {
            s.tick(sine(100.0, n));
        }
        let fresh = s.tail_at(&controls(0.02), half(floor));
        s.retarget(&controls(0.02));
        let stated = s.tail(floor);
        assert_counts("string", stated, fresh, 1.0, floor, || s.tick(0.0));
    }
}

#[test]
fn a_bowed_string_counts_what_an_earlier_decay_left() {
    let controls = |decay| BowedControls {
        frequency: Hz::new(200.0),
        decay: Some(Seconds::new(decay)),
        ..BowedControls::DEFAULT
    };
    let highest = HighestPitch::new(Hz::new(1_000.0)).unwrap();
    let bow = Normalized::new(0.5).unwrap();
    let lifted = Normalized::new(0.0).unwrap();
    for (force, floor) in [(lifted, TAIL_FLOOR), (bow, Db::new(-120.0))] {
        let mut s = BowedString::<f64>::new(LowestPitch::DEFAULT, highest, RATE);
        s.retarget(&controls(20.0));
        for _ in 0..48_000 {
            s.tick(0.2, bow);
        }
        s.tick(0.0, force);
        let mut fresh = BowedString::<f64>::new(LowestPitch::DEFAULT, highest, RATE);
        fresh.retarget(&controls(0.05));
        fresh.tick(0.0, force);
        let fresh = fresh.tail(half(floor));
        s.retarget(&controls(0.05));
        let stated = s.tail(floor);
        // The bow injects no more than the velocity it moved at.
        assert_counts("bowed", stated, fresh, 0.2, floor, || s.tick(0.0, force));
    }
}

#[test]
fn a_struck_string_counts_what_an_earlier_decay_left() {
    let controls = |t60| StruckControls {
        decay: StringDecay::Times {
            fundamental: Seconds::new(t60),
            high: DecayPoint {
                frequency: Hz::new(4_000.0),
                time: Seconds::new(t60),
            },
        },
        ..StruckControls::DEFAULT
    };
    let highest = HighestPitch::new(Hz::new(500.0)).unwrap();
    let note = |t60| {
        let mut s = StruckString::<f64>::new(LowestPitch::DEFAULT, highest, StringCount::One, RATE);
        s.retarget(&controls(t60));
        s
    };
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        let mut s = note(10.0);
        s.strike(&HammerControls::DEFAULT, StrikeSpeed::new(2.0).unwrap());
        for _ in 0..24_000 {
            s.tick();
        }
        let fresh = note(0.2).tail(half(floor));
        s.retarget(&controls(0.2));
        let stated = s.tail(floor);
        assert_counts("struck", stated, fresh, 1.0, floor, || s.tick());
    }
}

/// Blows for a second at `$from`, stops, takes `$to`, and checks the figure.
macro_rules! blown {
    ($name:literal, $new:expr, $from:expr, $to:expr) => {
        for floor in [TAIL_FLOOR, Db::new(-120.0)] {
            const PRESSURE: f64 = 0.8;
            let mut s = $new;
            s.retarget(&$from);
            let mut x: Vec<f64> = alloc::vec![PRESSURE; 48_000];
            s.process(&mut x);
            s.tick(0.0);
            let mut fresh = $new;
            fresh.retarget(&$to);
            let fresh = fresh.tail(half(floor));
            s.retarget(&$to);
            let stated = s.tail(floor);
            assert_counts($name, stated, fresh, PRESSURE, floor, || s.tick(0.0));
        }
    };
}

#[test]
fn a_clarinet_counts_what_an_earlier_reflection_left() {
    let controls = |pole| ClarinetControls {
        reflection: ReflectionPole::new(pole).unwrap(),
        ..ClarinetControls::DEFAULT
    };
    let new = || Clarinet::<f64>::new(LowestPitch::DEFAULT, RATE);
    blown!("clarinet", new(), controls(-0.3), controls(-0.8));
}

#[test]
fn a_flute_counts_what_an_earlier_reflection_left() {
    let controls = |pole| FluteControls {
        reflection: ReflectionPole::new(pole).unwrap(),
        ..FluteControls::DEFAULT
    };
    let new = || Flute::<f64>::new(LowestPitch::DEFAULT, RATE);
    blown!("flute", new(), controls(-0.3), controls(-0.8));
}

#[test]
fn a_brass_counts_what_an_earlier_reflection_left() {
    let controls = |pole| BrassControls {
        reflection: ReflectionPole::new(pole).unwrap(),
        ..BrassControls::DEFAULT
    };
    let highest = HighestPitch::new(Hz::new(1_000.0)).unwrap();
    let new = || Brass::<f64>::new(LowestPitch::DEFAULT, highest, RATE);
    blown!("brass", new(), controls(-0.3), controls(-0.8));
}

#[test]
fn a_double_reed_counts_what_an_earlier_pitch_left() {
    let controls = |f| DoubleReedControls {
        frequency: Hz::new(f),
        ..DoubleReedControls::DEFAULT
    };
    let highest = HighestPitch::new(Hz::new(1_000.0)).unwrap();
    let new = || DoubleReed::<f64>::new(LowestPitch::DEFAULT, highest, RATE);
    blown!("double reed", new(), controls(220.0), controls(440.0));
}
