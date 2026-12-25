use super::*;
use crate::testing::PLAIN_KARPLUS;
use crate::{
    HammerControls, HighestPitch, KarplusStrong, KarplusStrongControls, LowestPitch, StrikeSpeed,
    StringCount, StruckControls, StruckString,
};
use alloc::{vec, vec::Vec};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Hz, SampleRate};

/// `Inharmonicity` keeps the range-checked shape: `new` refuses a value outside `[0, 0.05]` and
/// one that is not finite, and never clamps.
#[test]
fn an_inharmonicity_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: Inharmonicity::new,
        get: Inharmonicity::get,
        valid: &[0.0, 1e-4, 4e-3, 0.05],
        invalid: &[
            -1e-9,
            0.050_000_1,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
    });
}

/// Each section's state, alone, makes the cascade not at rest, and a cascade bypassed with sound in it
/// keeps it until a reset.
#[test]
fn any_one_section_with_sound_in_it_is_not_at_rest() {
    let mut cascade = Dispersion::<f32>::new();
    assert!(cascade.is_at_rest());
    cascade.retarget(Some(0.5));
    for k in 0..SECTIONS {
        let mut one = cascade.clone();
        one.section.tick(&mut one.states[k], 1.0);
        assert!(!one.is_at_rest(), "section {k}");
        one.retarget(None);
        assert!(!one.is_at_rest(), "section {k}, bypassed");
        one.reset();
        assert!(one.is_at_rest(), "section {k}, reset");
    }
}

#[cfg(feature = "param")]
#[test]
fn an_inharmonicity_is_a_param_value_with_its_own_range() {
    use tutti_param::{Param, ParamValue};

    let b = |v| Inharmonicity::new(v).unwrap();
    let control = Param::new(b(3.8e-4));
    let reader = control.clone();
    control.store(b(2e-3));
    assert_eq!(reader.load(), b(2e-3));
    assert_eq!(Inharmonicity::checked_from_cell(0.06), None);
    assert_eq!(Inharmonicity::checked_from_cell(-1e-9), None);
    assert_eq!(Inharmonicity::checked_from_cell(f64::NAN), None);
    assert_eq!(Inharmonicity::from_cell(1.0).to_cell(), 0.05);
}

/// A struck note of `first`, rung for a while, then silenced and given `second`; its next strike.
fn struck_after(first: f64, second: f64) -> Vec<f64> {
    let highest = HighestPitch::new(Hz::new(500.0)).unwrap();
    let mut note = StruckString::<f64>::new(
        LowestPitch::DEFAULT,
        highest,
        StringCount::Three,
        SampleRate::HZ_48000,
    );
    let controls = |b| StruckControls {
        inharmonicity: Inharmonicity::new(b).unwrap(),
        ..StruckControls::DEFAULT
    };
    let speed = StrikeSpeed::new(2.0).unwrap();
    let mut block = vec![0.0; 1_000];
    note.retarget(&controls(first));
    note.strike(&HammerControls::DEFAULT, speed);
    note.process(&mut block);
    note.reset();
    assert!(note.is_at_rest());
    note.retarget(&controls(second));
    note.strike(&HammerControls::DEFAULT, speed);
    note.process(&mut block);
    block
}

/// The blocks of a struck note whose controls are given again before each block, or only once.
fn struck_in_blocks(again: bool) -> Vec<f64> {
    let highest = HighestPitch::new(Hz::new(500.0)).unwrap();
    let mut note = StruckString::<f64>::new(
        LowestPitch::DEFAULT,
        highest,
        StringCount::Three,
        SampleRate::HZ_48000,
    );
    note.retarget(&StruckControls::DEFAULT);
    note.strike(&HammerControls::DEFAULT, StrikeSpeed::new(2.0).unwrap());
    let mut out = vec![0.0; 1_280];
    for block in out.chunks_mut(64) {
        if again {
            note.retarget(&StruckControls::DEFAULT);
        }
        note.process(block);
    }
    out
}

/// A plucked string of `first`, rung for a while, then silenced and given `second`; its next pluck.
fn plucked_after(first: f64, second: f64) -> Vec<f64> {
    let mut string = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    let controls = |b| KarplusStrongControls {
        inharmonicity: Inharmonicity::new(b).unwrap(),
        ..PLAIN_KARPLUS
    };
    let pluck = || {
        let mut block = vec![0.0; 1_000];
        block[0] = 1.0;
        block
    };
    string.retarget(&controls(first));
    string.process(&mut pluck());
    string.reset();
    assert!(string.is_at_rest());
    string.retarget(&controls(second));
    let mut block = pluck();
    string.process(&mut block);
    block
}

/// The blocks of a stiff plucked string whose controls are given again before each block, or only
/// once.
fn plucked_in_blocks(again: bool) -> Vec<f64> {
    let mut string = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    let controls = KarplusStrongControls {
        inharmonicity: Inharmonicity::new(2e-3).unwrap(),
        ..PLAIN_KARPLUS
    };
    string.retarget(&controls);
    let mut out = vec![0.0; 1_280];
    out[0] = 1.0;
    for block in out.chunks_mut(64) {
        if again {
            string.retarget(&controls);
        }
        string.process(block);
    }
    out
}

#[test]
fn an_unchanged_stiffness_given_at_every_block_changes_nothing() {
    let once = struck_in_blocks(false);
    assert!(once.iter().any(|y| y.abs() > 0.1));
    assert_eq!(struck_in_blocks(true), once);
    let once = plucked_in_blocks(false);
    assert!(once[256..].iter().any(|y| y.abs() > 1e-3));
    assert_eq!(plucked_in_blocks(true), once);
}

#[test]
fn a_string_at_rest_takes_a_new_stiffness_as_one_built_with_it() {
    for (first, second) in [(3.8e-4, 2e-3), (2e-3, 0.0), (0.0, 3.8e-4)] {
        for ring in [struck_after, plucked_after] {
            let changed = ring(first, second);
            assert_eq!(changed, ring(second, second), "{first} to {second}");
            assert_ne!(changed, ring(first, first), "{first} to {second}");
        }
    }
}
