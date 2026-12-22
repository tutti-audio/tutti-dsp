use super::*;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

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
