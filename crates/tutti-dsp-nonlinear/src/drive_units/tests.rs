use super::*;

/// A drive's number as a unit is its decibels: a raw number past either end is that end, a NaN is
/// the default, and a checked one the range refuses is refused.
#[test]
fn a_drive_is_a_unit_in_decibels_over_its_own_range() {
    fn check<U: Unit + core::fmt::Debug>(low: f64, default: f64, high: f64) {
        for db in [low, default, high] {
            assert_eq!(U::from_raw_checked(db).map(Quantity::get), Some(db));
            assert_eq!(U::from_raw(db).get(), db);
        }
        assert_eq!(U::from_raw_checked(low - 0.5), None);
        assert_eq!(U::from_raw_checked(high + 0.5), None);
        assert_eq!(U::from_raw_checked(f64::NAN), None);
        assert_eq!(U::from_raw(low - 0.5).get(), low);
        assert_eq!(U::from_raw(high + 0.5).get(), high);
        assert_eq!(U::from_raw(f64::NAN).get(), default);
    }

    check::<ClipperDrive>(-60.0, 12.0, 60.0);
    check::<TubeDrive>(-60.0, 6.0, 30.0);
    check::<HysteresisDrive>(-24.0, 12.0, 18.0);
}

/// A `Param` of a drive: a clone reads what was stored, as decibels in the cell.
#[cfg(feature = "param")]
#[test]
fn a_drive_is_a_param_value() {
    use tutti_param::{Param, ParamValue};

    fn check<P: ParamValue + Unit + core::fmt::Debug>(start: f64, next: f64, past: f64) {
        let control = Param::new(P::from_raw(start));
        let reader = control.clone();
        control.store(P::from_raw(next));
        assert_eq!(reader.load(), P::from_raw(next));
        assert_eq!(ParamValue::to_cell(P::from_raw(next)), next);
        assert_eq!(<P as ParamValue>::checked_from_cell(past), None);
        assert_eq!(<P as ParamValue>::from_cell(past), P::from_raw(past));
    }

    check::<ClipperDrive>(0.0, -12.0, 61.0);
    check::<TubeDrive>(0.0, -12.0, 31.0);
    check::<HysteresisDrive>(0.0, -12.0, 19.0);
}
