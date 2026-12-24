//! The drives as units whose number is in decibels, so that code generic over `tutti_units::Unit`
//! holds them, and with the `param` feature as the values of a `tutti_param::Param`. A raw number
//! past the range is the nearest end, a NaN the drive's default, and a checked one is refused.

use tutti_units::{Db, Quantity, Unit};

use crate::{ClipperDrive, HysteresisDrive, TubeDrive};

impl Quantity for ClipperDrive {
    fn get(self) -> f64 {
        ClipperDrive::get(self).get()
    }
}

impl Unit for ClipperDrive {
    fn from_raw(db: f64) -> Self {
        Self::clamped(Db::new(db))
    }

    fn from_raw_checked(db: f64) -> Option<Self> {
        Self::new(Db::new(db))
    }
}

impl Quantity for TubeDrive {
    fn get(self) -> f64 {
        TubeDrive::get(self).get()
    }
}

impl Unit for TubeDrive {
    fn from_raw(db: f64) -> Self {
        Self::clamped(Db::new(db))
    }

    fn from_raw_checked(db: f64) -> Option<Self> {
        Self::new(Db::new(db))
    }
}

impl Quantity for HysteresisDrive {
    fn get(self) -> f64 {
        HysteresisDrive::get(self).get()
    }
}

impl Unit for HysteresisDrive {
    fn from_raw(db: f64) -> Self {
        Self::clamped(Db::new(db))
    }

    fn from_raw_checked(db: f64) -> Option<Self> {
        Self::new(Db::new(db))
    }
}

/// A `Param` of a drive holds its decibels.
#[cfg(feature = "param")]
mod param {
    use tutti_param::{ByUnit, ParamValue};

    use crate::{ClipperDrive, HysteresisDrive, TubeDrive};

    impl ParamValue for ClipperDrive {
        type Encoding = ByUnit;
    }

    impl ParamValue for TubeDrive {
        type Encoding = ByUnit;
    }

    impl ParamValue for HysteresisDrive {
        type Encoding = ByUnit;
    }
}

#[cfg(test)]
mod tests;
