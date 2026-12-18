//! The helper the tests of this crate share that names no type of another crate.

use tutti_units::Db;

use crate::Stopband;

/// The stopband of `db` decibels, which the test knows is inside the range.
pub(crate) fn stopband(db: f64) -> Stopband {
    Stopband::new(Db::new(db)).unwrap()
}
