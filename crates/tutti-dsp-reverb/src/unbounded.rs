//! The saved form of a decay time that may be infinite: a time saves as itself, and an infinite
//! time as `None`, since a text format has no infinity.
//!
//! A field takes it with `#[serde(with = "crate::unbounded")]`. A read gives the time back as
//! written; whether it is a decay a reverb takes is for the reverb's `retarget` to say.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use tutti_units::Seconds;

pub(crate) fn serialize<S: Serializer>(time: &Seconds, serializer: S) -> Result<S::Ok, S::Error> {
    let finite = (time.get() != f64::INFINITY).then_some(*time);
    finite.serialize(serializer)
}

pub(crate) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Seconds, D::Error> {
    Ok(<Option<Seconds>>::deserialize(deserializer)?.unwrap_or(Seconds::new(f64::INFINITY)))
}
