//! The saved form of a compression ratio that may be infinite: a ratio saves as itself, and an
//! infinite ratio (a hard limit) as `None`, since a text format has no infinity.
//!
//! A field takes it with `#[serde(with = "crate::unbounded")]`. A read gives the ratio back as
//! written; whether it is a ratio the processor takes is for its `retarget` to say.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use tutti_units::CompressionRatio;

pub(crate) fn serialize<S: Serializer>(
    ratio: &CompressionRatio,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let finite = (ratio.get() != f64::INFINITY).then_some(*ratio);
    finite.serialize(serializer)
}

pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<CompressionRatio, D::Error> {
    Ok(<Option<CompressionRatio>>::deserialize(deserializer)?
        .unwrap_or(CompressionRatio::new(f64::INFINITY)))
}
