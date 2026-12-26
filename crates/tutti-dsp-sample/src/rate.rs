use tutti_units::Unit;

/// How far a read position moves for each output frame, in frames of the sample: 1 plays the
/// sample as stored and 2 plays it an octave up.
///
/// It is the product of the pitch ratio and of the sample's rate over the output's. The range is
/// `2^-16..=2^16`, sixteen octaves either way: [`new`](Self::new) returns `None` outside it and
/// for NaN, and so does `TryFrom<f64>`.
///
/// # Examples
///
/// ```
/// use tutti_dsp_sample::ReadRate;
///
/// assert_eq!(ReadRate::new(0.5).map(ReadRate::get), Some(0.5));
/// assert_eq!(ReadRate::new(0.0), None);
/// assert_eq!(ReadRate::new(f64::NAN), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(Serde(feature = "serde"))]
#[unit(range(min = 0.0000152587890625, max = 65536.0, neutral = 1.0))]
pub struct ReadRate(f64);

#[cfg(test)]
mod tests;
