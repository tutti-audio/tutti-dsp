use tutti_units::Unit;

/// How fast a reader moves through a sample: 1 plays it as recorded, 2 an octave up.
///
/// It counts frames of the sample for each output frame. So it is the pitch ratio times the
/// sample's rate over the output's: a 44.1 kHz recording played at its own pitch into a 48 kHz
/// output has a rate of `44100 / 48000`.
///
/// The range is `2^-16..=2^16`, sixteen octaves either way. [`new`](Self::new) returns `None`
/// outside it and for NaN, and so does `TryFrom<f64>`.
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
