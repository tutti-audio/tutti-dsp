use alloc::vec::Vec;
use rand_core::{Rng, SeedableRng};
use rand_xoshiro::SplitMix64;
use tutti_units::{Gain, Hz, Real, SampleRate, Samples, Seconds, Unit};

/// How many impulses a second a velvet-noise sequence has, from 1 to 20,000.
///
/// # Examples
///
/// ```
/// use tutti_dsp_reverb::VelvetDensity;
/// use tutti_units::Hz;
///
/// assert!(VelvetDensity::new(Hz::new(2_000.0)).is_some());
/// assert_eq!(VelvetDensity::new(Hz::new(0.5)), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "from 1 to 20000 impulses a second",
    valid = |raw| raw.get() >= 1.0 && raw.get() <= 20_000.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct VelvetDensity(Hz);

impl VelvetDensity {
    /// 2,000 impulses a second, where it sounds like noise and not like clicks (Alary, Politis and
    /// Valimaki).
    pub const DEFAULT: Self = Self(Hz::new(2_000.0));
}

impl Default for VelvetDensity {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// How long a velvet-noise sequence is, above zero and at most one second.
///
/// # Examples
///
/// ```
/// use tutti_dsp_reverb::VelvetLength;
/// use tutti_units::Seconds;
///
/// assert!(VelvetLength::new(Seconds::new(0.05)).is_some());
/// assert_eq!(VelvetLength::new(Seconds::new(1.5)), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "above 0 and at most 1 second",
    valid = |raw| raw.get() > 0.0 && raw.get() <= 1.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct VelvetLength(Seconds);

impl VelvetLength {
    /// 50 ms: 100 impulses at the default density.
    pub const DEFAULT: Self = Self(Seconds::new(0.05));
}

impl Default for VelvetLength {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Why a [`VelvetNoise`] sequence cannot be made.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum VelvetNoiseError {
    /// The density is above the sample rate, so there would be more than one impulse a frame.
    #[error(
        "a density of {density:?} impulses a second is past the rate of {rate:?} frames a second"
    )]
    DensityPastRate {
        /// The density asked for.
        density: VelvetDensity,
        /// The sample rate.
        rate: SampleRate,
    },
}

/// One impulse of a [`VelvetNoise`] sequence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VelvetPulse {
    /// The frame it is on.
    pub position: Samples,
    /// Its sign: [`Gain::UNITY`] or [`Gain::INVERTING`].
    pub sign: Gain,
}

// A sparse sequence of `+1` and `-1` impulses (velvet noise), used as a decorrelation filter. After
// Karjalainen and Jarvelainen, "Reducing Artifacts in Digital Reverberation by Velvet Noise"
// (2007): one impulse in each period
// `Td = fs / density` frames, at the position `round(k Td + r_k (Td - 1))` of the period `k` for a
// uniform `r_k` in `[0, 1)`, with the sign of a fair coin. It is made from a range-checked
// [`VelvetDensity`] and a range-checked [`VelvetLength`].
//
// The positions fall in `[round(k Td), round((k + 1) Td) - 1]`, so they are distinct and rise with
// `k`. A sequence of `length` seconds holds `floor(length * density)` impulses (at least one), so its
// pulse density is the one asked for to within one impulse in the length. A length shorter than
// one period holds one impulse, at `round(r_0 (L - 1))` for the length of `L` frames (frame 0 for
// a length under a frame), so every impulse is inside the length. The stream is a small
// deterministic generator (SplitMix64) seeded by `seed`: one word for the position and one for the sign of each period.
/// "Velvet noise": a sparse run of `+1` and `-1` impulses that sounds like smooth noise.
///
/// It is what [`Decorrelator`](crate::Decorrelator) filters with.
///
/// # Examples
///
/// ```
/// use tutti_dsp_reverb::{VelvetDensity, VelvetLength, VelvetNoise};
/// use tutti_units::{SampleRate, Samples};
///
/// let noise = VelvetNoise::new(
///     VelvetDensity::DEFAULT,
///     VelvetLength::DEFAULT,
///     SampleRate::HZ_48000,
///     7, // the seed
/// )
/// .unwrap();
/// // 2,000 impulses a second for 50 ms, which is 2,400 frames.
/// assert_eq!(noise.pulses().len(), 100);
/// assert_eq!(noise.length(), Samples::new(2_400));
/// ```
///
/// # Where the impulses go
///
/// There is one in each stretch of `rate / density` frames, at a random place, with a random sign.
/// A sequence of `length` seconds holds `floor(length * density)` of them, at least one.
///
/// # Background
///
/// Karjalainen and Jarvelainen, "Reducing Artifacts in Digital Reverberation by Velvet Noise"
/// (2007). The random numbers are SplitMix64, seeded by you.
#[derive(Clone, Debug, PartialEq)]
pub struct VelvetNoise {
    pulses: Vec<VelvetPulse>,
    /// The length in frames, which every position is below.
    length: Samples,
}

impl VelvetNoise {
    /// Creates the sequence that `seed` names, of `length` at `density` and `rate`. It allocates.
    ///
    /// # Errors
    ///
    /// Returns [`VelvetNoiseError::DensityPastRate`] if `density` is above `rate`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::{VelvetDensity, VelvetLength, VelvetNoise, VelvetNoiseError};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let dense = VelvetDensity::new(Hz::new(20_000.0)).unwrap();
    /// let slow = SampleRate::HZ_8000;
    /// let refused = VelvetNoise::new(dense, VelvetLength::DEFAULT, slow, 1).unwrap_err();
    /// assert!(matches!(refused, VelvetNoiseError::DensityPastRate { .. }));
    /// ```
    pub fn new(
        density: VelvetDensity,
        length: VelvetLength,
        rate: SampleRate,
        seed: u64,
    ) -> Result<Self, VelvetNoiseError> {
        let per_second = density.get().get();
        if per_second > rate.get() {
            return Err(VelvetNoiseError::DensityPastRate { density, rate });
        }
        let period = rate.get() / per_second;
        let count = (<f64 as Real>::floor(length.get().get() * per_second) as usize).max(1);
        // A length under one period holds its one impulse all the same, placed within it.
        let span = if length.get().get() * per_second < 1.0 {
            (length.get().get() * rate.get()).max(1.0)
        } else {
            period
        };
        let mut rng = SplitMix64::seed_from_u64(seed);
        let pulses = (0..count)
            .map(|k| {
                let r = <f64 as Real>::from_fraction_bits(rng.next_u64());
                let position = <f64 as Real>::round(k as f64 * period + r * (span - 1.0)) as usize;
                let sign = if rng.next_u64() >> 63 == 0 {
                    Gain::UNITY
                } else {
                    Gain::INVERTING
                };
                VelvetPulse {
                    position: Samples::new(position),
                    sign,
                }
            })
            .collect();
        Ok(Self {
            pulses,
            length: length.get().to_samples_ceil(rate),
        })
    }

    /// Returns the impulses, in order.
    #[must_use]
    pub fn pulses(&self) -> &[VelvetPulse] {
        &self.pulses
    }

    /// Returns the length in frames; every impulse is before it.
    #[must_use]
    pub fn length(&self) -> Samples {
        self.length
    }
}

#[cfg(test)]
mod tests;
