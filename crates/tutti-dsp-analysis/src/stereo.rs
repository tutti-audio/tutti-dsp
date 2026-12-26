use tutti_units::{Amplitude, Bipolar, Real};

/// The two channels have different lengths.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("the left channel has {left} samples and the right {right}")]
#[non_exhaustive]
pub struct StereoError {
    /// The left channel's length.
    pub left: usize,
    /// The right channel's length.
    pub right: usize,
}

/// How the left and right channels of a block relate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StereoReading {
    /// How alike the channels are: 1 for identical, 0 for unrelated, -1 for one the inverse of the
    /// other.
    ///
    /// A value near -1 means that they cancel when mixed to mono.
    pub correlation: Bipolar,
    /// Which side is louder, from -1 (all left) to 1 (all right), with 0 for equal levels.
    ///
    /// It is `(right - left) / (right + left)` of the two RMS levels.
    pub balance: Bipolar,
    /// The RMS level of the *mid* signal `(l + r) / 2`, what both channels share.
    pub mid: Amplitude,
    /// The RMS level of the *side* signal `(l - r) / 2`, how they differ.
    pub side: Amplitude,
}

impl StereoReading {
    /// The reading of silence, of an empty block and of a block with a NaN or an infinity: all
    /// zeros.
    pub const NEUTRAL: Self = Self {
        correlation: Bipolar::NEUTRAL,
        balance: Bipolar::NEUTRAL,
        mid: Amplitude::SILENT,
        side: Amplitude::SILENT,
    };
}

impl Default for StereoReading {
    fn default() -> Self {
        Self::NEUTRAL
    }
}

/// The averages a [`StereoReading`] is worked out from, to build a meter that moves smoothly.
///
/// To smooth a meter, smooth each of these five numbers over time and then call
/// [`reading`](Self::reading). Smoothing the readings instead would give a nearly silent moment as
/// much weight as a loud one.
///
/// Sums of blocks of equal length can be averaged, which gives the sums of the blocks joined.
///
/// # Examples
///
/// A loud block in phase followed by a quiet one inverted. The loud one decides the reading:
///
/// ```
/// use tutti_dsp_analysis::StereoSums;
///
/// let loud = StereoSums::new(&[1.0f64, -1.0], &[1.0, -1.0])?;
/// let quiet = StereoSums::new(&[0.1f64, -0.1], &[-0.1, 0.1])?;
/// let both = StereoSums {
///     left: (loud.left + quiet.left) / 2.0,
///     right: (loud.right + quiet.right) / 2.0,
///     cross: (loud.cross + quiet.cross) / 2.0,
///     mid: (loud.mid + quiet.mid) / 2.0,
///     side: (loud.side + quiet.side) / 2.0,
/// };
/// // The mean of the two readings would be 0.
/// assert!(both.reading().correlation.get() > 0.9);
/// # Ok::<(), tutti_dsp_analysis::StereoError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StereoSums {
    /// The mean of `l l`, in full scale squared.
    pub left: f64,
    /// The mean of `r r`.
    pub right: f64,
    /// The mean of `l r`, which is negative for inverted channels.
    pub cross: f64,
    /// The mean of the square of `(l + r) / 2`.
    pub mid: f64,
    /// The mean of the square of `(l - r) / 2`.
    pub side: f64,
}

impl StereoSums {
    /// Returns the averages of one block of stereo audio.
    ///
    /// An empty block gives all zeros. A block with a NaN or an infinity, or whose squares overflow
    /// `f64`, gives NaN in all five, so that a smoother which skips values that are not finite
    /// skips the whole block.
    ///
    /// It keeps no state and does not allocate. The sums run in `f64`.
    ///
    /// # Errors
    ///
    /// Returns [`StereoError`] if the channels differ in length. Nothing is measured then.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_analysis::StereoSums;
    ///
    /// // Only the left channel sounds.
    /// let sums = StereoSums::new(&[0.5f32, -0.5], &[0.0, 0.0])?;
    /// assert_eq!((sums.left, sums.right), (0.25, 0.0));
    /// assert_eq!(sums.reading().balance.get(), -1.0);
    /// assert!(StereoSums::new(&[0.0f32; 2], &[0.0; 3]).is_err());
    /// # Ok::<(), tutti_dsp_analysis::StereoError>(())
    /// ```
    pub fn new<F: Real>(left: &[F], right: &[F]) -> Result<Self, StereoError> {
        if left.len() != right.len() {
            return Err(StereoError {
                left: left.len(),
                right: right.len(),
            });
        }
        if left.is_empty() {
            return Ok(Self::default());
        }
        // Un-centred accumulators over the whole stretch: no mean is removed, so nothing cancels.
        let mut sums = Self::default();
        for (&l, &r) in left.iter().zip(right) {
            let (l, r): (f64, f64) = (l.into(), r.into());
            sums.left += l * l;
            sums.right += r * r;
            sums.cross += l * r;
            let m = (l + r) * 0.5;
            let s = (l - r) * 0.5;
            sums.mid += m * m;
            sums.side += s * s;
        }
        // A NaN or an infinity in a sample reaches every sum, and a square past `f64` is infinite.
        if !sums.is_finite() {
            let nan = f64::NAN;
            return Ok(Self {
                left: nan,
                right: nan,
                cross: nan,
                mid: nan,
                side: nan,
            });
        }
        let count = left.len() as f64;
        Ok(Self {
            left: sums.left / count,
            right: sums.right / count,
            cross: sums.cross / count,
            mid: sums.mid / count,
            side: sums.side / count,
        })
    }

    fn is_finite(&self) -> bool {
        [self.left, self.right, self.cross, self.mid, self.side]
            .iter()
            .all(|v| v.is_finite())
    }

    /// Returns the reading of these averages.
    ///
    /// Silence, and averages that are not finite, read [`StereoReading::NEUTRAL`].
    ///
    /// See [`StereoSums`](Self#examples) for an example.
    #[must_use]
    pub fn reading(&self) -> StereoReading {
        if !self.is_finite() {
            return StereoReading::NEUTRAL;
        }
        let level = |square: f64| Amplitude::clamped(Real::sqrt(square));
        let denominator = Real::sqrt(self.left * self.right);
        let correlation = if denominator > 0.0 {
            Bipolar::clamped(self.cross / denominator)
        } else {
            Bipolar::NEUTRAL
        };
        let (left, right) = (level(self.left).get(), level(self.right).get());
        let total = left + right;
        let balance = if total > 0.0 {
            Bipolar::clamped((right - left) / total)
        } else {
            Bipolar::NEUTRAL
        };
        StereoReading {
            correlation,
            balance,
            mid: level(self.mid),
            side: level(self.side),
        }
    }
}

/// Measures one block of stereo audio: how alike, how balanced and how wide the channels are.
///
/// It is [`StereoSums::new`] followed by [`StereoSums::reading`]. It does not allocate, so it may
/// run on the audio thread. For a smooth meter, see [`StereoSums`].
///
/// The correlation is `sum(l r) / sqrt(sum(l l) * sum(r r))`, with no mean removed. It is what a
/// mastering engineer reads to check that a mix survives in mono.
///
/// An empty or silent block, or one with a NaN or an infinity, reads [`StereoReading::NEUTRAL`]. To
/// tell these apart, check for finite samples first.
///
/// # Errors
///
/// Returns [`StereoError`] if the channels differ in length. Nothing is measured then.
///
/// # Examples
///
/// The same signal on both sides, and then inverted on one:
///
/// ```
/// use tutti_dsp_analysis::stereo_reading;
///
/// let left = [1.0f32, -1.0, 1.0, -1.0];
/// let same = stereo_reading(&left, &left)?;
/// assert_eq!((same.correlation.get(), same.side.get()), (1.0, 0.0));
///
/// let right = [-1.0f32, 1.0, -1.0, 1.0];
/// let inverted = stereo_reading(&left, &right)?;
/// assert_eq!((inverted.correlation.get(), inverted.mid.get()), (-1.0, 0.0));
/// # Ok::<(), tutti_dsp_analysis::StereoError>(())
/// ```
pub fn stereo_reading<F: Real>(left: &[F], right: &[F]) -> Result<StereoReading, StereoError> {
    StereoSums::new(left, right).map(|sums| sums.reading())
}

#[cfg(test)]
mod tests;
