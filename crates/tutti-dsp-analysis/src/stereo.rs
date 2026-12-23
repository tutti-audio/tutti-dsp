use tutti_units::{Amplitude, Bipolar, Real};

/// A refusal from [`stereo_reading`] and [`StereoSums::new`]: the two channels have different lengths.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("the left channel has {left} samples and the right {right}")]
#[non_exhaustive]
pub struct StereoError {
    /// The left channel's length.
    pub left: usize,
    /// The right channel's length.
    pub right: usize,
}

/// One stereo reading of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StereoReading {
    /// The inter-channel correlation: `+1` identical channels, `0` uncorrelated, `-1` inverted.
    pub correlation: Bipolar,
    /// Where the energy sits on the left-right axis, `(right - left) / (right + left)` of the RMS
    /// levels: `-1` for a silent right channel, `+1` for a silent left one, `0` for equal levels.
    pub balance: Bipolar,
    /// The RMS level of the mid component `(l + r) / 2`.
    pub mid: Amplitude,
    /// The RMS level of the side component `(l - r) / 2`.
    pub side: Amplitude,
}

impl StereoReading {
    /// The reading of silence, of nothing, and of a block with a NaN or an infinity:
    /// uncorrelated, centred, with no mid and no side.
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

/// The mean products of a stretch of stereo audio, what a [`StereoReading`] is read from: the mean
/// of `l l`, of `r r` and of `l r`, and of the squares of the mid `(l + r) / 2` and the side
/// `(l - r) / 2`.
///
/// They are what to smooth for a meter that moves. A reading is a ratio of them, so smoothing each
/// mean (a one-pole follower for each) and reading the result gives the correlation of the whole
/// recent signal, weighted by its level. Smoothing the readings instead gives the mean of the
/// stretches' correlations, which lets a stretch of near silence count as much as a loud one.
/// Sums over stretches of one length add: their average is the sums of the stretches joined.
///
/// ```
/// use tutti_dsp_analysis::StereoSums;
///
/// // A loud stretch in phase, then a quiet one inverted.
/// let loud = StereoSums::new(&[1.0f64, -1.0], &[1.0, -1.0])?;
/// let quiet = StereoSums::new(&[0.1f64, -0.1], &[-0.1, 0.1])?;
/// let both = StereoSums {
///     left: (loud.left + quiet.left) / 2.0,
///     right: (loud.right + quiet.right) / 2.0,
///     cross: (loud.cross + quiet.cross) / 2.0,
///     mid: (loud.mid + quiet.mid) / 2.0,
///     side: (loud.side + quiet.side) / 2.0,
/// };
/// // The loud stretch carries the reading: the readings' mean would be 0.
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
    /// The sums of one stretch, `left` and `right` of the same length, in one pass. It keeps no
    /// state and allocates nothing. The sums run in `f64` whatever the float, so a long stretch does
    /// not lose its low bits to the running total.
    ///
    /// An empty stretch is all zeros. A stretch with a NaN or an infinity, or whose squares overflow
    /// `f64`, is all NaN, every field alike, so that a follower that ignores a target that is not
    /// finite leaves the stretch out of all five.
    ///
    /// # Errors
    ///
    /// [`StereoError`] when the channels differ in length: nothing is measured, so the shorter is
    /// never read as the whole.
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

    /// The reading of these sums. Silence, and sums that are not all finite, read
    /// [`StereoReading::NEUTRAL`].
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

/// Reads one block of stereo audio, `left` and `right` of the same length, in one pass: the
/// correlation, the balance and the mid and side levels of a [`StereoReading`], which is
/// [`StereoSums::new`] read by [`StereoSums::reading`]. It keeps no state
/// and allocates nothing, so it is safe on the audio thread.
///
/// The correlation is the un-centred coefficient `sum(l r) / sqrt(sum(l l) * sum(r r))`: `+1` for
/// identical channels, `0` for uncorrelated ones and `-1` for inverted ones, which cancel in a mono
/// fold. It is the measurement a mastering engineer reads for mono compatibility. The reading is
/// instantaneous; a meter that smooths it smooths the [`StereoSums`] and reads those.
///
/// An empty block, a silent one and one that holds a NaN or an infinity read
/// [`StereoReading::NEUTRAL`]; a block that overflows `f64` in its squares is such a block. A
/// caller that must tell a silent block from a poisoned one checks for a non-finite sample first.
///
/// ```
/// use tutti_dsp_analysis::stereo_reading;
///
/// let left = [1.0f32, -1.0, 1.0, -1.0];
/// let reading = stereo_reading(&left, &left)?;
/// assert_eq!(reading.correlation.get(), 1.0);
/// assert_eq!(reading.side.get(), 0.0);
/// # Ok::<(), tutti_dsp_analysis::StereoError>(())
/// ```
///
/// # Errors
///
/// [`StereoError`] when the channels differ in length: nothing is measured, so the shorter is
/// never read as the whole.
pub fn stereo_reading<F: Real>(left: &[F], right: &[F]) -> Result<StereoReading, StereoError> {
    StereoSums::new(left, right).map(|sums| sums.reading())
}

#[cfg(test)]
mod tests;
