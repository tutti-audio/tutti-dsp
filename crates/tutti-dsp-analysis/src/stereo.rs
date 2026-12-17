//! The stereo reading of a block: correlation, balance and mid and side levels in one pass.
//!
//! The correlation is the un-centred coefficient `sum(l r) / sqrt(sum(l l) * sum(r r))`: `+1` for
//! identical channels, `0` for uncorrelated ones and `-1` for inverted ones, which cancel in a mono
//! fold. It is the measurement a mastering engineer reads for mono compatibility. The reading is
//! instantaneous; a meter that smooths it (an attack and a release) runs it through a
//! `tutti-dsp-dynamics` follower.

use tutti_units::{Amplitude, Bipolar, Real};

/// A refusal from [`stereo_reading`]: the two channels have different lengths.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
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

/// Reads one block of stereo audio, `left` and `right` of the same length, in one pass. It keeps
/// no state and allocates nothing, so it is safe on the audio thread.
///
/// The sums run in `f64` whatever the float, so a long block does not lose its low bits to the
/// running total. An empty block, a silent one and one that holds a NaN or an infinity read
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
    if left.len() != right.len() {
        return Err(StereoError {
            left: left.len(),
            right: right.len(),
        });
    }
    if left.is_empty() {
        return Ok(StereoReading::NEUTRAL);
    }
    // Un-centred accumulators over the whole block: no mean is removed, so nothing cancels.
    let (mut ll, mut rr, mut lr, mut mid, mut side) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&l, &r) in left.iter().zip(right) {
        let (l, r): (f64, f64) = (l.into(), r.into());
        ll += l * l;
        rr += r * r;
        lr += l * r;
        let m = (l + r) * 0.5;
        let s = (l - r) * 0.5;
        mid += m * m;
        side += s * s;
    }
    // A NaN or an infinity in a sample reaches every sum, and a square past `f64` is infinite.
    if ![ll, rr, lr, mid, side].iter().all(|v| v.is_finite()) {
        return Ok(StereoReading::NEUTRAL);
    }
    let count = left.len() as f64;
    let level = |sum: f64| Amplitude::clamped(Real::sqrt(sum / count));
    let denominator = Real::sqrt(ll * rr);
    let correlation = if denominator > 0.0 {
        Bipolar::clamped(lr / denominator)
    } else {
        Bipolar::NEUTRAL
    };
    let (left_level, right_level) = (level(ll).get(), level(rr).get());
    let total = left_level + right_level;
    let balance = if total > 0.0 {
        Bipolar::clamped((right_level - left_level) / total)
    } else {
        Bipolar::NEUTRAL
    };
    Ok(StereoReading {
        correlation,
        balance,
        mid: level(mid),
        side: level(side),
    })
}

#[cfg(test)]
mod tests;
