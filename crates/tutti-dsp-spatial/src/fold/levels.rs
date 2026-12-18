//! [`FoldLevels`]: the gains a fold applies where a speaker the destination lacks folds elsewhere.

use tutti_units::Amplitude;

/// The gains a fold applies where a speaker the destination lacks folds into the nearest ones.
///
/// An [`Amplitude`] is a finite gain that is not negative, so a level that is not a gain cannot be
/// written. The defaults are the ITU-R BS.775-2 downmix coefficients (Annex 4, Table 2): in the stereo downmix
/// `L' = L + 0.7071 C + 0.7071 LS`, and in the mono downmix `C' = 0.7071 L + 0.7071 R + C + 0.5 LS + 0.5 RS`,
/// where 0.7071 is -3 dB (`1/√2`, the half power), with no LFE. The recommendation has no overhead
/// speakers; this crate folds them at -3 dB into the layer below. A deliverable that states its own (-4.5 or -6 dB, the LFE in)
/// builds the fold with [`Fold::with_levels`](super::Fold::with_levels).
///
/// # Examples
///
/// ```
/// use tutti_buffers::{ChannelIndex, ChannelMap, SoundSystem};
/// use tutti_dsp_spatial::{Fold, FoldLevels};
/// use tutti_units::Amplitude;
///
/// let levels = FoldLevels {
///     centre: Amplitude::new(0.5).unwrap(),
///     ..FoldLevels::default()
/// };
/// let fold = Fold::<f64>::with_levels(
///     &ChannelMap::from(SoundSystem::Surround51),
///     &ChannelMap::STEREO,
///     levels,
/// )
/// .unwrap();
/// // The left output takes the centre (channel 2) at 0.5.
/// let ch = |n| ChannelIndex::new(n).unwrap();
/// assert_eq!(fold.contributions(ch(0)).unwrap().nth(1), Some((ch(2), 0.5)));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FoldLevels {
    /// The front centre (and the centre pair) folded into the front pair, or a missing front speaker
    /// into its neighbour.
    pub centre: Amplitude,
    /// A side or rear speaker the destination lacks, folded into the speakers it has. A pure
    /// reposition (5.1 to quad) stays at unity.
    pub surround: Amplitude,
    /// An overhead speaker the destination lacks, folded into the layer below.
    pub height: Amplitude,
    /// `None` omits the LFE where the destination has none. `Some(g)` feeds it to the front left and
    /// right at `g`, or to the one channel of a mono destination at `g`.
    pub lfe: Option<Amplitude>,
}

/// -3 dB, `1/√2`.
const MINUS_3_DB: Amplitude = Amplitude::new(core::f64::consts::FRAC_1_SQRT_2).unwrap();

impl FoldLevels {
    /// ITU-R BS.775: -3 dB (`1/√2`) for the centre, the surrounds and the heights, and no LFE.
    pub const DEFAULT: Self = Self {
        centre: MINUS_3_DB,
        surround: MINUS_3_DB,
        height: MINUS_3_DB,
        lfe: None,
    };
}

impl Default for FoldLevels {
    fn default() -> Self {
        Self::DEFAULT
    }
}
