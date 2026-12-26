use tutti_units::Amplitude;

/// How loud a speaker is when a [`Fold`](super::Fold) moves it to other speakers.
///
/// The default is ITU-R BS.775: -3 dB (a gain of `1/√2`) and no LFE. A delivery format that asks
/// for other levels, such as -6 dB, builds its fold with
/// [`Fold::with_levels`](super::Fold::with_levels).
///
/// # Examples
///
/// A quieter centre in a 5.1 downmix:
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
/// let surround = ChannelMap::from(SoundSystem::Surround51);
/// let fold = Fold::<f64>::with_levels(&surround, &ChannelMap::STEREO, levels).unwrap();
///
/// // The left output takes the centre (channel 2) at 0.5.
/// let channel = |n| ChannelIndex::new(n).unwrap();
/// assert_eq!(fold.contributions(channel(0)).unwrap().nth(1), Some((channel(2), 0.5)));
/// ```
///
/// # Background
///
/// The defaults are the downmix coefficients of ITU-R BS.775-2 (Annex 4, Table 2). Stereo is
/// `L' = L + 0.7071 C + 0.7071 LS`. Mono is `C' = 0.7071 L + 0.7071 R + C + 0.5 LS + 0.5 RS`, with
/// no LFE. The recommendation has no overhead speakers; this crate folds them at -3 dB into the
/// layer below.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FoldLevels {
    /// The level of the centre (and the centre pair) in the front pair, or of a missing front
    /// speaker in its neighbour.
    pub centre: Amplitude,
    /// The level of a side or rear speaker in the speakers the destination has.
    ///
    /// A pure move, as in 5.1 to quad, stays at 1.
    pub surround: Amplitude,
    /// The level of an overhead speaker in the layer below.
    pub height: Amplitude,
    /// The level of the LFE (subwoofer channel) in the front pair, or `None` to leave it out.
    ///
    /// A mono destination takes it in its one channel. A destination with its own LFE ignores this.
    pub lfe: Option<Amplitude>,
}

/// -3 dB, `1/√2`.
const MINUS_3_DB: Amplitude = Amplitude::new(core::f64::consts::FRAC_1_SQRT_2).unwrap();

impl FoldLevels {
    /// The ITU-R BS.775 levels: -3 dB for the centre, surrounds and heights, and no LFE.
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
