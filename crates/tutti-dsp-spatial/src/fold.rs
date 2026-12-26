use alloc::boxed::Box;
use alloc::vec::Vec;

use tutti_buffers::{
    AmbisonicNormalization, Block, BlockMismatch, ChannelCount, ChannelIndex, ChannelMap, Float,
    Speaker,
};
use tutti_units::Amplitude;

mod ambisonic;
mod levels;

pub use levels::FoldLevels;

/// Which side of a fold a [`FoldError`] is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FoldEnd {
    /// The layout being read: the fold's input.
    From,
    /// The layout being written: the fold's output.
    To,
}

/// The error for two channel layouts that cannot be folded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum FoldError {
    /// One side has no channel.
    #[error("the {end:?} has no channel")]
    NoChannels {
        /// Which side.
        end: FoldEnd,
    },
    /// A source channel has no place in the destination, and no rule folds it elsewhere.
    #[error("source channel {} ({speaker:?}) has no place in the destination", channel.get())]
    Unplaced {
        /// The source channel.
        channel: ChannelIndex,
        /// The speaker it feeds.
        speaker: Speaker,
    },
    /// A channel is [`Unknown`](Speaker::Unknown) and the two layouts differ.
    ///
    /// Nothing says where such a channel goes.
    #[error("{end:?} channel {} has an unknown position", channel.get())]
    UnknownSpeaker {
        /// Which side has it.
        end: FoldEnd,
        /// Its channel number.
        channel: ChannelIndex,
    },
    /// Speakers on one side and ambisonics on the other.
    ///
    /// Ambisonic channels are not speaker signals. Going either way needs an encoder or a decoder,
    /// such as [`AmbisonicDecoder`](crate::AmbisonicDecoder).
    #[error(
        "speakers and an ambisonic set fold into each other only through an ambisonic encoder or decoder"
    )]
    AmbisonicMismatch,
    /// A conversion from or to a 2D ambisonic scaling.
    ///
    /// [`Sn2d`](AmbisonicNormalization::Sn2d) and [`N2d`](AmbisonicNormalization::N2d) scale only
    /// the horizontal harmonics, while a set holds every channel of its order. So there is no gain
    /// for the rest, and such a scaling converts only to itself.
    #[error("no conversion between the {input:?} and {output:?} normalizations is defined")]
    PlanarNormalization {
        /// The source scaling.
        input: AmbisonicNormalization,
        /// The destination scaling.
        output: AmbisonicNormalization,
    },
    /// Channels with no speaker meet a side of another width.
    ///
    /// Such channels can only be relabelled one to one between equal widths. To route channels by
    /// number, use [`Fold::from_routes`].
    #[error(
        "cannot fold {input:?} into {output:?}: unassigned channels only relabel at equal width"
    )]
    Unassigned {
        /// The source width.
        input: ChannelCount,
        /// The destination width.
        output: ChannelCount,
    },
    /// A route names a channel its side does not have.
    #[error("channel {} is not in a {width:?} {end:?}", channel.get())]
    NoSuchChannel {
        /// The channel named.
        channel: ChannelIndex,
        /// The width of that side.
        width: ChannelCount,
        /// Which side.
        end: FoldEnd,
    },
    /// A route's gain is NaN or infinite.
    #[error("the gain of route {route} is not finite")]
    NotFinite {
        /// The position of the route in the list given.
        route: usize,
    },
    /// [`Fold::then`] was given a fold that reads another width than the first one writes.
    #[error("a fold of {written:?} channels out cannot be followed by one of {read:?} in")]
    NotChained {
        /// The channels the first fold writes.
        written: ChannelCount,
        /// The channels the second fold reads.
        read: ChannelCount,
    },
}

/// One connection of a [`Fold`]: an output channel receives an input channel at a gain.
///
/// See [`Fold::from_routes`] for an example.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Route {
    /// The source channel.
    pub input: ChannelIndex,
    /// The destination channel.
    pub output: ChannelIndex,
    /// The gain the source channel is multiplied by.
    pub gain: f64,
}

/// The rows of a fold in `f64`: row `j` is destination channel `j`'s `(source channel, gain)`
/// pairs.
type Rows = Vec<Vec<(usize, f64)>>;

/// Turns a signal in one channel layout into another, such as 5.1 into stereo.
///
/// A *downmix* plays many speakers on fewer, and an *upmix* goes the other way. Build a fold once
/// from the two layouts, then run it on each block of audio. Each output channel is a weighted sum
/// of input channels. It also converts one ambisonic format into another.
///
/// Channels are matched by the *speaker* each one feeds, never by the number of channels alone. See
/// [`ChannelMap::default_for`] for what a bare width is taken to mean.
///
/// # Examples
///
/// 5.1 to stereo. The centre is heard on both sides at -3 dB (a gain of `1/√2`):
///
/// ```
/// use tutti_buffers::{Block, ChannelMap, Planes, PlanesMut, SoundSystem};
/// use tutti_dsp_spatial::Fold;
///
/// let surround = ChannelMap::from(SoundSystem::Surround51);
/// let fold = Fold::<f64>::between(&surround, &ChannelMap::STEREO).unwrap();
///
/// let input = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]; // one frame of six channels
/// let mut output = [0.0; 2];
/// let mut block = Block::new(
///     Planes::new(&input, fold.inputs()).unwrap(),
///     PlanesMut::new(&mut output, fold.outputs()).unwrap(),
/// )
/// .unwrap();
/// fold.process(&mut block).unwrap();
/// assert_eq!(output, [core::f64::consts::FRAC_1_SQRT_2; 2]);
/// ```
///
/// The output can be louder than full scale, because the sums are **not** normalised. All six
/// channels of 5.1 at full scale give `1 + 2/√2 = 2.414` per side, so leave headroom yourself.
///
/// # Where each speaker goes
///
/// - The same layout on both sides is copied bit for bit.
/// - The same speakers in another order are only reordered, at gain 1.
/// - A speaker that both layouts have goes straight across at gain 1.
/// - A speaker the destination lacks goes to the nearest ones it has, at -3 dB ([`FoldLevels`]).
/// - A lone centre channel (a mono source) goes to the centre, or else to front left and right, at
///   gain 1.
/// - A speaker the destination has and nothing feeds stays silent.
///
/// A missing speaker is placed by a fixed table. The centre goes to front left and right. A side or
/// rear speaker goes to its counterpart (side for rear, rear for side), or else to the front
/// speaker on its side. A top-back speaker tries the back, then the side surround, then the front.
///
/// The top-front centre and the left and right of centre pair go to the centre if there is one,
/// else the front pair. Other overhead speakers go to the front speaker on their side.
///
/// The *LFE* (the subwoofer channel) is left out, unless the destination has one or
/// [`FoldLevels::lfe`] sends it to the front pair.
///
/// A side or rear speaker whose counterpart the source lacks and the destination has is simply
/// moved there at gain 1. So 5.1 to quad keeps its surrounds at full level.
///
/// For a stereo destination this is the downmix of ITU-R BS.775, which covers only 5.1 to stereo.
/// For any other destination, the choice of nearest speaker is a convention of this crate.
///
/// # Folding to mono
///
/// A destination with one channel is a mono mix, whatever its speaker is called:
///
/// - A one-channel source is copied.
/// - Front left and right alone are averaged, `(L + R) / 2`.
/// - Anything else is the stereo fold, summed and turned down by 3 dB.
///
/// The last two rules differ: `[0.1, 0.2]` gives `0.15`, and `[0.1, 0.2, 0.0]` gives `0.212`. The
/// gains show it:
///
/// ```
/// use tutti_buffers::{ChannelCount, ChannelIndex, ChannelMap, Speaker, SpeakerArrangement};
/// use tutti_dsp_spatial::Fold;
///
/// let gains = |from: &[Speaker]| {
///     let from = ChannelMap::Speakers(SpeakerArrangement::new(from.to_vec()).unwrap());
///     let fold = Fold::<f64>::between(&from, &ChannelMap::MONO).unwrap();
///     let mono = fold.contributions(ChannelIndex::new(0).unwrap()).unwrap();
///     mono.map(|(_, gain)| gain).collect::<Vec<_>>()
/// };
/// use Speaker::{FrontCenter, FrontLeft, FrontRight};
/// assert_eq!(gains(&[FrontLeft, FrontRight]), [0.5, 0.5]);
/// assert_eq!(gains(&[FrontLeft, FrontRight, FrontCenter]).len(), 3);
/// assert!((gains(&[FrontLeft, FrontRight, FrontCenter])[0] - 0.5f64.sqrt()).abs() < 1e-12);
/// ```
///
/// # Channels without a speaker
///
/// A [`Discrete`](ChannelMap::Discrete) layout, or a speaker named
/// [`Unassigned`](Speaker::Unassigned), never goes through the rules above. At the same width,
/// channel `i` goes to channel `i`. At another width it is [`FoldError::Unassigned`]. Use
/// [`from_routes`](Self::from_routes) to route by number.
///
/// # Ambisonics
///
/// One ambisonic format converts into another harmonic by harmonic. A channel is one spherical
/// harmonic, named by its ACN number `n = l² + l + m` (degree `l`, `m` in `-l..=l`). A format lists
/// the harmonics it stores, in channel order
/// ([`AmbisonicFormat::components`](tutti_buffers::AmbisonicFormat::components)).
///
/// Each output channel reads the channel with the same harmonic, rescaled. It is silent if the
/// source has none, and a harmonic the destination does not store is dropped. This covers a higher
/// or lower order, and the mixed-order Furse-Malham formats
/// ([`AmbisonicFormat::fuma_mixed`](tutti_buffers::AmbisonicFormat::fuma_mixed)). Those store only
/// the two horizontal harmonics (`|m| = l`) above their vertical order.
///
/// The scalings ([`AmbisonicNormalization`]) are SN3D, N3D (SN3D times `√(2l+1)`), MaxN (each
/// harmonic peaks at one) and FuMa (MaxN with W at -3 dB). A 2D scaling converts only to itself.
///
/// # Errors and bad input
///
/// A channel with no place is an error, never a silent drop. A NaN or an infinity stays in its own
/// frame, in the output channels its input feeds.
///
/// # Saving
///
/// With the `serde` feature a fold saves as its two widths and its routes, as `f64`. It is read
/// back through [`from_routes`](Self::from_routes), which refuses a bad channel, a gain that is not
/// finite or a width of no channels.
#[derive(Debug, Clone, PartialEq)]
pub struct Fold<F: Float> {
    src: ChannelCount,
    /// One row per destination channel, its pairs in ascending source channel, one per source.
    rows: Box<[Row<F>]>,
}

/// The `(source channel, gain)` pairs of one destination channel.
type Row<F> = Box<[(u16, F)]>;

/// The gains a fold applies where a speaker folds.
#[derive(Clone, Copy)]
struct Gains {
    centre: f64,
    surround: f64,
    height: f64,
    lfe: Option<f64>,
}

impl Gains {
    fn from_levels(levels: &FoldLevels) -> Self {
        let level = |a: Amplitude| a.get();
        Self {
            centre: level(levels.centre),
            surround: level(levels.surround),
            height: level(levels.height),
            lfe: levels.lfe.map(level),
        }
    }

    /// The gain a missing speaker folds at: by the class it belongs to.
    fn missing_gain(&self, missing: Speaker) -> f64 {
        use Speaker::*;
        if is_overhead(missing) {
            self.height
        } else if matches!(
            missing,
            FrontCenter | FrontLeftOfCenter | FrontRightOfCenter
        ) {
            self.centre
        } else {
            self.surround
        }
    }
}

/// Where a speaker the destination lacks folds, in order of preference: the first list whose
/// speakers the destination all has. Every entry is at the level of its class except a pure
/// reposition (see [`Fold`]); the stereo destination uses only the front pair, which is the ITU-R
/// BS.775 downmix.
const fn fallbacks(missing: Speaker) -> &'static [&'static [Speaker]] {
    use Speaker::*;
    match missing {
        FrontCenter | TopCenter => &[&[FrontLeft, FrontRight]],
        TopFrontCenter => &[&[FrontCenter], &[FrontLeft, FrontRight]],
        FrontLeftOfCenter => &[&[FrontCenter], &[FrontLeft]],
        FrontRightOfCenter => &[&[FrontCenter], &[FrontRight]],
        FrontLeftWide | TopFrontLeft => &[&[FrontLeft]],
        FrontRightWide | TopFrontRight => &[&[FrontRight]],
        TopSideLeft => &[&[SideLeft], &[FrontLeft]],
        TopSideRight => &[&[SideRight], &[FrontRight]],
        TopBackLeft => &[&[BackLeft], &[SideLeft], &[FrontLeft]],
        TopBackRight => &[&[BackRight], &[SideRight], &[FrontRight]],
        TopBackCenter => &[
            &[BackCenter],
            &[BackLeft, BackRight],
            &[SideLeft, SideRight],
            &[FrontLeft, FrontRight],
        ],
        SideLeft => &[&[BackLeft], &[FrontLeft]],
        SideRight => &[&[BackRight], &[FrontRight]],
        BackLeft => &[&[SideLeft], &[FrontLeft]],
        BackRight => &[&[SideRight], &[FrontRight]],
        BackCenter => &[
            &[BackLeft, BackRight],
            &[SideLeft, SideRight],
            &[FrontLeft, FrontRight],
        ],
        FrontLeft | FrontRight | LowFrequency | LowFrequency2 | Unknown(_) | Unassigned => &[],
    }
}

const fn is_overhead(speaker: Speaker) -> bool {
    use Speaker::*;
    matches!(
        speaker,
        TopCenter
            | TopFrontLeft
            | TopFrontCenter
            | TopFrontRight
            | TopBackLeft
            | TopBackCenter
            | TopBackRight
            | TopSideLeft
            | TopSideRight
    )
}

fn index(of: &[Speaker], speaker: Speaker) -> Option<usize> {
    of.iter().position(|&x| x == speaker)
}

/// The index of channel `i` of a map, whose width a [`ChannelCount`] bounds.
fn channel_index(i: usize) -> ChannelIndex {
    ChannelIndex::new(i).expect("below a ChannelCount, in a ChannelIndex's range")
}

/// Adds `gain` from `src` to a row, merged with what the row has from `src`.
fn add(row: &mut Vec<(usize, f64)>, src: usize, gain: f64) {
    match row.iter_mut().find(|(s, _)| *s == src) {
        Some((_, g)) => *g += gain,
        None => row.push((src, gain)),
    }
}

/// The rows of a placement of `src`'s speakers in `dst`'s, by the rules of [`Fold`], or the first
/// channel with no place.
fn placed(src: &[Speaker], dst: &[Speaker], gains: &Gains) -> Result<Rows, FoldError> {
    let mut rows: Rows = alloc::vec![Vec::new(); dst.len()];
    let lone_mono = src == [Speaker::FrontCenter];
    for (i, &speaker) in src.iter().enumerate() {
        let unplaced = FoldError::Unplaced {
            channel: channel_index(i),
            speaker,
        };
        let front = || index(dst, Speaker::FrontLeft).zip(index(dst, Speaker::FrontRight));
        if let Some(j) = index(dst, speaker) {
            add(&mut rows[j], i, 1.0);
        } else if speaker.is_lfe() {
            // Omitted unless the caller sends it to the front pair.
            if let Some(gain) = gains.lfe {
                let (l, r) = front().ok_or(unplaced)?;
                add(&mut rows[l], i, gain);
                add(&mut rows[r], i, gain);
            }
        } else if lone_mono {
            let (l, r) = front().ok_or(unplaced)?;
            add(&mut rows[l], i, 1.0);
            add(&mut rows[r], i, 1.0);
        } else {
            let targets = fallbacks(speaker)
                .iter()
                .find_map(|targets| {
                    targets
                        .iter()
                        .map(|&t| index(dst, t))
                        .collect::<Option<Vec<_>>>()
                })
                .ok_or(unplaced)?;
            for j in targets {
                let reposition =
                    speaker.counterpart() == Some(dst[j]) && index(src, dst[j]).is_none();
                add(
                    &mut rows[j],
                    i,
                    if reposition {
                        1.0
                    } else {
                        gains.missing_gain(speaker)
                    },
                );
            }
        }
    }
    Ok(rows)
}

/// The one-channel destination: a one-channel source is copied, front left and right alone are
/// averaged, and anything else is the stereo fold times -3 dB, the LFE joining at its own gain.
fn mono(src: &[Speaker], gains: &Gains) -> Result<Rows, FoldError> {
    use Speaker::{FrontLeft, FrontRight};
    if let [_] = src {
        return Ok(alloc::vec![alloc::vec![(0, 1.0)]]);
    }
    let mut row = Vec::new();
    match (src, index(src, FrontLeft), index(src, FrontRight)) {
        ([_, _], Some(l), Some(r)) => {
            add(&mut row, l, 0.5);
            add(&mut row, r, 0.5);
        }
        _ => {
            // The LFE joins the mono channel itself, below, not the pair.
            let pair_gains = Gains {
                lfe: None,
                ..*gains
            };
            for pair in placed(src, &[FrontLeft, FrontRight], &pair_gains)? {
                for (s, g) in pair {
                    add(&mut row, s, g * core::f64::consts::FRAC_1_SQRT_2);
                }
            }
            if let Some(g) = gains.lfe {
                for (c, _) in src.iter().enumerate().filter(|(_, p)| p.is_lfe()) {
                    add(&mut row, c, g);
                }
            }
        }
    }
    Ok(alloc::vec![row])
}

/// Whether a map has no named speaker to place by: numbered channels, or a speaker with no name.
fn is_unassigned(map: &ChannelMap) -> bool {
    match map {
        ChannelMap::Discrete(_) => true,
        ChannelMap::Speakers(s) => s.as_slice().iter().any(|p| p.is_unassigned()),
        ChannelMap::Ambisonic(_) => false,
    }
}

impl<F: Float> Fold<F> {
    /// Creates the fold from `src` into `dst` at the ITU-R BS.775 levels ([`FoldLevels::default`]).
    ///
    /// This allocates, so call it while setting up. The rules are on [`Fold`], which also has an
    /// example.
    ///
    /// # Errors
    ///
    /// Returns [`FoldError`] if a channel cannot be placed.
    ///
    /// # Examples
    ///
    /// Speakers and ambisonics cannot be folded into each other:
    ///
    /// ```
    /// use tutti_buffers::{AmbisonicFormat, AmbisonicOrder, ChannelMap};
    /// use tutti_dsp_spatial::{Fold, FoldError};
    ///
    /// let field = ChannelMap::Ambisonic(AmbisonicFormat::ambix(AmbisonicOrder::new(1).unwrap()));
    /// let error = Fold::<f32>::between(&field, &ChannelMap::STEREO).unwrap_err();
    /// assert_eq!(error, FoldError::AmbisonicMismatch);
    /// ```
    pub fn between(src: &ChannelMap, dst: &ChannelMap) -> Result<Self, FoldError> {
        Self::with_levels(src, dst, FoldLevels::default())
    }

    /// Creates the fold from `src` into `dst` with your own downmix levels.
    ///
    /// This allocates, so call it while setting up. See [`FoldLevels`] for an example.
    ///
    /// # Errors
    ///
    /// The same as [`between`](Self::between).
    pub fn with_levels(
        src: &ChannelMap,
        dst: &ChannelMap,
        levels: FoldLevels,
    ) -> Result<Self, FoldError> {
        for (end, map) in [(FoldEnd::From, src), (FoldEnd::To, dst)] {
            if map.channels() == ChannelCount::EMPTY {
                return Err(FoldError::NoChannels { end });
            }
        }
        let gains = Gains::from_levels(&levels);
        let rows = if src == dst {
            (0..src.channels().count())
                .map(|i| alloc::vec![(i, 1.0)])
                .collect()
        } else {
            match (src, dst) {
                (ChannelMap::Ambisonic(s), ChannelMap::Ambisonic(d)) => ambisonic::rows(*s, *d)?,
                (ChannelMap::Ambisonic(_), _) | (_, ChannelMap::Ambisonic(_)) => {
                    return Err(FoldError::AmbisonicMismatch);
                }
                _ if is_unassigned(src) || is_unassigned(dst) => {
                    // An unassigned side relabels at equal width and is refused at any other.
                    if src.channels() != dst.channels() {
                        return Err(FoldError::Unassigned {
                            input: src.channels(),
                            output: dst.channels(),
                        });
                    }
                    (0..src.channels().count())
                        .map(|i| alloc::vec![(i, 1.0)])
                        .collect()
                }
                (ChannelMap::Speakers(s), ChannelMap::Speakers(d)) => {
                    for (end, side) in [(FoldEnd::From, s), (FoldEnd::To, d)] {
                        let unknown = side
                            .as_slice()
                            .iter()
                            .position(|p| matches!(p, Speaker::Unknown(_)));
                        if let Some(channel) = unknown {
                            return Err(FoldError::UnknownSpeaker {
                                end,
                                channel: channel_index(channel),
                            });
                        }
                    }
                    if let [_] = d.as_slice() {
                        mono(s.as_slice(), &gains)?
                    } else {
                        placed(s.as_slice(), d.as_slice(), &gains)?
                    }
                }
                // The other pairings have an unassigned or ambisonic side, handled above.
                _ => return Err(FoldError::AmbisonicMismatch),
            }
        };
        Ok(Self::from_rows(src.channels(), rows))
    }

    /// Creates a fold from a list of routes, placing channels by number.
    ///
    /// Each output channel is the sum of the routes into it, and one that no route reaches is
    /// silent. Routes between the same two channels add. This allocates, so call it while setting
    /// up.
    ///
    /// # Errors
    ///
    /// - [`FoldError::NoChannels`] for a width of no channels.
    /// - [`FoldError::NoSuchChannel`] for a route to or from a channel past a width.
    /// - [`FoldError::NotFinite`] for a gain that is NaN or infinite.
    ///
    /// # Examples
    ///
    /// The right channel of a stereo pair, sent to both sides:
    ///
    /// ```
    /// use tutti_buffers::{Block, ChannelCount, ChannelIndex, Planes, PlanesMut};
    /// use tutti_dsp_spatial::{Fold, Route};
    ///
    /// let route = |to| Route {
    ///     input: ChannelIndex::new(1).unwrap(),
    ///     output: ChannelIndex::new(to).unwrap(),
    ///     gain: 1.0,
    /// };
    /// let stereo = ChannelCount::STEREO;
    /// let fold = Fold::<f32>::from_routes(stereo, stereo, &[route(0), route(1)]).unwrap();
    ///
    /// let input = [0.25, 0.75]; // one frame: left, right
    /// let mut output = [0.0; 2];
    /// let mut block = Block::new(
    ///     Planes::new(&input, stereo).unwrap(),
    ///     PlanesMut::new(&mut output, stereo).unwrap(),
    /// )
    /// .unwrap();
    /// fold.process(&mut block).unwrap();
    /// assert_eq!(output, [0.75, 0.75]);
    /// ```
    pub fn from_routes(
        src: ChannelCount,
        dst: ChannelCount,
        routes: &[Route],
    ) -> Result<Self, FoldError> {
        for (end, width) in [(FoldEnd::From, src), (FoldEnd::To, dst)] {
            if width == ChannelCount::EMPTY {
                return Err(FoldError::NoChannels { end });
            }
        }
        let mut rows: Rows = alloc::vec![Vec::new(); dst.count()];
        for (n, route) in routes.iter().enumerate() {
            let (from, to) = (route.input.get(), route.output.get());
            if from >= src.count() {
                return Err(FoldError::NoSuchChannel {
                    channel: route.input,
                    width: src,
                    end: FoldEnd::From,
                });
            }
            if to >= dst.count() {
                return Err(FoldError::NoSuchChannel {
                    channel: route.output,
                    width: dst,
                    end: FoldEnd::To,
                });
            }
            if !route.gain.is_finite() {
                return Err(FoldError::NotFinite { route: n });
            }
            add(&mut rows[to], from, route.gain);
        }
        Ok(Self::from_rows(src, rows))
    }

    /// The fold with `rows` (channel indices below `src`'s width and the destination's, which a
    /// [`ChannelCount`] bounds by `u16`), the gains each rounded once to `F`, in ascending source.
    fn from_rows(src: ChannelCount, rows: Rows) -> Self {
        let rows = rows
            .into_iter()
            .map(|mut row| {
                row.sort_unstable_by_key(|&(s, _)| s);
                row.into_iter()
                    .map(|(s, g)| {
                        let s = u16::try_from(s).expect("below a ChannelCount, a u16");
                        (s, F::from_design(g))
                    })
                    .collect()
            })
            .collect();
        Self { src, rows }
    }

    /// Returns the number of channels this fold reads.
    #[must_use]
    pub fn inputs(&self) -> ChannelCount {
        self.src
    }

    /// Returns the number of channels this fold writes.
    #[must_use]
    pub fn outputs(&self) -> ChannelCount {
        ChannelCount::clamped(self.rows.len())
    }

    /// Returns `true` if the fold copies every channel unchanged, so you can skip it.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.src.count() == self.rows.len()
            && self
                .rows
                .iter()
                .enumerate()
                .all(|(i, row)| matches!(**row, [(c, g)] if usize::from(c) == i && g == F::ONE))
    }

    /// Returns the input channels, with their gains, that make up output channel `dst`.
    ///
    /// This is the fold as a matrix, for when you want the numbers:
    /// `out[dst] = Σ gain · src[channel]`. The pairs come in ascending channel order, one per input
    /// channel, with gains from two paths added. It is the same arithmetic
    /// [`process`](Self::process) does, in the same order.
    ///
    /// An input that does not feed `dst` is absent, and a silent output has no pairs. Returns
    /// `None` for a channel past the output width.
    ///
    /// # Examples
    ///
    /// The left side of a 5.1 downmix is the front left, the centre and the left surround. The LFE
    /// (channel 3) is dropped:
    ///
    /// ```
    /// use tutti_buffers::{ChannelIndex, ChannelMap, SoundSystem};
    /// use tutti_dsp_spatial::Fold;
    ///
    /// let surround = ChannelMap::from(SoundSystem::Surround51);
    /// let fold = Fold::<f64>::between(&surround, &ChannelMap::STEREO).unwrap();
    ///
    /// let m = core::f64::consts::FRAC_1_SQRT_2;
    /// let channel = |n| ChannelIndex::new(n).unwrap();
    /// assert_eq!(
    ///     fold.contributions(channel(0)).unwrap().collect::<Vec<_>>(),
    ///     [(channel(0), 1.0), (channel(2), m), (channel(4), m)]
    /// );
    /// assert!(fold.contributions(channel(2)).is_none()); // there is no third output
    /// ```
    pub fn contributions(
        &self,
        dst: ChannelIndex,
    ) -> Option<impl Iterator<Item = (ChannelIndex, F)> + '_> {
        self.rows
            .get(dst.get())
            .map(|row| row.iter().map(|&(s, g)| (channel_index(usize::from(s)), g)))
    }

    /// Combines this fold and `next` into one fold that does both.
    ///
    /// The result is the product of the two matrices, `[o][i] = Σ_m next[o][m] · self[m][i]`. It
    /// can round differently from running the two one after the other, by a few units in the last
    /// place. If either fold is an identity, the other is returned unchanged. This allocates.
    ///
    /// # Errors
    ///
    /// Returns [`FoldError::NotChained`] if `next` does not read as many channels as this fold
    /// writes.
    ///
    /// # Examples
    ///
    /// 7.1 to 5.1, then 5.1 to stereo, as one step:
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, ChannelMap, SoundSystem};
    /// use tutti_dsp_spatial::Fold;
    ///
    /// let seven = ChannelMap::from(SoundSystem::Surround71);
    /// let five = ChannelMap::from(SoundSystem::Surround51);
    /// let down = Fold::<f64>::between(&seven, &five).unwrap();
    /// let stereo = Fold::<f64>::between(&five, &ChannelMap::STEREO).unwrap();
    ///
    /// let both = down.then(&stereo).unwrap();
    /// assert_eq!(both.inputs(), seven.channels());
    /// assert_eq!(both.outputs(), ChannelCount::STEREO);
    /// assert!(stereo.then(&down).is_err()); // two channels cannot feed six
    /// ```
    pub fn then(&self, next: &Self) -> Result<Self, FoldError> {
        if self.outputs() != next.src {
            return Err(FoldError::NotChained {
                written: self.outputs(),
                read: next.src,
            });
        }
        if next.is_identity() {
            return Ok(self.clone());
        }
        if self.is_identity() {
            return Ok(next.clone());
        }
        let rows = next
            .rows
            .iter()
            .map(|row| {
                let mut merged: Vec<(u16, F)> = Vec::new();
                for &(mid, g) in &**row {
                    for &(i, h) in &*self.rows[usize::from(mid)] {
                        let gain = g * h;
                        match merged.iter_mut().find(|(s, _)| *s == i) {
                            Some((_, a)) => *a += gain,
                            None => merged.push((i, gain)),
                        }
                    }
                }
                merged.sort_unstable_by_key(|&(i, _)| i);
                merged.into_boxed_slice()
            })
            .collect();
        Ok(Self {
            src: self.src,
            rows,
        })
    }

    /// Folds the input of `block` into its output.
    ///
    /// Every sample of the output is written. This does not allocate. See [`Fold`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the input is not [`inputs`](Self::inputs) wide or the output
    /// not [`outputs`](Self::outputs) wide. Nothing is written then.
    pub fn process(&self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(self.src, self.outputs())?;
        let (input, mut output) = block.split();
        for (j, row) in self.rows.iter().enumerate() {
            let out = output.plane_mut(j);
            match **row {
                [] => out.fill(F::ZERO),
                [(c, g)] if g == F::ONE => out.copy_from_slice(input.plane(usize::from(c))),
                [(c, g), ref rest @ ..] => {
                    for (o, &x) in out.iter_mut().zip(input.plane(usize::from(c))) {
                        *o = g * x;
                    }
                    for &(c, g) in rest {
                        for (o, &x) in out.iter_mut().zip(input.plane(usize::from(c))) {
                            *o += g * x;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// The saved form of [`Fold`]: the arguments of [`Fold::from_routes`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "Fold")]
struct FoldForm {
    inputs: ChannelCount,
    outputs: ChannelCount,
    routes: Vec<Route>,
}

#[cfg(feature = "serde")]
impl<F: Float> serde::Serialize for Fold<F> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let routes = self
            .rows
            .iter()
            .enumerate()
            .flat_map(|(to, row)| {
                row.iter().map(move |&(from, gain)| Route {
                    input: channel_index(usize::from(from)),
                    output: channel_index(to),
                    gain: gain.to_f64(),
                })
            })
            .collect();
        FoldForm {
            inputs: self.inputs(),
            outputs: self.outputs(),
            routes,
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, F: Float> serde::Deserialize<'de> for Fold<F> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let form = FoldForm::deserialize(deserializer)?;
        Self::from_routes(form.inputs, form.outputs, &form.routes).map_err(serde::de::Error::custom)
    }
}
#[cfg(test)]
mod tests;
