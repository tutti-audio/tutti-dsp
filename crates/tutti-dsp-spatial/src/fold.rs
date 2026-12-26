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

/// Which end of a fold a [`FoldError`] is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FoldEnd {
    /// The map being read: the fold's `input`.
    From,
    /// The map being written: the fold's `output`.
    To,
}

/// Why two channel maps cannot be folded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum FoldError {
    /// An end has no channel.
    #[error("the {end:?} has no channel")]
    NoChannels {
        /// Which end.
        end: FoldEnd,
    },
    /// Source channel `channel` (speaker `speaker`) has no place in the destination and no rule
    /// folds it elsewhere.
    #[error("source channel {} ({speaker:?}) has no place in the destination", channel.get())]
    Unplaced {
        /// The source channel index.
        channel: ChannelIndex,
        /// The speaker it feeds.
        speaker: Speaker,
    },
    /// A channel is [`Unknown`](Speaker::Unknown) and the maps differ, so nothing can be said about
    /// where it goes.
    #[error("{end:?} channel {} has an unknown position", channel.get())]
    UnknownSpeaker {
        /// Which map holds it.
        end: FoldEnd,
        /// Its channel index.
        channel: ChannelIndex,
    },
    /// Speakers meet an ambisonic set. An ambisonic signal is not speaker feeds: going either way
    /// needs an ambisonic encoder or decoder, which a fold is not.
    #[error(
        "speakers and an ambisonic set fold into each other only through an ambisonic encoder or decoder"
    )]
    AmbisonicMismatch,
    /// A conversion between ambisonic formats where one normalization is 2D
    /// ([`Sn2d`](AmbisonicNormalization::Sn2d) or [`N2d`](AmbisonicNormalization::N2d)) and the
    /// other differs. A 2D scale is defined for the horizontal harmonics alone, while the set holds
    /// every channel of its order, so 2D to 3D (or 3D to 2D) has no coefficient for the rest. 2D to
    /// the other 2D scale is not converted either.
    #[error("no conversion between the {input:?} and {output:?} normalizations is defined")]
    PlanarNormalization {
        /// The source normalization.
        input: AmbisonicNormalization,
        /// The destination normalization.
        output: AmbisonicNormalization,
    },
    /// An unassigned side meets another at a different width. The only rule is a one to one
    /// relabelling of equal widths; a caller that wants channels by index says so with
    /// [`Fold::from_routes`].
    #[error(
        "cannot fold {input:?} into {output:?}: unassigned channels only relabel at equal width"
    )]
    Unassigned {
        /// The source width.
        input: ChannelCount,
        /// The destination width.
        output: ChannelCount,
    },
    /// A route names a channel its end does not have.
    #[error("channel {} is not in a {width:?} {end:?}", channel.get())]
    NoSuchChannel {
        /// The channel named.
        channel: ChannelIndex,
        /// The width of the end it was named in.
        width: ChannelCount,
        /// Which end.
        end: FoldEnd,
    },
    /// A route's gain is NaN or infinite.
    #[error("the gain of route {route} is not finite")]
    NotFinite {
        /// The index of the route in the list given.
        route: usize,
    },
    /// [`Fold::then`] where the first fold writes another width than the second reads.
    #[error("a fold of {written:?} channels out cannot be followed by one of {read:?} in")]
    NotChained {
        /// The channels the first fold writes.
        written: ChannelCount,
        /// The channels the second fold reads.
        read: ChannelCount,
    },
}

/// One connection of a [`Fold`]: destination channel `output` receives source channel `input` times
/// `gain`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Route {
    /// The source channel.
    pub input: ChannelIndex,
    /// The destination channel.
    pub output: ChannelIndex,
    /// The gain: the destination channel gets `gain` times the source channel.
    pub gain: f64,
}

/// The rows of a fold in `f64`: row `j` is destination channel `j`'s `(source channel, gain)`
/// pairs.
type Rows = Vec<Vec<(usize, f64)>>;

/// The one way a signal of one [`ChannelMap`] becomes another's.
///
/// It is the channel up- and down-mix of a graph edge whose [`ChannelMap`] is not the port's: ITU-R
/// BS.775's downmix of a speaker layout and its upmix, the fold of one speaker layout into another,
/// and the conversion of one ambisonic format into another.
///
/// A fold is a matrix: destination channel `j` is `Σ gain_i · source_i` over the `(i, gain_i)`
/// pairs of its row, summed in ascending source channel, each product rounded as it is formed.
/// [`between`] builds it from two maps, once, ahead of real-time use (it allocates), and
/// [`process`] applies it to a [`Block`], allocating nothing. A fold places channels by *speaker*,
/// never by width: a width alone is not a placement (see [`ChannelMap`]);
/// [`ChannelMap::default_for`] says what a bare width is taken to mean.
///
/// `F` is the float the gains and the sums are in.
///
/// # The rules
///
/// - **Same map:** the identity, the samples copied bit for bit.
/// - **Same speakers, any order:** a pure permutation, gain exactly 1.
/// - **A speaker in both:** it goes straight across at gain 1.
/// - **A speaker the destination lacks** folds into the nearest ones the destination has, at -3 dB
///   (`1/√2`, [`FoldLevels`]), by a fixed table: the centre into front left and right; a side or
///   rear speaker into its counterpart (side for rear and back) or else the front speaker on its
///   side; a top-back speaker into the back, else the side surround, else the front speaker on its
///   side; the top-front centre and the left/right of centre pair into the centre if the
///   destination has one, else the front pair; any other overhead speaker into the front speaker on
///   its side. The LFE is omitted unless the destination has one or [`FoldLevels::lfe`] sends it to
///   the front pair. This is the ITU-R BS.775 downmix for a stereo destination. For any other
///   destination (5.1 to quad, 7.1.4 to 7.1) the same table applies, and the choice of nearest
///   speaker is a convention of this crate. BS.775 covers only the stereo downmix of 5.1. A side or
///   rear speaker whose counterpart the *source* lacks and the destination has is moved there at
///   gain 1 (a pure reposition, so 5.1 to quad keeps its surrounds at full level).
/// - **A lone centre channel** (a mono source) feeds the destination's centre if it has one, else
///   its front left and right, each at gain 1.
/// - **A destination with one channel** is a mono mix, whatever it is called: a one-channel source
///   is copied, front left and right alone are averaged (`(L + R) / 2`), and anything else is the
///   stereo fold times -3 dB. The two rules do not meet (`[0.1, 0.2]` gives `0.15`,
///   `[0.1, 0.2, 0.0]` gives `0.212`).
/// - **Upmix zero-fills.** A destination speaker nothing feeds is silent; nothing is invented.
/// - **Unassigned channels** (a [`Discrete`](ChannelMap::Discrete) map, or a speaker named
///   [`Unassigned`](Speaker::Unassigned)) never pass through a surround matrix, and are never
///   padded or dropped by a guess. An unassigned side against any other at the same width is a
///   relabelling, channel `i` to channel `i`; at another width it is [`FoldError::Unassigned`],
///   since a channel that names no speaker says nothing about where it goes. A caller that wants
///   channels by index says so with [`from_routes`](Self::from_routes).
/// - **Ambisonic** sets are not speaker feeds. One converts into another by harmonic, by the AmbiX
///   and Furse-Malham conventions. A channel is one real spherical harmonic, named by its ACN
///   number `n = l² + l + m` (degree `l`, `m` in `-l..=l`). A format lists the harmonics it stores,
///   in channel order
///   ([`AmbisonicFormat::components`](tutti_buffers::AmbisonicFormat::components)), and scales each
///   by a normalization ([`AmbisonicNormalization`]). A conversion reads every destination channel
///   from the source channel that holds its harmonic, times the ratio of the two scales, or silence
///   where the source has no such harmonic; a source harmonic the destination does not store is
///   dropped. That covers an order above or below the other's and the mixed-order Furse-Malham
///   formats ([`AmbisonicFormat::fuma_mixed`](tutti_buffers::AmbisonicFormat::fuma_mixed)), which
///   above their vertical order store only the two horizontal harmonics (`|m| = l`) of each order.
///   SN3D, N3D, MaxN and FuMa scales are rescaled (N3D is SN3D times `√(2l+1)` for degree `l`; MaxN
///   peaks at one per harmonic; FuMa is MaxN with W at -3 dB). A 2D normalization
///   ([`Sn2d`](AmbisonicNormalization::Sn2d), [`N2d`](AmbisonicNormalization::N2d)) converts only
///   to itself, otherwise [`FoldError::PlanarNormalization`]. Speakers to ambisonic or back is
///   [`FoldError::AmbisonicMismatch`].
/// - **Not silent.** A source channel the destination has no place for is [`FoldError::Unplaced`];
///   an [`Unknown`](Speaker::Unknown) speaker is [`FoldError::UnknownSpeaker`] (unless the two maps
///   are identical, which is an identity).
///
/// The matrix is **not normalised**: full scale on every 5.1 channel gives `1 + 2/√2 = 2.414` per
/// side. Headroom is the caller's. A fold has no state: a NaN or an infinity stays in the frame
/// that carried it, in the channels it reaches.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelMap, Planes, PlanesMut, SoundSystem};
/// use tutti_dsp_spatial::Fold;
///
/// let fold = Fold::<f64>::between(&ChannelMap::from(SoundSystem::Surround51), &ChannelMap::STEREO)
///     .unwrap();
///
/// // Only the centre active: both sides get it at -3 dB.
/// let input = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]; // one frame of six channels
/// let mut out = [0.0; 2];
/// let mut block = Block::new(
///     Planes::new(&input, fold.inputs()).unwrap(),
///     PlanesMut::new(&mut out, fold.outputs()).unwrap(),
/// )
/// .unwrap();
/// fold.process(&mut block).unwrap();
/// assert_eq!(out, [core::f64::consts::FRAC_1_SQRT_2; 2]);
/// ```
///
/// [`between`]: Self::between
/// [`process`]: Self::process
///
/// With the `serde` feature a fold saves as its source and destination widths and its routes (every
/// non-empty entry of its matrix, as `f64`), and is read back through
/// [`from_routes`](Self::from_routes), so a route to a channel that is not in a width, a gain that
/// is not finite and a width of no channels are refused. A fold read has at most as many rows as
/// the widest [`ChannelCount`] has channels, whatever the routes say.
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
    /// The fold from `src` into `dst` at ITU-R BS.775's levels ([`FoldLevels::default`]).
    /// Allocates, so build it ahead of real-time use. The rules are on [`Fold`].
    ///
    /// # Errors
    ///
    /// [`FoldError`] when a channel cannot be placed, never a silent drop.
    pub fn between(src: &ChannelMap, dst: &ChannelMap) -> Result<Self, FoldError> {
        Self::with_levels(src, dst, FoldLevels::default())
    }

    /// The fold from `src` into `dst` at the downmix levels `levels`. Allocates, so build it ahead
    /// of real-time use.
    ///
    /// # Errors
    ///
    /// As [`between`](Self::between).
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

    /// The fold of a list of routes, the one way to place channels by index: destination channel
    /// `output` is the sum over the routes into it of `gain` times source channel `input`, and a
    /// destination channel no route reaches is silent. A destination wider than the source with a
    /// route `(i, i, 1)` for each source channel is a zero-filling widening; a list of routes with
    /// distinct `input` that all have gain 1 is a selection or a routing. Routes into one
    /// destination channel from one source channel add. Allocates, so build it ahead of real-time
    /// use.
    ///
    /// # Errors
    ///
    /// [`FoldError::NoChannels`] for an end of no channel, [`FoldError::NoSuchChannel`] for a route
    /// at or past an end's width and [`FoldError::NotFinite`] for a gain that is NaN or infinite.
    ///
    /// # Examples
    ///
    /// The right channel of a stereo pair, to both sides of a stereo pair:
    ///
    /// ```
    /// use tutti_buffers::{Block, ChannelCount, ChannelIndex, Planes, PlanesMut};
    /// use tutti_dsp_spatial::{Route, Fold};
    ///
    /// let route = |to| Route {
    ///     input: ChannelIndex::new(1).unwrap(),
    ///     output: ChannelIndex::new(to).unwrap(),
    ///     gain: 1.0,
    /// };
    /// let fold = Fold::<f32>::from_routes(ChannelCount::STEREO, ChannelCount::STEREO, &[route(0), route(1)])
    ///     .unwrap();
    /// let input = [0.25, 0.75]; // one frame of two channels
    /// let mut out = [0.0; 2];
    /// let mut block = Block::new(
    ///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
    ///     PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
    /// )
    /// .unwrap();
    /// fold.process(&mut block).unwrap();
    /// assert_eq!(out, [0.75, 0.75]);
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

    /// The source width this fold reads.
    #[must_use]
    pub fn inputs(&self) -> ChannelCount {
        self.src
    }

    /// The destination width this fold writes.
    #[must_use]
    pub fn outputs(&self) -> ChannelCount {
        ChannelCount::clamped(self.rows.len())
    }

    /// Whether every destination channel is the source channel of the same index, copied: a fold a
    /// caller may skip, reading the planes in place.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.src.count() == self.rows.len()
            && self
                .rows
                .iter()
                .enumerate()
                .all(|(i, row)| matches!(**row, [(c, g)] if usize::from(c) == i && g == F::ONE))
    }

    /// The `(source channel, gain)` pairs destination channel `dst` is the weighted sum of:
    /// `out[dst] = Σ gain · src[channel]`, in ascending source channel, one pair per source channel
    /// (a channel the fold reaches by two paths has them added). A source channel that does not
    /// feed `dst` (the LFE a stereo destination drops, a channel a route list left out) is absent,
    /// and a silent destination channel has no pairs. `None` for a channel past the destination's
    /// width.
    ///
    /// The fold as a matrix, for a caller that wants each coefficient. It is the same fold exactly:
    /// the appliers sum these products in this order.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelIndex, ChannelMap, SoundSystem};
    /// use tutti_dsp_spatial::Fold;
    ///
    /// let fold = Fold::<f64>::between(&ChannelMap::from(SoundSystem::Surround51), &ChannelMap::STEREO)
    ///     .unwrap();
    /// // Left: the front left, the centre at -3 dB, the left surround at -3 dB; the LFE (channel 3) is
    /// // dropped.
    /// let m = core::f64::consts::FRAC_1_SQRT_2;
    /// let channel = |n| ChannelIndex::new(n).unwrap();
    /// assert_eq!(
    ///     fold.contributions(channel(0)).unwrap().collect::<Vec<_>>(),
    ///     [(channel(0), 1.0), (channel(2), m), (channel(4), m)]
    /// );
    /// ```
    pub fn contributions(
        &self,
        dst: ChannelIndex,
    ) -> Option<impl Iterator<Item = (ChannelIndex, F)> + '_> {
        self.rows
            .get(dst.get())
            .map(|row| row.iter().map(|&(s, g)| (channel_index(usize::from(s)), g)))
    }

    /// The fold that does `self` and then `next`: its coefficients are the matrix product,
    /// `(self then next)[o][i] = Σ_m next[o][m] · self[m][i]`.
    ///
    /// The product is exact matrix semantics, not the two folds applied in sequence: a coefficient
    /// is the sum of the products of the gains along each path, so the result rounds differently
    /// from running both (by a few ulps) and agrees with the product of the coefficients each fold
    /// states ([`contributions`](Self::contributions)). An identity on either side returns the
    /// other unchanged, bit for bit. Allocates, so build it ahead of real-time use.
    ///
    /// # Errors
    ///
    /// [`FoldError::NotChained`] when `next` does not read as many channels as `self` writes.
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

    /// Folds the block's input into its output: output channel `j` is the sum of its row's gains
    /// times the input channels, each frame. Every sample of the output is written. Allocates
    /// nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input is not [`inputs`](Self::inputs) wide or its output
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
