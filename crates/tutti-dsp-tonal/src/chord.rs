use alloc::vec::Vec;

use tutti_dsp_analysis::{StickyTransition, ViterbiError, viterbi};
use tutti_music::{Chord, PitchClass, PitchClassSet};
use tutti_spectrum::{GridView, PitchClass as Class, Spectrum};
use tutti_units::{Normalized, Real, Unit};

/// The score of "no chord" in a frame with pitch: between the 0.816 of a bare fifth and the 0.87
/// of a triad with a third at 0.15 of the others, and clear of the 0.577 of a single pitch
/// class.
const TRIAD_NO_CHORD: f64 = 0.85;

/// The states a `u16` can count, one of them "no chord".
const MAX_STATES: usize = u16::MAX as usize;

/// What a [`ChordTemplates`] or a decode refuses.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ChordError {
    /// The table has no chord shape.
    #[error("a table of no chord shapes")]
    NoShapes,
    /// A chord shape has no pitch class, so its template is all zero.
    #[error("chord shape {0} has no pitch class")]
    EmptyShape(usize),
    /// The table has more states (12 per shape and one for no chord) than a `u16` counts.
    #[error("{0} chord shapes are more states than a u16 counts")]
    TooManyShapes(usize),
    /// The score slice is not as long as the number of states.
    #[error("{found} scores asked for {states} states")]
    ScoresLength {
        /// The number of states.
        states: usize,
        /// The length given.
        found: usize,
    },
    /// The decode needs more back pointers (`frames * states`, two bytes each) than
    /// [`MAX_BACK_POINTERS`](tutti_dsp_analysis::MAX_BACK_POINTERS).
    #[error("{frames} frames of {states} chord states need more back pointers than a decode keeps")]
    TooLarge {
        /// The frames of the chromagram.
        frames: usize,
        /// The states of the table: twelve per shape and one for no chord.
        states: usize,
    },
    /// A chroma value is NaN or infinite.
    #[error("the chromagram holds a NaN or an infinity")]
    NonFiniteInput,
    /// A chroma value is negative: a chroma is a sum of energies.
    #[error("the chromagram holds a negative value")]
    NegativeInput,
}

/// A table of chord shapes and the score of "no chord": the templates a chroma is matched with.
///
/// Chord recognition reads the chord of each frame of a chromagram from the table, in two steps
/// ([`decode_chords`] then smooths the frames).
///
/// 1. **Templates.** A [`ChordTemplates`] table holds chord shapes as sets of pitch classes above
///    a root (a [`PitchClassSet`], as in [`tutti_music::Chord::intervals`]). Each shape on each of
///    the twelve roots is a binary template, and its score is the cosine similarity of the
///    frame's chroma with it. Matching a pitch class profile numerically against chord shapes to
///    find the root and the chord type is the approach of Fujishima, "Realtime chord recognition
///    of musical sound: a system using Common Lisp Music", *ICMC* 1999 (its abstract); the
///    cosine score is this crate's choice. The table is data: [`ChordTemplates::triads`] holds
///    the major and minor triads, and a seventh or suspended chord is one more row, not another
///    algorithm.
/// 2. **No chord.** A fixed score stands for "no chord" in a frame that has pitch, and 1 in a
///    frame that has none. A frame must therefore match a template better than that score to read
///    as a chord. With the triads and 0.85, a single pitch class, which every triad containing
///    it matches at `1/sqrt(3) = 0.577`, and a bare fifth or third, which the triads that contain
///    it match at `sqrt(2/3) = 0.816`, are under it: they have no root or mode to name. A triad
///    with a third at 0.15 of its root and fifth still reads, at 0.87.
///
/// The states are numbered shape by shape: state `12 * shape + root` is the shape on root `root`
/// (a [`PitchClass`] counted from C), and the last state is "no chord".
///
/// # Serde
///
/// With the `serde` feature a table saves as its `shapes` and `no_chord` score, and is read back
/// through [`new`](Self::new), so an empty table, a shape with no pitch class or more shapes than a
/// `u16` counts states for is refused with its [`ChordError`].
#[derive(Debug, Clone, PartialEq)]
pub struct ChordTemplates {
    shapes: Vec<PitchClassSet>,
    no_chord: Normalized,
}

impl ChordTemplates {
    /// The major and minor triads, with a "no chord" score of 0.85.
    ///
    /// It allocates the table, so it is for the control side.
    #[must_use]
    pub fn triads() -> Self {
        Self {
            shapes: Vec::from([
                Chord::major(PitchClass::C).intervals,
                Chord::minor(PitchClass::C).intervals,
            ]),
            no_chord: Normalized::clamped(TRIAD_NO_CHORD),
        }
    }

    /// A table of `shapes`, each a set of classes relative to the root (bit 0 is the root), and
    /// the score a frame must beat to read as a chord.
    ///
    /// It allocates the table, so it is for the control side.
    ///
    /// # Errors
    ///
    /// [`ChordError::NoShapes`] for an empty table, [`ChordError::EmptyShape`] for a shape with
    /// no pitch class, and [`ChordError::TooManyShapes`] when the states do not fit a `u16`.
    pub fn new(shapes: &[PitchClassSet], no_chord: Normalized) -> Result<Self, ChordError> {
        if shapes.is_empty() {
            return Err(ChordError::NoShapes);
        }
        if let Some(i) = shapes.iter().position(|s| s.is_empty()) {
            return Err(ChordError::EmptyShape(i));
        }
        if shapes.len() * 12 + 1 > MAX_STATES {
            return Err(ChordError::TooManyShapes(shapes.len()));
        }
        Ok(Self {
            shapes: shapes.to_vec(),
            no_chord,
        })
    }

    /// The chord shapes, relative to the root.
    #[must_use]
    pub fn shapes(&self) -> &[PitchClassSet] {
        &self.shapes
    }

    /// The score of "no chord" in a frame with pitch.
    #[must_use]
    pub fn no_chord(&self) -> Normalized {
        self.no_chord
    }

    /// The number of states: twelve roots of each shape, and "no chord".
    #[must_use]
    pub fn states(&self) -> u16 {
        // `new` bounds the count by `u16`.
        (self.shapes.len() * 12 + 1) as u16
    }

    /// The chord of `state`, with the root as its bass; `None` for the last state, "no chord",
    /// and for a state past it.
    #[must_use]
    pub fn chord(&self, state: u16) -> Option<Chord> {
        let state = usize::from(state);
        let shape = *self.shapes.get(state / 12)?;
        Some(Chord::new(
            PitchClass::from_semitones_above_c((state % 12) as u8),
            shape,
        ))
    }

    /// Writes into `scores` how well `chroma` fits each state, in state order: the cosine
    /// similarity with the state's template, and the table's "no chord" score for the last. A
    /// frame with no energy scores 1 for "no chord" and 0 for the rest, and so does a frame with
    /// a NaN or an infinity.
    ///
    /// It reads the chroma at `f64` and allocates nothing.
    ///
    /// # Errors
    ///
    /// [`ChordError::ScoresLength`] when `scores` is not [`states`](Self::states) long.
    pub fn scores<F: Real>(
        &self,
        chroma: Spectrum<'_, F, Class>,
        scores: &mut [f64],
    ) -> Result<(), ChordError> {
        let states = usize::from(self.states());
        if scores.len() != states {
            return Err(ChordError::ScoresLength {
                states,
                found: scores.len(),
            });
        }
        let mut x = [0.0f64; 12];
        for (slot, &v) in x.iter_mut().zip(chroma.iter()) {
            *slot = v.into();
        }
        let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        let no_chord = states - 1;
        if !norm.is_finite() || norm <= 0.0 {
            scores.fill(0.0);
            scores[no_chord] = 1.0;
            return Ok(());
        }
        for (shape, set) in self.shapes.iter().enumerate() {
            let size = f64::from(set.len());
            for root in 0..12u8 {
                let tones = set.above(PitchClass::from_semitones_above_c(root));
                let dot: f64 = tones
                    .iter()
                    .map(|c| x[usize::from(c.semitones_above_c())])
                    .sum();
                scores[shape * 12 + usize::from(root)] = dot / (norm * size.sqrt());
            }
        }
        scores[no_chord] = self.no_chord.get();
        Ok(())
    }
}

/// The saved form of a [`ChordTemplates`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "ChordTemplates")]
struct ChordTemplatesForm {
    shapes: Vec<PitchClassSet>,
    no_chord: Normalized,
}

#[cfg(feature = "serde")]
impl serde::Serialize for ChordTemplates {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // The form owns its shapes, so the copy is the price of a private owned shape.
        ChordTemplatesForm {
            shapes: self.shapes.clone(),
            no_chord: self.no_chord,
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ChordTemplates {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let ChordTemplatesForm { shapes, no_chord } =
            ChordTemplatesForm::deserialize(deserializer)?;
        Self::new(&shapes, no_chord).map_err(serde::de::Error::custom)
    }
}

impl Default for ChordTemplates {
    /// [`ChordTemplates::triads`].
    fn default() -> Self {
        Self::triads()
    }
}

/// The probability of staying in a chord from one frame to the next: `0.001..=0.999`, 0.9 by
/// default. The even share `1 / states` leaves each frame to its own best state.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.001, max = 0.999, neutral = 0.9))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct SelfTransition(f64);

/// How strongly a frame's similarity weighs against the transition prior: `0.01..=100`, 8 by
/// default. The Viterbi scores are summed over every frame, so the upper bound keeps their sum
/// within what `f64` resolves.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.01, max = 100.0, neutral = 8.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Sharpness(f64);

/// What [`decode_chords`] smooths with.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChordConfig {
    /// The probability of staying in a state from one frame to the next.
    pub self_transition: SelfTransition,
    /// How strongly a frame's similarity weighs against the transition prior.
    pub sharpness: Sharpness,
}

impl Default for ChordConfig {
    /// A self-transition of 0.9 and a sharpness of 8: with the triads, a chord must last about
    /// three frames to be kept.
    fn default() -> Self {
        Self {
            self_transition: SelfTransition::NEUTRAL,
            sharpness: Sharpness::NEUTRAL,
        }
    }
}

/// The chord of each frame of `chromagram`, smoothed by a Viterbi search: one entry per frame,
/// `None` where the best reading is "no chord".
///
/// The states (every template of the [`ChordTemplates`] on every root, and "no chord") are smoothed
/// by a Viterbi search (Mauch and Dixon, "Simultaneous estimation of chords and musical context from
/// audio", *IEEE Transactions on Audio, Speech, and Language Processing* 18(6), 2010, infer their
/// chord sequences by Viterbi over a far richer network, Sec. IV; the model here is this crate's
/// own): an emission of `sharpness * score` per frame, a probability
/// [`self_transition`](ChordConfig::self_transition) of staying in a state and the rest shared
/// evenly among the others. A short flicker costs two switches and a short chord pays for them,
/// so the prior sets how many frames a chord must last, which depends on the hop.
///
/// No floor is taken off the chroma first: a chord standing over a diffuse floor reads lower,
/// by the share of the frame's norm the floor holds, and the "no chord" score is the bar it has
/// to clear.
///
/// The search is `O(frames * states)`: with an even switch probability the best way into a state
/// is a stay or a switch from the best other state ([`StickyTransition`]), and the back pointers
/// are two bytes per frame and state, so at most
/// [`MAX_BACK_POINTERS`](tutti_dsp_analysis::MAX_BACK_POINTERS) (2^27, 256 MiB) frames times states:
/// about 5 million frames of the triads' 25 states, or 2000 frames of the largest table. Scores are `f64`, and each frame's are shifted so the best
/// is 0, so a long input costs no precision. The chroma is scaled by its own norm, so the result
/// does not depend on its level.
///
/// It allocates the back pointers and the result, so it is for the control or offline side, not
/// the audio thread.
///
/// # Examples
///
/// ```
/// use tutti_dsp_tonal::{ChordConfig, ChordTemplates, decode_chords};
/// use tutti_music::{Chord, PitchClass};
/// use tutti_spectrum::{ColumnCount, Grid};
///
/// // Four frames of a C major triad (C, E, G), then four of A minor (A, C, E).
/// let mut data = Vec::new();
/// for tones in [[0, 4, 7]; 4].into_iter().chain([[9, 0, 4]; 4]) {
///     let mut frame = [0.0f32; 12];
///     tones.iter().for_each(|&t| frame[t] = 1.0);
///     data.extend(frame);
/// }
/// let chromagram = Grid::<f32, tutti_spectrum::PitchClass>::new(data, ColumnCount::TWELVE)?;
/// let chords = decode_chords(&ChordTemplates::triads(), chromagram.as_view(), ChordConfig::default())?;
/// assert_eq!(chords[0], Some(Chord::major(PitchClass::C)));
/// assert_eq!(chords[7], Some(Chord::minor(PitchClass::A)));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// [`ChordError::NonFiniteInput`] for a NaN or an infinity in the chromagram,
/// [`ChordError::NegativeInput`] for a negative value, and [`ChordError::TooLarge`] when frames
/// times states pass the bound above, before anything is allocated. Nothing is decoded then.
pub fn decode_chords<F: Real>(
    templates: &ChordTemplates,
    chromagram: GridView<'_, F, Class>,
    config: ChordConfig,
) -> Result<Vec<Option<Chord>>, ChordError> {
    let p = config.self_transition.get();
    let sharpness = config.sharpness.get();
    if chromagram.as_slice().iter().any(|v| !v.is_finite()) {
        return Err(ChordError::NonFiniteInput);
    }
    if chromagram.as_slice().iter().any(|&v| v < F::ZERO) {
        return Err(ChordError::NegativeInput);
    }
    let states = templates.states();
    let stay = Real::ln(p);
    let switch = Real::ln((1.0 - p) / f64::from(states - 1));
    let path = viterbi(
        StickyTransition::new(states, stay, switch),
        chromagram.frames().get(),
        |t, row: &mut [f64]| {
            let frame = chromagram.row(tutti_spectrum::FrameIndex::new(t));
            templates.scores(frame, row)?;
            row.iter_mut().for_each(|s| *s *= sharpness);
            Ok(())
        },
    )
    .map_err(|error| match error {
        ViterbiError::TooLarge { frames, states } => ChordError::TooLarge { frames, states },
        ViterbiError::Emission { error, .. } => error,
    })?;
    Ok(path
        .into_iter()
        .map(|state| templates.chord(state))
        .collect())
}

#[cfg(test)]
mod tests;
