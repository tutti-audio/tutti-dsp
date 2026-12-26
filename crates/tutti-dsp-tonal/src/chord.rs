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

/// The reason a [`ChordTemplates`] could not be built or used.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ChordError {
    /// The table has no chord shape.
    #[error("a table of no chord shapes")]
    NoShapes,
    /// The chord shape at this index has no note.
    #[error("chord shape {0} has no pitch class")]
    EmptyShape(usize),
    /// There are too many shapes to number their chords with a `u16`.
    #[error("{0} chord shapes are more states than a u16 counts")]
    TooManyShapes(usize),
    /// The slice for the scores is not [`states`](ChordTemplates::states) long.
    #[error("{found} scores asked for {states} states")]
    ScoresLength {
        /// The number of states.
        states: usize,
        /// The length given.
        found: usize,
    },
    /// Decoding would need more memory than
    /// [`MAX_BACK_POINTERS`](tutti_dsp_analysis::MAX_BACK_POINTERS) allows: two bytes for each
    /// frame and state.
    #[error("{frames} frames of {states} chord states need more back pointers than a decode keeps")]
    TooLarge {
        /// The frames of the chromagram.
        frames: usize,
        /// The states of the table.
        states: usize,
    },
    /// A chroma value is NaN or infinite.
    #[error("the chromagram holds a NaN or an infinity")]
    NonFiniteInput,
    /// A chroma value is negative, which an amount of energy cannot be.
    #[error("the chromagram holds a negative value")]
    NegativeInput,
}

/// The chords to listen for, as a table of shapes.
///
/// A *shape* is a set of notes counted from the chord's *root*, the note the chord is named after.
/// A major triad is the root and the notes 4 and 7 semitones above it. Each shape is tried on all
/// twelve roots.
///
/// # Examples
///
/// Adding a shape adds a kind of chord. Here, a suspended fourth (0, 5 and 7):
///
/// ```
/// use tutti_dsp_tonal::ChordTemplates;
/// use tutti_music::{PitchClass, PitchClassSet};
///
/// let triads = ChordTemplates::triads();
/// // Major and minor on 12 roots, and "no chord".
/// assert_eq!(triads.states(), 25);
///
/// let mut shapes = triads.shapes().to_vec();
/// shapes.push([0, 5, 7].map(PitchClass::from_semitones_above_c).into_iter().collect::<PitchClassSet>());
/// let more = ChordTemplates::new(&shapes, triads.no_chord())?;
/// assert_eq!(more.states(), 37);
/// # Ok::<(), tutti_dsp_tonal::ChordError>(())
/// ```
///
/// # States
///
/// Each shape on each root is one *state*, and one more state means "no chord". State
/// `12 * shape + root` is the shape on that root, counted from C, and "no chord" is the last.
///
/// # No chord
///
/// "No chord" has a fixed score in a frame with pitch, and 1 in a silent frame. A chord must match
/// better than that score to be named.
///
/// With the triads and their score of 0.85, a single note matches at most `1/sqrt(3) = 0.577`, and
/// a bare fifth or third `sqrt(2/3) = 0.816`. Neither names a chord, as they have no root or mode.
/// A triad whose third is at 0.15 of the others still does, at 0.87.
///
/// # Algorithm
///
/// A frame's score for a shape is the cosine similarity of its chroma with the shape's notes.
/// Matching a pitch class profile against chord shapes is the approach of Fujishima, "Realtime
/// chord recognition of musical sound: a system using Common Lisp Music", *ICMC* 1999. The cosine
/// score is this crate's choice.
///
/// # Serde
///
/// With the `serde` feature a table saves as its `shapes` and `no_chord` score. It is read back
/// through [`new`](Self::new), so what `new` refuses is refused.
#[derive(Debug, Clone, PartialEq)]
pub struct ChordTemplates {
    shapes: Vec<PitchClassSet>,
    no_chord: Normalized,
}

impl ChordTemplates {
    /// Returns a table of the major and minor triads, with a "no chord" score of 0.85.
    ///
    /// This allocates. See [`ChordTemplates`](Self#examples) for an example.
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

    /// Creates a table of `shapes`, where `no_chord` is the score a frame must beat to be named a
    /// chord.
    ///
    /// In each shape, bit 0 is the root. This allocates. See [`ChordTemplates`](Self#examples) for
    /// an example.
    ///
    /// # Errors
    ///
    /// - [`ChordError::NoShapes`] for an empty table.
    /// - [`ChordError::EmptyShape`] for a shape with no note.
    /// - [`ChordError::TooManyShapes`] if the states do not fit a `u16`.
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

    /// Returns the chord shapes, counted from the root.
    #[must_use]
    pub fn shapes(&self) -> &[PitchClassSet] {
        &self.shapes
    }

    /// Returns the score of "no chord" in a frame with pitch.
    #[must_use]
    pub fn no_chord(&self) -> Normalized {
        self.no_chord
    }

    /// Returns the number of states: twelve for each shape, and one for "no chord".
    #[must_use]
    pub fn states(&self) -> u16 {
        // `new` bounds the count by `u16`.
        (self.shapes.len() * 12 + 1) as u16
    }

    /// Returns the chord of `state`, with the root as its lowest note.
    ///
    /// Returns `None` for "no chord", the last state, and for any number past it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_tonal::ChordTemplates;
    /// use tutti_music::{Chord, PitchClass};
    ///
    /// let triads = ChordTemplates::triads();
    /// assert_eq!(triads.chord(0), Some(Chord::major(PitchClass::C)));
    /// assert_eq!(triads.chord(12 + 9), Some(Chord::minor(PitchClass::A)));
    /// assert_eq!(triads.chord(24), None);
    /// ```
    #[must_use]
    pub fn chord(&self, state: u16) -> Option<Chord> {
        let state = usize::from(state);
        let shape = *self.shapes.get(state / 12)?;
        Some(Chord::new(
            PitchClass::from_semitones_above_c((state % 12) as u8),
            shape,
        ))
    }

    /// Writes how well `chroma` matches each state to `scores`, in state order.
    ///
    /// The last is the "no chord" score. A silent frame, or one with a NaN or an infinity, scores 1
    /// for "no chord" and 0 for the rest.
    ///
    /// This does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`ChordError::ScoresLength`] if `scores` is not [`states`](Self::states) long.
    ///
    /// # Examples
    ///
    /// A frame with exactly C, E and G matches C major perfectly:
    ///
    /// ```
    /// use tutti_dsp_tonal::ChordTemplates;
    /// use tutti_spectrum::Spectrum;
    ///
    /// let c_major = [1.0f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    /// let mut scores = [0.0; 25];
    /// ChordTemplates::triads().scores(Spectrum::of_classes(&c_major), &mut scores)?;
    /// assert!((scores[0] - 1.0).abs() < 1e-12);
    /// assert_eq!(scores[24], 0.85);
    /// # Ok::<(), tutti_dsp_tonal::ChordError>(())
    /// ```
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

/// How likely a chord is to last from one frame to the next: from 0.001 to 0.999, 0.9 by default.
///
/// A higher value keeps a chord through short disturbances. At `1 / states` each frame is judged on
/// its own.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.001, max = 0.999, neutral = 0.9))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct SelfTransition(f64);

/// How much a frame's own score counts against the habit of staying: from 0.01 to 100, 8 by
/// default.
///
/// The limit keeps the scores summed over all frames within what `f64` can tell apart.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.01, max = 100.0, neutral = 8.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Sharpness(f64);

/// How much [`decode_chords`] smooths.
///
/// # Examples
///
/// ```
/// use tutti_dsp_tonal::ChordConfig;
///
/// let config = ChordConfig::default();
/// assert_eq!((config.self_transition.get(), config.sharpness.get()), (0.9, 8.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChordConfig {
    /// The probability of staying in a state from one frame to the next.
    pub self_transition: SelfTransition,
    /// How much a frame's own score counts.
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

/// Returns the chord of each frame of a chromagram, or `None` where there is none.
///
/// Judging each frame alone would flicker. Instead, one sequence of chords is chosen for all
/// frames, in which changing chord has a price. With the default settings and the triads, a chord
/// must last about three frames to be kept.
///
/// # Examples
///
/// Four frames of C major, then four of A minor:
///
/// ```
/// use tutti_dsp_tonal::{ChordConfig, ChordTemplates, decode_chords};
/// use tutti_music::{Chord, PitchClass};
/// use tutti_spectrum::{ColumnCount, Grid};
///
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
/// # Algorithm
///
/// A Viterbi search finds the best sequence of states. Each frame scores a state at
/// `sharpness * score`. The path stays in a state with probability
/// [`self_transition`](ChordConfig::self_transition), and the rest is shared evenly among the
/// others. How long a chord must last in seconds therefore depends on the time between frames.
///
/// Mauch and Dixon, "Simultaneous estimation of chords and musical context from audio", *IEEE
/// Transactions on Audio, Speech, and Language Processing* 18(6), 2010, Sec. IV, also decode chords
/// by Viterbi, over a far richer model. The model here is this crate's own.
///
/// No noise floor is removed from the chroma first, so a chord over a broad floor scores lower. The
/// result does not depend on the chroma's level.
///
/// # Time and memory
///
/// The search takes time proportional to frames times states ([`StickyTransition`]). It keeps two
/// bytes for each frame and state, up to
/// [`MAX_BACK_POINTERS`](tutti_dsp_analysis::MAX_BACK_POINTERS) (256 MiB): about 5 million frames
/// of the triads, or 2000 of the largest table. Each frame's scores are shifted so that the best is
/// 0, so a long input loses no precision. It allocates, so run it off the audio thread.
///
/// # Errors
///
/// - [`ChordError::NonFiniteInput`] for a NaN or an infinity.
/// - [`ChordError::NegativeInput`] for a negative value.
/// - [`ChordError::TooLarge`] past the memory limit, before anything is allocated.
///
/// Nothing is decoded then.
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
