use alloc::vec;
use alloc::vec::Vec;

use tutti_units::Real;

/// The rules for moving from one state to the next in a [`viterbi()`] search.
///
/// [`StickyTransition`] and [`BandedTransition`] are the two ready ones. Implement this for other
/// rules.
///
/// # Examples
///
/// See [`viterbi()`](viterbi#examples) for a search with one.
pub trait Transition<F: Real> {
    /// Returns the number of states.
    fn states(&self) -> u16;

    /// Finds the best way into each state from the scores of the frame before.
    ///
    /// For each state `s`, write into `via[s]` the largest `score[p] + log P(p -> s)` over all
    /// states `p`, and that `p` into `from[s]`. The three slices are [`states`](Self::states) long.
    /// On a tie, take the `p` your rules name first.
    fn advance(&mut self, score: &[F], via: &mut [F], from: &mut [u16]);
}

/// The most frames times states a [`viterbi()`] search takes: 2^27, using 256 MiB.
pub const MAX_BACK_POINTERS: usize = 1 << 27;

/// The reason a [`viterbi()`] search stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ViterbiError<E> {
    /// The decode needs more back pointers than [`MAX_BACK_POINTERS`].
    #[error(
        "{frames} frames of {states} states need more than the {MAX_BACK_POINTERS} back pointers a decode keeps"
    )]
    /// Frames times states is more than [`MAX_BACK_POINTERS`].
    TooLarge {
        /// The frames asked for.
        frames: usize,
        /// The number of states.
        states: usize,
    },
    /// Your `emission` function failed. No later frame was asked for.
    #[error("the emission failed at frame {frame}: {error}")]
    Emission {
        /// The frame it failed at.
        frame: usize,
        /// Its error.
        error: E,
    },
}

/// Returns the most likely sequence of states, one for each frame (Viterbi, 1967).
///
/// Use it when each frame alone is uncertain, but changes between frames are rare or small. Each
/// frame gives every state a score, and a [`Transition`] gives each move a score. The result is the
/// path with the largest total.
///
/// `emission(frame, row)` fills `row` with the score of each state at that frame. Scores are
/// logarithms, so larger is likelier. `row` is [`states`](Transition::states) long. Each frame's
/// scores are shifted so that the best is 0, which keeps them exact over any number of frames.
///
/// With fewer than two states the path is all 0, and no frames give an empty path. It allocates two
/// bytes for each frame and state, so keep it off the audio thread.
///
/// # Choosing the rules
///
/// - [`StickyTransition`]: one score for staying and one for any change. A frame takes time
///   proportional to the states.
/// - [`BandedTransition`]: states are pitches, which move a few steps at a time. A frame takes time
///   `states * layers * (2 * half_width + 1)`.
///
/// # Errors
///
/// - [`ViterbiError::TooLarge`] past [`MAX_BACK_POINTERS`], before anything is allocated.
/// - [`ViterbiError::Emission`] for the first `emission` that fails.
///
/// # Examples
///
/// The middle frame slightly prefers state 1, but not by enough to pay for two changes:
///
/// ```
/// use tutti_dsp_analysis::{StickyTransition, viterbi};
///
/// let rows = [[0.0, -1.0], [-0.5, 0.0], [0.0, -1.0]];
/// let path = viterbi(StickyTransition::new(2, 0.0, -2.0), 3, |t, row| {
///     row.copy_from_slice(&rows[t]);
///     Ok::<(), std::convert::Infallible>(())
/// })?;
/// assert_eq!(path, [0, 0, 0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn viterbi<F: Real, T: Transition<F>, E>(
    mut transition: T,
    frames: usize,
    mut emission: impl FnMut(usize, &mut [F]) -> Result<(), E>,
) -> Result<Vec<u16>, ViterbiError<E>> {
    let states = usize::from(transition.states());
    fits(frames, states)?;
    if frames == 0 {
        return Ok(Vec::new());
    }
    if states < 2 {
        return Ok(vec![0; frames]);
    }
    let fail = |frame, error| ViterbiError::Emission { frame, error };
    let mut score = vec![F::ZERO; states];
    let mut via = vec![F::ZERO; states];
    let mut row = vec![F::ZERO; states];
    emission(0, &mut score).map_err(|error| fail(0, error))?;
    let mut back = vec![0u16; frames * states];
    for t in 1..frames {
        transition.advance(&score, &mut via, &mut back[t * states..(t + 1) * states]);
        emission(t, &mut row).map_err(|error| fail(t, error))?;
        let mut best = -F::MAX;
        for s in 0..states {
            score[s] = via[s] + row[s];
            best = best.max(score[s]);
        }
        for s in &mut score {
            *s -= best;
        }
    }

    let mut state = (0..states).fold(0, |b, s| if score[s] > score[b] { s } else { b });
    let mut path = vec![0u16; frames];
    for t in (0..frames).rev() {
        path[t] = state as u16;
        state = usize::from(back[t * states + state]);
    }
    Ok(path)
}

/// `Ok` when `frames * states` (at least `frames`) back pointers are within the cap.
fn fits<E>(frames: usize, states: usize) -> Result<(), ViterbiError<E>> {
    match frames.checked_mul(states.max(1)) {
        Some(cells) if cells <= MAX_BACK_POINTERS => Ok(()),
        _ => Err(ViterbiError::TooLarge { frames, states }),
    }
}

/// Rules with one score for staying in a state and another for moving to any other.
///
/// A tie keeps the state, then takes the lower one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StickyTransition<F> {
    states: u16,
    stay: F,
    switch: F,
}

impl<F: Real> StickyTransition<F> {
    /// Creates rules for `states` states, adding `stay` to a path that stays and `switch` to one
    /// that changes.
    ///
    /// A state never counts as a change to itself, even if `switch` is above `stay`.
    ///
    /// # Examples
    ///
    /// With free changes, each frame takes its own best state:
    ///
    /// ```
    /// use tutti_dsp_analysis::{StickyTransition, viterbi};
    ///
    /// let free = StickyTransition::new(2, 0.0, 0.0);
    /// let path = viterbi(free, 3, |t, row: &mut [f64]| {
    ///     row.fill(0.0);
    ///     row[t % 2] = 1.0;
    ///     Ok::<(), std::convert::Infallible>(())
    /// })?;
    /// assert_eq!(path, [0, 1, 0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn new(states: u16, stay: F, switch: F) -> Self {
        Self {
            states,
            stay,
            switch,
        }
    }
}

impl<F: Real> Transition<F> for StickyTransition<F> {
    fn states(&self) -> u16 {
        self.states
    }

    fn advance(&mut self, score: &[F], via: &mut [F], from: &mut [u16]) {
        let (stay, switch) = (self.stay, self.switch);
        // The two best states, so a state can take the best of the others.
        let (mut top, mut second) = (0usize, usize::MAX);
        for s in 1..score.len() {
            if score[s] > score[top] {
                (top, second) = (s, top);
            } else if second == usize::MAX || score[s] > score[second] {
                second = s;
            }
        }
        for s in 0..score.len() {
            let other = if s == top { second } else { top };
            let (p, v) = if score[s] + stay >= score[other] + switch {
                (s, score[s] + stay)
            } else {
                (other, score[other] + switch)
            };
            from[s] = p as u16;
            via[s] = v;
        }
    }
}

/// The reason a [`BandedTransition`] cannot be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum BandedTransitionError {
    /// There are no pitches.
    #[error("a model of no pitches")]
    NoPitches,
    /// There are no layers.
    #[error("a model of no layers")]
    NoLayers,
    /// Pitches times layers does not fit a `u16`.
    #[error("{pitches} pitches in {layers} layers are more states than a u16 counts")]
    TooManyStates {
        /// The pitches asked for.
        pitches: u16,
        /// The layers asked for.
        layers: u16,
    },
}

/// Rules for states that are pitches, which move only a few steps at a time.
///
/// The states are `pitches` steps in each of `layers` layers, state `layer * pitches + pitch`.
/// Layers can stand for voiced and unvoiced, say. A move changes the pitch by at most `half_width`
/// steps and may change the layer.
///
/// The score of a move is `stay` or `switch` for the layer, plus the logarithm of a triangular
/// weight `half_width + 1 - |pitch' - pitch|`, scaled so the weights from one pitch add to 1. All
/// probabilities from a state add to 1 when `exp(stay) + (layers - 1) * exp(switch) = 1`. A tie
/// takes the lower layer, then the lower pitch.
#[derive(Debug, Clone, PartialEq)]
pub struct BandedTransition<F> {
    pitches: u16,
    layers: u16,
    half_width: u16,
    stay: F,
    switch: F,
    /// `ln` of the triangular weight at each pitch distance `0..=half_width`.
    log_weight: Vec<F>,
    /// `ln` of the sum of weights over the on-grid targets of each pitch.
    log_norm: Vec<F>,
}

impl<F: Real> BandedTransition<F> {
    /// Creates the rules for `pitches` pitches in `layers` layers.
    ///
    /// # Errors
    ///
    /// [`BandedTransitionError::NoPitches`] or [`BandedTransitionError::NoLayers`] for a count of
    /// 0, and [`BandedTransitionError::TooManyStates`] if the states do not fit a `u16`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_analysis::{BandedTransition, BandedTransitionError};
    ///
    /// let rules = BandedTransition::<f64>::triangular(100, 2, 5, 0.0, -4.0);
    /// assert!(rules.is_ok());
    /// let refused = BandedTransition::<f64>::triangular(0, 2, 5, 0.0, -4.0);
    /// assert_eq!(refused, Err(BandedTransitionError::NoPitches));
    /// ```
    pub fn triangular(
        pitches: u16,
        layers: u16,
        half_width: u16,
        stay: F,
        switch: F,
    ) -> Result<Self, BandedTransitionError> {
        if pitches == 0 {
            return Err(BandedTransitionError::NoPitches);
        }
        if layers == 0 {
            return Err(BandedTransitionError::NoLayers);
        }
        pitches
            .checked_mul(layers)
            .ok_or(BandedTransitionError::TooManyStates { pitches, layers })?;
        // The weights `1, 2, .. half_width + 1` from the widest distance in.
        let mut weight = vec![F::ONE; usize::from(half_width) + 1];
        for d in (0..usize::from(half_width)).rev() {
            weight[d] = weight[d + 1] + F::ONE;
        }
        let log_weight: Vec<F> = weight.iter().map(|w| w.ln()).collect();
        let log_norm = (0..pitches)
            .map(|p| {
                let lo = p.saturating_sub(half_width);
                let hi = p.saturating_add(half_width).min(pitches - 1);
                (lo..=hi)
                    .map(|q| weight[usize::from(p.abs_diff(q))])
                    .fold(F::ZERO, |a, b| a + b)
                    .ln()
            })
            .collect();
        Ok(Self {
            pitches,
            layers,
            half_width,
            stay,
            switch,
            log_weight,
            log_norm,
        })
    }

    /// Returns the score of moving from one state to another, or `None` if the pitches are too far
    /// apart.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_analysis::BandedTransition;
    ///
    /// let rules = BandedTransition::<f64>::triangular(100, 1, 1, 0.0, 0.0)?;
    /// // Weights 1, 2, 1 around pitch 50.
    /// assert!((rules.log_probability(50, 50).unwrap() - 0.5f64.ln()).abs() < 1e-12);
    /// assert_eq!(rules.log_probability(50, 52), None);
    /// # Ok::<(), tutti_dsp_analysis::BandedTransitionError>(())
    /// ```
    #[must_use]
    pub fn log_probability(&self, from: u16, to: u16) -> Option<F> {
        let (from_layer, from_pitch) = (from / self.pitches, from % self.pitches);
        let (to_layer, to_pitch) = (to / self.pitches, to % self.pitches);
        let distance = from_pitch.abs_diff(to_pitch);
        if distance > self.half_width {
            return None;
        }
        let layer = if from_layer == to_layer {
            self.stay
        } else {
            self.switch
        };
        Some(
            layer + self.log_weight[usize::from(distance)] - self.log_norm[usize::from(from_pitch)],
        )
    }
}

impl<F: Real> Transition<F> for BandedTransition<F> {
    fn states(&self) -> u16 {
        self.pitches * self.layers
    }

    fn advance(&mut self, score: &[F], via: &mut [F], from: &mut [u16]) {
        for to in 0..self.states() {
            let to_pitch = to % self.pitches;
            let lo = to_pitch.saturating_sub(self.half_width);
            let hi = to_pitch
                .saturating_add(self.half_width)
                .min(self.pitches - 1);
            let mut best = (to, -F::MAX);
            for layer in 0..self.layers {
                for pitch in lo..=hi {
                    let p = layer * self.pitches + pitch;
                    let Some(step) = self.log_probability(p, to) else {
                        continue;
                    };
                    let v = score[usize::from(p)] + step;
                    if v > best.1 {
                        best = (p, v);
                    }
                }
            }
            let (p, v) = best;
            from[usize::from(to)] = p;
            via[usize::from(to)] = v;
        }
    }
}

#[cfg(test)]
mod tests;
