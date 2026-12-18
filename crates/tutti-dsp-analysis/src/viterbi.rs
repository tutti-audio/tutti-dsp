//! Viterbi decoding over a transition model.

use alloc::vec;
use alloc::vec::Vec;

use tutti_units::Real;

/// How a frame's scores turn into the best way into each state of the next.
///
/// A model has one boundary: for each state, the best predecessor and its
/// score after the move.
pub trait Transition<F: Real> {
    /// The number of states.
    fn states(&self) -> u16;

    /// For every state `s`, writes into `via[s]` the best `score[p] +
    /// log P(p -> s)` over predecessors `p` and into `from[s]` that `p`.
    /// `score`, `via` and `from` are `states()` long. A tie takes the
    /// predecessor the model names first in its own order.
    fn advance(&mut self, score: &[F], via: &mut [F], from: &mut [u16]);
}

/// The most back pointers (`frames * states`, two bytes each) a [`viterbi()`] decode keeps:
/// 2^27, which is 256 MiB. A decode over more is refused before it allocates.
pub const MAX_BACK_POINTERS: usize = 1 << 27;

/// What a [`viterbi()`] decode stops with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ViterbiError<E> {
    /// The decode needs more back pointers than [`MAX_BACK_POINTERS`].
    #[error(
        "{frames} frames of {states} states need more than the {MAX_BACK_POINTERS} back pointers a decode keeps"
    )]
    TooLarge {
        /// The frames asked for.
        frames: usize,
        /// The states of the model.
        states: usize,
    },
    /// The emission failed at `frame`; no later frame was asked for.
    #[error("the emission failed at frame {frame}: {error}")]
    Emission {
        /// The frame whose emission failed.
        frame: usize,
        /// Why.
        error: E,
    },
}

/// The best state path over `frames` frames (Viterbi, 1967), as one state per
/// frame, under `transition`.
///
/// The best state path through a sequence of frames, where each frame scores
/// every state by an emission and a [`Transition`] scores each move between
/// frames. [`viterbi()`] owns the search (the back pointers, the per-frame
/// shift of scores, the trace back); a model owns only how a frame's scores
/// turn into the best way into each state. Two models ship:
///
/// - [`StickyTransition`]: the path pays one cost to stay and another to switch
///   to any other state. Every switch costs the same, so the best predecessor
///   of a state is its own previous score or the best of the others, and a
///   frame takes time linear in the number of states.
/// - [`BandedTransition`]: states are pitches in layers, a move changes the
///   pitch by at most a half width with a triangular weight and may change the
///   layer. A frame takes time `states * layers * (2 * half_width + 1)`.
///
/// `emission(frame, row)` fills `row` (`transition.states()` long) with the
/// score of each state at `frame`, or fails; the decode stops at the first
/// failure, asks for no later frame and returns [`ViterbiError::Emission`]. Scores are log scores in the float `F` the search runs in, so a larger sum is a likelier path. Each frame's scores
/// are shifted so the best is zero, which keeps them exact over any number of
/// frames.
///
/// Fewer than two states have nothing to choose between and decode to state 0
/// throughout. No frames decode to an empty path. It allocates the table of
/// back pointers (`frames * states` of them, two bytes each) and the path, so
/// it is for the control or offline side, not the audio thread. The table is
/// at most [`MAX_BACK_POINTERS`] long; a decode over that is refused with
/// [`ViterbiError::TooLarge`] before anything is allocated or asked for.
///
/// # Errors
///
/// [`ViterbiError::TooLarge`] when `frames * states` (at least `frames`) passes
/// [`MAX_BACK_POINTERS`], and [`ViterbiError::Emission`] with the first
/// emission that fails.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::{StickyTransition, viterbi};
///
/// // Two states; the middle frame prefers state 1, but a switch costs more than that frame is
/// // worth.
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

/// Staying costs one log score and moving to any other state another.
///
/// A state never counts as one of the "other" states of itself, so a `switch`
/// above `stay` does not let a state switch into itself. A tie takes the state
/// that stays, then the lower state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StickyTransition<F> {
    states: u16,
    stay: F,
    switch: F,
}

impl<F: Real> StickyTransition<F> {
    /// `states` states; `stay` is added to a state's score when the path
    /// remains in it and `switch` when it moves to any other state.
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

/// What a [`BandedTransition`] refuses to be built as.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum BandedTransitionError {
    /// No pitch positions.
    #[error("a model of no pitches")]
    NoPitches,
    /// No layers.
    #[error("a model of no layers")]
    NoLayers,
    /// More states than the `u16` a state is counted in.
    #[error("{pitches} pitches in {layers} layers are more states than a u16 counts")]
    TooManyStates {
        /// The pitches asked for.
        pitches: u16,
        /// The layers asked for.
        layers: u16,
    },
}

/// States that are `pitches` positions in each of `layers` layers (state
/// `layer * pitches + pitch`), where a move changes the pitch by at most
/// `half_width` positions and may change the layer.
///
/// The probability of `(layer, pitch)` to `(layer', pitch')` is the layer
/// term (`stay` when the layer is kept, `switch` for each other layer, log
/// scores) times the pitch term: a triangular weight `half_width + 1 -
/// |pitch' - pitch|` over the targets that are on the grid, normalised so the
/// pitch terms of a row sum to 1. A row of the matrix therefore sums to 1
/// when `exp(stay) + (layers - 1) * exp(switch) = 1`. A tie takes the lower
/// layer, then the lower pitch.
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
    /// The model over `pitches` positions in `layers` layers.
    ///
    /// # Errors
    ///
    /// [`BandedTransitionError::NoPitches`] or [`BandedTransitionError::NoLayers`] for a count of
    /// zero, and [`BandedTransitionError::TooManyStates`] when `pitches * layers` does not fit a
    /// `u16`.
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

    /// The log probability of the move `from -> to`, or `None` when `to` is
    /// farther than the half width in pitch (probability zero).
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
