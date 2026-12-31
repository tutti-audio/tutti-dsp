//! What the states of a runner carry from a design it no longer runs, for its tail.

use core::cell::Cell;

use tutti_units::{Db, Real, Samples, Tail};

/// Half the floor, as 20 log10(2) dB: what the states give and what later input adds each stay
/// under half, so their sum stays under the floor.
const HALF_DB: f64 = 6.020_599_913_279_624;

/// How many comparisons of the input's peak run side by side.
const WAYS: usize = 8;

/// Tracks what old filter states can still give after the design changed, for a tail.
///
/// You need this only if you write your own block runner around sections and want its tail to stay
/// correct. [`Filter`](crate::Filter) already does it.
///
/// A design's tail bounds what that design makes of an input. States made by other coefficients can
/// ring longer.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::Carried;
/// use tutti_units::{Db, Samples, Tail};
///
/// let mut carried = Carried::default();
/// let floor = Db::new(-60.0);
/// let design = |_: Db| Tail::Finite(Samples::new(10));
/// let states = |_level: f64| Tail::Finite(Samples::new(500));
///
/// carried.block(true, Samples::new(64)); // a block that starts from silence
/// carried.input(&[1.0_f32; 64]);
/// assert_eq!(carried.tail(floor, design, states), Tail::Finite(Samples::new(10)));
///
/// carried.change(); // the design is retargeted
/// assert_eq!(carried.tail(floor, design, states), Tail::Finite(Samples::new(500)));
/// ```
#[derive(Clone, Debug, Default)]
pub struct Carried {
    peak: f64,
    changed: bool,
    /// The frames processed since the last input that was not 0.
    silent_frames: u64,
    /// The length of the block being counted, for `silent_frames`.
    block_length: u64,
    /// The figure from the states for one floor, counted from the last sound.
    asked: Cell<Option<(Db, Tail)>>,
}

impl Carried {
    /// Records that the coefficients are no longer those that made the states.
    ///
    /// See [`Carried`] for an example.
    pub fn change(&mut self) {
        // States no input has reached carry nothing, and the figure is asked of them only once
        // `changed` is set.
        if self.peak > 0.0 {
            self.changed = true;
            self.asked.set(None);
        }
    }

    /// Records that every state is zero again, as after a reset.
    pub fn forget(&mut self) {
        self.peak = 0.0;
        self.changed = false;
        self.asked.set(None);
    }

    /// Counts a block about to be processed. `at_rest` says whether every state is zero.
    ///
    /// See [`Carried`] for an example.
    pub fn block(&mut self, at_rest: bool, frames: Samples) {
        if at_rest {
            self.forget();
        }
        self.block_length = frames.get() as u64;
        self.silent_frames = self.silent_frames.saturating_add(self.block_length);
    }

    /// Records the input of one channel of the block, whole. NaN and infinity are not counted.
    ///
    /// See [`Carried`] for an example.
    pub fn input<F: Real>(&mut self, x: &[F]) {
        let larger = |peak: F, v: F| if v.abs() > peak { v.abs() } else { peak };
        let (chunks, rest) = x.as_chunks::<WAYS>();
        let mut peak = rest.iter().copied().fold(F::ZERO, larger);
        // A short block, a filter run frame by frame, takes no side by side comparisons.
        if !chunks.is_empty() {
            let mut peaks = [F::ZERO; WAYS];
            for chunk in chunks {
                for (p, &v) in peaks.iter_mut().zip(chunk) {
                    *p = larger(*p, v);
                }
            }
            peak = peaks.into_iter().fold(peak, larger);
        }
        let peak: f64 = peak.into();
        if peak > self.peak && peak <= f64::MAX {
            self.peak = peak;
        }
        // Looked for from the end, so sound costs a few comparisons. Sound also makes new states,
        // which a figure already worked out has not counted.
        if let Some(last) = x.iter().rposition(|&v| v != F::ZERO) {
            let since = self.block_length.saturating_sub(last as u64 + 1);
            self.silent_frames = self.silent_frames.min(since);
            self.asked.set(None);
        }
    }

    /// Returns the tail to `floor`, counted from the frame the input fell silent.
    ///
    /// A skipper counts the silence from the last sound or change of settings, which is no earlier,
    /// so the figure is long enough for it.
    ///
    /// With no change since the states were zero, it is `design`'s own answer. Otherwise it is the
    /// longer of two, each at half the floor: `design`'s, and the answer `states` gives for an
    /// output level, which counts from the states as they are, after the silent frames so far.
    ///
    /// See [`Carried`] for an example.
    pub fn tail(
        &self,
        floor: Db,
        design: impl FnOnce(Db) -> Tail,
        states: impl FnOnce(f64) -> Tail,
    ) -> Tail {
        if !self.changed {
            return design(floor);
        }
        let half = Db::new(floor.get() - HALF_DB);
        let whole = match self.asked.get() {
            Some((asked, whole)) if asked == floor => whole,
            _ => {
                let level = half.to_amplitude().get() * self.peak;
                let silent = usize::try_from(self.silent_frames).unwrap_or(usize::MAX);
                let whole = match states(level) {
                    Tail::Finite(frames) => {
                        Tail::Finite(Samples::new(frames.get().saturating_add(silent)))
                    }
                    other => other,
                };
                self.asked.set(Some((floor, whole)));
                whole
            }
        };
        design(half).max(whole)
    }
}

#[cfg(test)]
mod tests;
