//! What the states of a runner carry from a design it no longer runs, for its tail.

use core::cell::Cell;

use tutti_units::{Db, Real, Samples, Tail};

/// Half the floor, as 20 log10(2) dB: what the states give and what later input adds each stay under
/// half, so their sum stays under the floor.
const HALF_DB: f64 = 6.020_599_913_279_624;

/// How many comparisons of the input's peak run side by side.
const WAYS: usize = 8;

/// What a runner of sections keeps since its states were last all 0, for its tail after its
/// coefficients have changed: the largest input, whether the coefficients have differed from the
/// ones it runs now, and the figure the states gave when it was last worked out.
///
/// A design's tail bounds what that design makes of an input. States other coefficients made can
/// ring past it, so a runner asks them too ([`Section::state_tail`](crate::Section::state_tail) of
/// each, or [`bound_tail`](crate::bound_tail) of a structure of them).
#[derive(Clone, Debug, Default)]
pub struct Carried {
    peak: f64,
    changed: bool,
    frames: u64,
    /// The figure from the states for one floor, and the frames processed when it was worked out.
    asked: Cell<Option<(Db, u64, Tail)>>,
}

impl Carried {
    /// The coefficients are no longer those the states were made with.
    pub fn change(&mut self) {
        // States no input has reached carry nothing, and the figure is asked of them only once
        // `changed` is set.
        if self.peak > 0.0 {
            self.changed = true;
            self.asked.set(None);
        }
    }

    /// The states are all 0 again, as after a reset.
    pub fn forget(&mut self) {
        self.peak = 0.0;
        self.changed = false;
        self.asked.set(None);
    }

    /// Counts a block about to run over states that are all 0 or not (`at_rest`).
    pub fn block(&mut self, at_rest: bool, frames: Samples) {
        if at_rest {
            self.forget();
        }
        self.frames = self.frames.wrapping_add(frames.get() as u64);
    }

    /// Counts the input of one channel of the block. A NaN or an infinity is not a peak: the runner
    /// resets the states it reaches.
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
    }

    /// The tail to `floor`: `design`'s own where the states were all made with the coefficients in
    /// force, and otherwise the longer of `design`'s and of what is left of the figure `states` gives
    /// for an output level, both at half the floor.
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
        let (at, figure) = match self.asked.get() {
            Some((asked, at, figure)) if asked == floor => (at, figure),
            _ => {
                let level = half.to_amplitude().get() * self.peak;
                let figure = states(level);
                self.asked.set(Some((floor, self.frames, figure)));
                (self.frames, figure)
            }
        };
        let since = usize::try_from(self.frames.wrapping_sub(at)).unwrap_or(usize::MAX);
        let left = match figure {
            Tail::Finite(frames) if frames.get() > since => {
                Tail::Finite(Samples::new(frames.get() - since))
            }
            Tail::Finite(_) => Tail::None,
            other => other,
        };
        design(half).max(left)
    }
}

#[cfg(test)]
mod tests;
