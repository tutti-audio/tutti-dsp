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
    frames: u64,
    /// The figure from the states for one floor, and the frames processed when it was worked out.
    asked: Cell<Option<(Db, u64, Tail)>>,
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
        self.frames = self.frames.wrapping_add(frames.get() as u64);
    }

    /// Records the input of one channel of the block. NaN and infinity are not counted.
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
    }

    /// Returns the tail to `floor`.
    ///
    /// With no change since the states were zero, it is `design`'s own answer. Otherwise it is the
    /// longer of two, each at half the floor: `design`'s, and what is left of the answer `states`
    /// gives for an output level.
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
