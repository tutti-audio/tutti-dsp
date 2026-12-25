//! What a resonator has taken since it was last silent, for the tail after its loop has changed.

use core::cell::Cell;

use tutti_units::{Amplitude, Db, Tail};

/// Half the floor, as 20 log10(2) dB: what the state gives and what later input adds each stay under
/// half, so their sum stays under the floor.
const HALF_DB: f64 = 6.020_599_913_279_624;

/// The largest excitation since the state was last all 0, and whether the loop has changed since.
///
/// A tail worked out from a loop's controls bounds what that loop makes of an input. A state another
/// loop made, a longer decay or a lower loss, can ring past it: after a change the figure is also
/// asked of the state as it is, under the loop in force. Reading the state reads every stored frame,
/// so its figure is kept: it is from the frame it was worked out, so as frames run it is only longer
/// than it needs to be, and what a linear loop takes later is the loop's own figure's to cover.
#[derive(Clone, Debug, Default)]
pub(crate) struct Since {
    peak: f64,
    changed: bool,
    /// The figure of the state for one floor.
    asked: Cell<Option<(Db, Tail)>>,
}

impl Since {
    /// Counts a value of excitation. A NaN is no peak.
    #[inline]
    pub(crate) fn input(&mut self, x: f64) {
        let x = x.abs();
        if x > self.peak {
            self.peak = x;
        }
    }

    /// Drops the kept figure: something went into the state whose ring it does not bound. A linear
    /// loop's input needs no call, since what it rings adds to what the state already rang.
    #[inline]
    pub(crate) fn excite(&mut self) {
        *self.asked.get_mut() = None;
    }

    /// Counts a design of the loop, over a state that is all 0 or not (`at_rest`), that differs or
    /// not from the one before.
    pub(crate) fn design(&mut self, at_rest: bool, differs: bool) {
        if at_rest {
            self.forget();
        } else if differs {
            self.excite();
            self.changed |= self.peak > 0.0;
        }
    }

    pub(crate) fn forget(&mut self) {
        self.peak = 0.0;
        self.changed = false;
        self.excite();
    }

    pub(crate) fn changed(&self) -> bool {
        self.changed
    }

    /// The level of the output that is `floor` of the largest excitation.
    pub(crate) fn level(&self, floor: Db) -> Amplitude {
        Amplitude::clamped(floor.to_amplitude().get() * self.peak)
    }

    /// The tail to `floor` of the largest excitation: `design`'s own where the loop has not changed
    /// since the state was all 0, and otherwise the longer of `design`'s and of `state`'s, the
    /// figure of the state for an output level, both at half the floor.
    pub(crate) fn tail(
        &self,
        floor: Db,
        design: impl FnOnce(Db) -> Tail,
        state: impl FnOnce(Amplitude) -> Tail,
    ) -> Tail {
        if !self.changed {
            return design(floor);
        }
        let half = Self::half(floor);
        let kept = match self.asked.get() {
            Some((of, figure)) if of == floor => figure,
            _ => {
                let figure = state(self.level(half));
                // An unknown figure may be known at the next ask.
                if figure != Tail::Unknown {
                    self.asked.set(Some((floor, figure)));
                }
                figure
            }
        };
        design(half).max(kept)
    }

    /// Half of `floor`: what the state gives and what later input adds each stay under half, so
    /// their sum stays under the floor.
    pub(crate) fn half(floor: Db) -> Db {
        Db::new(floor.get() - HALF_DB)
    }
}

#[cfg(test)]
mod tests;
