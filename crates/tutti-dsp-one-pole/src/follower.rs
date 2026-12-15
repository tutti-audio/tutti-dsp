//! [`Follower`]: a quantity that moves toward a target by a one-pole step, at one rate growing and
//! another falling.

use tutti_units::Real;
use tutti_units::{SampleRate, Seconds};

use crate::{Pole, Smoothed};

/// The poles of an envelope follower: the attack's while the quantity rises toward its target and
/// the release's while it falls, the ballistics of a level meter (IEC 60268-10) or a compressor's
/// detector.
///
/// # Examples
///
/// ```
/// use tutti_dsp_one_pole::{Follower, Smoothed};
/// use tutti_units::{SampleRate, Seconds};
///
/// let rate = SampleRate::HZ_48000;
/// let follower = Follower::<f32>::of(Seconds::new(0.001), Seconds::new(0.1), rate);
/// let mut level = Smoothed::ZERO;
/// // A burst of loudness is followed up quickly and let go slowly.
/// let up = follower.step(&mut level, 1.0);
/// let down = follower.step(&mut level, 0.0);
/// assert!(up > 0.0 && up - down < 0.02 * up);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Follower<F> {
    attack: Pole<F>,
    release: Pole<F>,
}

impl<F: Real> Follower<F> {
    /// Holds: a pole that closes none of the gap, so a state stays where it is. What a bank that
    /// is not yet set starts with; [`of`](Self::of) replaces it before any frame runs.
    pub const NEUTRAL: Self = Self {
        attack: Pole::HOLD,
        release: Pole::HOLD,
    };

    /// The follower with the times `attack` and `release` at `rate`.
    ///
    /// The times may come straight from a control: one under 0 or NaN reads as 0 (instant) and
    /// an infinite one holds (coefficient 0), as [`Seconds::to_one_pole_coefficient`] says. A
    /// [`Ballistics`](tutti_units::Ballistics) is the same two times, already known to be valid:
    /// pass its `attack()` and `release()`.
    #[must_use]
    pub fn of(attack: Seconds, release: Seconds, rate: SampleRate) -> Self {
        Self {
            attack: Pole::of(attack, rate),
            release: Pole::of(release, rate),
        }
    }

    /// One step of `state` toward `target`, a per-sample value in `F`: at the attack's pole while
    /// the target is above the value and at the release's otherwise; returns the new value.
    #[inline]
    pub fn step(&self, state: &mut Smoothed<F>, target: F) -> F {
        let pole = if target > state.get() {
            self.attack
        } else {
            self.release
        };
        pole.step(state, target)
    }
}

#[cfg(test)]
mod tests;
