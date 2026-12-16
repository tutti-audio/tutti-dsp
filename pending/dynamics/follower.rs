//! [`Follower`]: a one-pole smoother with separate attack and release times.

use tutti_units::{Ballistics, Real, SampleRate};

use crate::{OnePole, OnePoleState};

/// An envelope follower: a one-pole smoother with one time constant when its target is above the
/// value (the attack) and another when it is below (the release), as in a level meter (see
/// IEC 60268-10) or a compressor's level detector.
///
/// # Examples
///
/// ```
/// use tutti_dsp_dynamics::Follower;
/// use tutti_dsp_section::OnePoleState;
/// use tutti_units::{Ballistics, SampleRate, Seconds};
///
/// let times = Ballistics::new(Seconds::new(0.001), Seconds::new(0.1)).unwrap();
/// let follower = Follower::<f32>::new(times, SampleRate::HZ_48000);
/// let mut level = OnePoleState::ZERO;
/// // A burst of loudness is followed up quickly and let go slowly.
/// let up = follower.step(&mut level, 1.0);
/// let down = follower.step(&mut level, 0.0);
/// // One frame of a 100 ms release is a small step, here under 2% of the value.
/// assert!(up > 0.0 && up - down < 0.02 * up);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Follower<F> {
    attack: OnePole<F>,
    release: OnePole<F>,
}

impl<F: Real> Follower<F> {
    /// A follower that never moves the value, for a field that is set before use.
    /// [`new`](Self::new) builds a working one.
    pub const HOLD: Self = Self {
        attack: OnePole::HOLD,
        release: OnePole::HOLD,
    };

    /// Returns the follower with the attack and release times of `times`, stepped once per frame
    /// at `rate`. A time of zero jumps to the target in that direction (see
    /// [`OnePole::from_time_constant`]).
    #[must_use]
    pub fn new(times: Ballistics, rate: SampleRate) -> Self {
        Self {
            attack: OnePole::from_time_constant(times.attack(), rate),
            release: OnePole::from_time_constant(times.release(), rate),
        }
    }

    /// Moves `state` one step toward `target` and returns the new value. The attack pole is used
    /// when `target` is above the value, the release pole otherwise (including when they are
    /// equal).
    #[inline]
    pub fn step(&self, state: &mut OnePoleState<F>, target: F) -> F {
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
