//! [`PickComb`]: the feedforward comb that puts the pluck at a position along the string.

use tutti_dsp_delay_line::DelayLine;
use tutti_units::{Hz, Normalized, Real, SampleRate, Samples};

use crate::tuning::{LowestPitch, period};

/// The pick-position comb `H(z) = 1 - z^-m`, `m = floor(beta N + 1/2)` frames (Julius O. Smith,
/// *Physical Audio Signal Processing*, "Extended Karplus-Strong Algorithm"), where `N` is the
/// string's period in frames and `beta` the pick position as a fraction of the string.
///
/// A string plucked at `beta` of its length has no energy in the modes that have a node there. The
/// comb removes them from the excitation: `|H(w)| = 2 |sin(m w / 2)|`, which is zero at every
/// multiple of `fs / m`, so with `beta N` a whole number of frames the harmonics numbered
/// `k / beta` (`k = 1, 2, ...`, those that are whole) are nulls, and harmonic `h` is scaled by
/// `2 |sin(pi h beta)|`. The comb goes in front of a string: it takes the burst, impulse or noise
/// that excites it, and its output is the excitation.
///
/// The delay is limited to between one frame and the period of the lowest pitch. Only
/// [`new`](Self::new) allocates, a line as long as the loop of that lowest pitch.
///
/// # Examples
///
/// A pick a quarter of the way along a string of 96 frames takes a comb of 24 frames, so
/// harmonics 4 and 8 are gone and the rest are scaled by `2 sin(pi h / 4)`:
///
/// ```
/// use tutti_dsp_waveguide::{LowestPitch, PickComb};
/// use tutti_units::{Hz, Normalized, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let mut comb = PickComb::<f64>::new(LowestPitch::DEFAULT, rate);
/// comb.retarget(Normalized::new(0.25).unwrap(), Hz::new(500.0));
/// assert_eq!(comb.delay().get(), 24);
/// let mut y = vec![0.0; 96];
/// y[0] = 1.0;
/// comb.process(&mut y);
/// assert_eq!((y[0], y[24]), (1.0, -1.0));
/// ```
#[derive(Clone, Debug)]
pub struct PickComb<F> {
    rate: SampleRate,
    lowest: LowestPitch,
    line: DelayLine<F>,
    delay: usize,
}

impl<F: Real> PickComb<F> {
    /// The position of a new comb, a fifth of the way along.
    const DEFAULT_POSITION: Normalized = Normalized::new(0.2).unwrap();

    /// Creates a comb at the position 1/5 of the string, for a string at 220 Hz, whose delay goes up
    /// to the period of `lowest` at `rate`. Allocates a delay line as long as that period, so call
    /// it when setting up and not from a real-time audio callback.
    #[must_use]
    pub fn new(lowest: LowestPitch, rate: SampleRate) -> Self {
        let longest = lowest.longest_period(rate).get();
        let capacity = <f64 as Real>::ceil(longest) as usize;
        let mut comb = Self {
            rate,
            lowest,
            line: DelayLine::new(Samples::new(capacity)),
            delay: 1,
        };
        comb.retarget(Self::DEFAULT_POSITION, Hz::new(220.0));
        comb
    }

    /// Takes the pick `position`, a fraction of the string from the nut (0 is the nut, 1 the bridge),
    /// for a string sounding `frequency`: the delay is `floor(position N + 1/2)` frames, `N` the
    /// period of that pitch (limited as the strings limit it to between the lowest pitch and `fs /
    /// 6`, and a frequency that is not finite and above zero is read as the lowest), and at least
    /// one frame. The line's content is kept.
    pub fn retarget(&mut self, position: Normalized, frequency: Hz) {
        let period = period(frequency, self.lowest, self.rate, 1);
        let delay = <f64 as Real>::floor(position.get() * period + 0.5) as usize;
        self.delay = delay.min(self.line.capacity().get()).max(1);
    }

    /// Returns the comb's delay in frames at the position and pitch last taken.
    #[must_use]
    pub fn delay(&self) -> Samples {
        Samples::new(self.delay)
    }

    /// Silences the comb. The delay is kept.
    pub fn reset(&mut self) {
        self.line.reset();
    }

    /// Returns whether the line holds only finite frames; asked at the end of a block, a `false` is
    /// answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.line.is_finite()
    }

    /// Processes one frame: `x - x[n - m]`.
    #[inline]
    pub fn tick(&mut self, x: F) -> F {
        self.line.push(x);
        x - self.line.read_whole(Samples::new(self.delay))
    }

    /// Runs `block` through the comb in place, and resets the comb if a NaN or an infinity reached
    /// its line: the block that wrote it is passed on, and the next one starts from silence.
    pub fn process(&mut self, block: &mut [F]) {
        for x in &mut *block {
            *x = self.tick(*x);
        }
        if !self.is_finite() {
            self.reset();
        }
    }
}

#[cfg(test)]
mod tests;
