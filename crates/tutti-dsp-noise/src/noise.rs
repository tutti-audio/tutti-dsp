//! Coloured noise: [`Noise`], a seeded white, pink, brown, blue or violet source. White follows Julius O.
//! Smith, *Spectral Audio Signal Processing*, "White Noise"; the pink filter is one published by
//! Paul Kellet (the six-pole "instrumentation-grade" form and the three-pole "economy" form,
//! reproduced at <https://www.firstpr.com.au/dsp/pink-noise/>).
//!
//! Pink is white through a six-pole filter with a delayed direct term, at the coefficients
//! 0.99886, 0.99332, 0.969, 0.8665, 0.55 and -0.7616. It is chosen over the Voss-McCartney sum of
//! random rows that update at fixed intervals because its output is a filter of the white
//! stream, so one random word a sample drives it and the slope has no octave steps; and over
//! Kellet's three-pole economy form because that one is within about 0.5 dB of the slope, where
//! this one is within 0.16 dB of it from 47 Hz to 1.5 kHz at 48 kHz.
//!
//! Brown is white through a leaky integrator, `y[n] = (1 - 2^-9) y[n-1] + 0.02 w[n]`. The leak
//! moves the pole off the unit circle, so the output is bounded (`|y| < 0.02 / 2^-9 = 10.24`,
//! with a standard deviation of about 0.18) where a pure integrator is a random walk that drifts
//! without bound.
//!
//! Violet and blue are the first difference of white and of pink, `y[n] = x[n] - x[n-1]`: a
//! difference has the power `|1 - z^-1|^2 = 4 sin^2(w/2)` of its input, which rises 6 dB an octave
//! (`w^2`) below a quarter of the sample rate and falls toward 0 at DC. Differencing white (flat)
//! gives a power that rises 6 dB an octave, violet; differencing pink (falling 3 dB an octave) gives
//! one that rises 3 dB an octave, blue. The colour names are the literature's (the names of noise
//! colours are by analogy with light and have no standard text; the slopes are the definition used
//! here).

use rand_core::{Rng, SeedableRng};
use rand_xoshiro::SplitMix64;
use tutti_units::Real;

/// The spectrum a [`Noise`] has.
///
/// The pink and brown filters have fixed coefficients for each sample, not for each second, so
/// the frequencies below are those at a sample rate of 48 kHz, and they scale with the sample
/// rate: at 96 kHz the pink slope holds from 94 Hz to 3 kHz.
///
/// More colours may be added, so a `match` on it needs a wildcard arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum NoiseColour {
    /// A flat spectrum: samples uniform in `[-1, 1)`, a variance of 1/3.
    White,
    /// Pink noise: the power per hertz falls 3 dB with every doubling of the frequency (an
    /// octave), to within 0.16 dB of a straight line from 47 Hz to 1.5 kHz, and bends away from it
    /// above 3 kHz.
    Pink,
    /// Brown noise: the power per hertz falls 6 dB an octave above a corner of 15 Hz, below which
    /// the spectrum flattens instead of rising without limit. The standard deviation of the
    /// samples is about 0.18, and they stay within `-10.24..=10.24`.
    Brown,
    /// Blue noise: the first difference of pink, so the power per hertz rises 3 dB with every
    /// octave, to within 0.2 dB of a straight line from 94 Hz to 1.5 kHz at 48 kHz, and bends away
    /// from it above that, falling to 0 at DC. The standard deviation of the samples is about 0.06,
    /// and they stay within `-1..1`.
    Blue,
    /// Violet noise: half the first difference of white, `(w[n] - w[n-1]) / 2`, so the power per
    /// hertz rises 6 dB with every octave below a quarter of the sample rate and falls to 0 at DC.
    /// The samples are within `-1..1` and their standard deviation is `sqrt(1/6)`, 0.41.
    Violet,
}

/// A source of white, pink, brown, blue or violet noise of one [`NoiseColour`], in the float `F` (`f32` or
/// `f64`), generated from a seed.
///
/// The same seed gives the same samples, and the samples continue unbroken from one block to the
/// next: any way of cutting the stream into blocks gives the same samples. White is one word of the
/// [`SplitMix64`] generator (G. Steele, D. Lea and C. Flood, 2014) a sample, uniform in `[-1, 1)` on
/// the float's own grid. The output is always finite. A clone continues the same stream from where
/// the source was.
///
/// No method allocates, locks or waits, and each sample takes the same work. The filters flush no
/// denormals: a full-scale random word drives them every sample, so their state does not decay to
/// one.
///
/// # Examples
///
/// ```
/// use tutti_dsp_noise::{Noise, NoiseColour};
///
/// let mut noise = Noise::<f64>::new(NoiseColour::White, 1);
/// let first = noise.tick();
/// assert!((-1.0..1.0).contains(&first));
/// // `reset` starts the stream again.
/// noise.reset();
/// assert_eq!(noise.tick(), first);
/// ```
#[derive(Clone, Debug)]
pub struct Noise<F: Real> {
    colour: NoiseColour,
    seed: u64,
    rng: SplitMix64,
    /// The pink filter's six poles' states and its delayed white term, or the brown
    /// integrator's in the first.
    state: [F; 7],
    /// The last sample of the stream a difference is taken of: the pink filter's for blue, white
    /// for violet.
    previous: F,
}

impl<F: Real> Noise<F> {
    /// Returns a source of noise of `colour`, at the start of the stream `seed` names.
    #[must_use]
    pub fn new(colour: NoiseColour, seed: u64) -> Self {
        Self {
            colour,
            seed,
            rng: SplitMix64::seed_from_u64(seed),
            state: [F::ZERO; 7],
            previous: F::ZERO,
        }
    }

    /// Restarts the stream: the generator is seeded again and the filters are at rest, so the next
    /// samples repeat the first ones.
    pub fn reset(&mut self) {
        *self = Self::new(self.colour, self.seed);
    }

    /// The next white sample, in `[-1, 1)`.
    #[inline]
    fn white(&mut self) -> F {
        F::lit(2.0) * F::from_fraction_bits(self.rng.next_u64()) - F::ONE
    }

    /// The pink filter's next sample for the white sample `w`.
    #[inline]
    fn pink(&mut self, w: F) -> F {
        let b = &mut self.state;
        let sum = b[0] + b[1] + b[2] + b[3] + b[4] + b[5] + b[6] + w * F::lit(0.5362);
        b[0] = F::lit(0.99886) * b[0] + w * F::lit(0.055_517_9);
        b[1] = F::lit(0.99332) * b[1] + w * F::lit(0.075_075_9);
        b[2] = F::lit(0.969) * b[2] + w * F::lit(0.153_852);
        b[3] = F::lit(0.8665) * b[3] + w * F::lit(0.310_485_6);
        b[4] = F::lit(0.55) * b[4] + w * F::lit(0.532_952_2);
        b[5] = F::lit(-0.7616) * b[5] - w * F::lit(0.016_898);
        b[6] = w * F::lit(0.115_926);
        sum * F::lit(0.11)
    }

    /// Returns the next sample of the stream and advances it.
    #[inline]
    pub fn tick(&mut self) -> F {
        let w = self.white();
        match self.colour {
            NoiseColour::White => w,
            NoiseColour::Pink => self.pink(w),
            // The pole is `1 - 2^-9`, exact in both widths.
            NoiseColour::Brown => {
                self.state[0] = F::lit(0.998_046_875) * self.state[0] + w * F::lit(0.02);
                self.state[0]
            }
            NoiseColour::Blue => {
                let pink = self.pink(w);
                let y = pink - self.previous;
                self.previous = pink;
                y
            }
            NoiseColour::Violet => {
                let y = (w - self.previous) * F::lit(0.5);
                self.previous = w;
                y
            }
        }
    }

    /// Fills `out` with the next samples of the stream, the same as `out.len()` calls of
    /// [`tick`](Self::tick).
    ///
    /// ```
    /// use tutti_dsp_noise::{Noise, NoiseColour};
    ///
    /// let mut by_block = Noise::<f32>::new(NoiseColour::Brown, 3);
    /// let mut by_sample = by_block.clone();
    /// let mut block = [0.0f32; 16];
    /// by_block.process(&mut block);
    /// assert!(block.iter().all(|&y| y == by_sample.tick()));
    /// ```
    pub fn process(&mut self, out: &mut [F]) {
        for o in out {
            *o = self.tick();
        }
    }
}

#[cfg(test)]
mod tests;
