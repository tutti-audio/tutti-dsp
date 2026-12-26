use rand_core::{Rng, SeedableRng};
use rand_xoshiro::SplitMix64;
use tutti_units::Real;

/// Which kind of noise a [`Noise`] makes: how its energy is spread over frequency.
///
/// The filters have fixed settings per sample, not per second. So the frequencies below are those
/// at 48 kHz and scale with the sample rate: at 96 kHz the pink slope runs from 94 Hz to 3 kHz.
///
/// More colours may be added, so a `match` needs a wildcard arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum NoiseColour {
    /// Equal energy at every frequency. Samples are uniform in `[-1, 1)`, with a variance of 1/3.
    White,
    /// The power per hertz falls 3 dB with every octave (a doubling of frequency).
    ///
    /// It is within 0.16 dB of that straight line from 47 Hz to 1.5 kHz and bends away above 3 kHz.
    Pink,
    /// The power per hertz falls 6 dB with every octave above a corner of 15 Hz.
    ///
    /// Below 15 Hz it levels off instead of rising without limit. The samples' standard deviation
    /// is about 0.18 and they stay within `-10.24..=10.24`.
    Brown,
    /// The power per hertz rises 3 dB with every octave.
    ///
    /// It is within 0.2 dB of that line from 94 Hz to 1.5 kHz at 48 kHz, bends away above, and
    /// falls to 0 at 0 Hz. The standard deviation is about 0.06 and the samples stay within
    /// `-1..1`.
    Blue,
    /// The power per hertz rises 6 dB with every octave below a quarter of the sample rate, and
    /// falls to 0 at 0 Hz.
    ///
    /// The samples stay within `-1..1`, with a standard deviation of `sqrt(1/6)`, 0.41.
    Violet,
}

/// A source of noise of one [`NoiseColour`].
///
/// The same seed gives the same samples, however the stream is cut into blocks. A clone carries on
/// the same stream. The output is always finite. `F` is `f32` or `f64`, the type of the samples.
///
/// # Examples
///
/// ```
/// use tutti_dsp_noise::{Noise, NoiseColour};
///
/// let mut noise = Noise::<f64>::new(NoiseColour::White, 1);
/// let first = noise.tick();
/// assert!((-1.0..1.0).contains(&first));
/// // `restart` starts the stream again.
/// noise.restart();
/// assert_eq!(noise.tick(), first);
/// ```
///
/// # Cost
///
/// No method allocates, locks or waits, and each sample takes the same work. The filters flush no
/// denormals (tiny numbers some processors handle slowly): a new random number drives them every
/// sample, so their state does not decay to one.
///
/// # How each colour is made
///
/// White is one 64-bit number of the SplitMix64 generator a sample, spread over `[-1, 1)` as finely
/// as the sample type allows (G. Steele, D. Lea and C. Flood, 2014; Julius O. Smith, *Spectral
/// Audio Signal Processing*, "White Noise").
///
/// **Pink** is white through a six-pole filter with a delayed direct term, coefficients 0.99886,
/// 0.99332, 0.969, 0.8665, 0.55 and -0.7616. The filter was published by Paul Kellet
/// (<https://www.firstpr.com.au/dsp/pink-noise/>). This is his six-pole "instrumentation-grade"
/// form; his three-pole "economy" form is only within about 0.5 dB. Unlike the Voss-McCartney sum
/// of random rows, it needs one random number a sample and its slope has no steps.
///
/// **Brown** is white through a leaky integrator, `y[n] = (1 - 2^-9) y[n-1] + 0.02 w[n]`. The leak
/// keeps the output bounded, `|y| < 0.02 / 2^-9 = 10.24`, where a plain running sum would drift
/// without limit.
///
/// **Blue** and **violet** are the differences of one sample from the last, `y[n] = x[n] - x[n-1]`,
/// of pink and of white (violet then halved). A difference has `4 sin^2(w/2)` times the power of
/// its input, which rises 6 dB an octave below a quarter of the sample rate. On pink's -3 dB that
/// gives +3 dB, blue; on flat white, +6 dB, violet. These colour names follow common use and no
/// standard.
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
    /// Creates a source of noise of `colour`, at the start of the stream that `seed` picks.
    ///
    /// See [`Noise`] for an example.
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

    /// Starts the stream again, so the next samples repeat the first ones.
    pub fn restart(&mut self) {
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

    /// Returns the next sample.
    ///
    /// See [`Noise`] for an example.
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

    /// Fills `out` with the next samples, the same as that many [`tick`](Self::tick) calls.
    ///
    /// # Examples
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
