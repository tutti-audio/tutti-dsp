use alloc::boxed::Box;
use alloc::vec;

use tutti_dsp_interpolation::Ramp;
use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
use tutti_units::{
    Amplitude, FrequencyRatio, Hz, OutOfRange, Phase, Real, SampleRate, Samples, Unit,
};

/// The most partials a bank can have.
pub const MAX_PARTIALS: usize = 256;

/// A number of partials, from 1 to 256.
///
/// A *partial* is one of the sine waves a tone is made of. `new` returns `None` outside the range.
///
/// # Examples
///
/// ```
/// use tutti_dsp_synthesis::PartialCount;
///
/// assert_eq!(PartialCount::new(8).map(PartialCount::get), Some(8));
/// assert_eq!(PartialCount::new(0), None);
/// assert_eq!(PartialCount::new(257), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 256))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct PartialCount(u16);

/// One sine wave of a tone: its pitch relative to the note, its loudness and where it starts.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Partial {
    /// The partial's frequency over the bank's: 2 is one octave up.
    pub ratio: FrequencyRatio,
    /// The peak of its sine.
    pub amplitude: Amplitude,
    /// Where in its cycle the sine starts.
    ///
    /// The unit is cycles of the partial itself. 0 is a sine (`sin`), 0.25 a cosine (`cos`) and 0.5
    /// an upside-down sine (`-sin`).
    pub phase: Phase,
}

impl Partial {
    /// Returns a sine at `ratio` times the played frequency, at `amplitude`, starting at phase 0.
    ///
    /// See [`AdditiveBank`] for an example.
    #[must_use]
    pub const fn new(ratio: FrequencyRatio, amplitude: Amplitude) -> Self {
        Self {
            ratio,
            amplitude,
            phase: Phase::START,
        }
    }

    /// Returns the partial starting at `phase`, in cycles of the partial itself.
    ///
    /// # Examples
    ///
    /// A quarter of a cycle turns a sine into a cosine:
    ///
    /// ```
    /// use tutti_dsp_synthesis::Partial;
    /// use tutti_units::{Amplitude, FrequencyRatio, Phase};
    ///
    /// let cosine = Partial::new(FrequencyRatio::UNISON, Amplitude::UNITY)
    ///     .with_phase(Phase::new(0.25).unwrap());
    /// assert_eq!(cosine.phase.get(), 0.25);
    /// ```
    #[must_use]
    pub const fn with_phase(self, phase: Phase) -> Self {
        Self { phase, ..self }
    }
}

/// A classic waveform as a list of sine waves.
///
/// *Harmonics* are sines at 1, 2, 3, ... times a frequency. [`Partials::harmonics`] picks their
/// loudness so that they add up toward one of these shapes.
///
/// # Background
///
/// Each shape has a peak of 1. Its amplitudes are the Fourier sine coefficients
/// `b_n = (1/pi) integral_{-pi}^{pi} f(x) sin(n x) dx`. The mean square of the partials,
/// `sum b_n^2 / 2`, never passes the mean square of the shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum HarmonicSeries {
    /// A falling ramp: every harmonic `n`, at `2 / (pi n)`. It sounds bright and buzzy.
    ///
    /// The shape is `f(x) = (pi - x) / pi` on `0 < x < 2 pi`, with a mean square of 1/3. The rising
    /// ramp is its negative.
    Sawtooth,
    /// A square wave: the odd harmonics `n`, at `4 / (pi n)`. It sounds hollow, like a clarinet.
    ///
    /// The shape is 1 on `0 < x < pi` and -1 on `pi < x < 2 pi`, with a mean square of 1.
    Square,
    /// A triangle wave: the odd harmonics, quietening fast, at `8 / (pi^2 n^2)`. It sounds soft.
    ///
    /// The shape is `f(x) = 2 x / pi` on `|x| <= pi/2`, peaking at `x = pi/2`, with a mean square
    /// of 1/3. For `n = 2 k + 1` with odd `k` the sine is negative (it starts half a cycle in).
    Triangle,
}

impl HarmonicSeries {
    /// The harmonic number of the `k`th partial, counting from 0.
    fn harmonic(self, k: usize) -> usize {
        match self {
            Self::Sawtooth => k + 1,
            Self::Square | Self::Triangle => 2 * k + 1,
        }
    }

    /// Returns how many partials of the series fit under the Nyquist frequency.
    ///
    /// The *Nyquist frequency* is half the sample rate, the highest pitch samples can hold. The
    /// count is for a fundamental of `frequency` at `rate`, and is at most [`MAX_PARTIALS`].
    ///
    /// Returns `None` when not even the fundamental fits, or when `frequency` is not finite and
    /// above zero.
    ///
    /// # Examples
    ///
    /// At 48 kHz, a 440 Hz sawtooth has room for 54 harmonics (54 × 440 = 23 760 Hz):
    ///
    /// ```
    /// use tutti_dsp_synthesis::{HarmonicSeries, PartialCount};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let count = HarmonicSeries::Sawtooth.count_below_nyquist(Hz::new(440.0), rate);
    /// assert_eq!(count.map(PartialCount::get), Some(54));
    /// assert_eq!(HarmonicSeries::Sawtooth.count_below_nyquist(Hz::new(30_000.0), rate), None);
    /// ```
    #[must_use]
    pub fn count_below_nyquist(self, frequency: Hz, rate: SampleRate) -> Option<PartialCount> {
        let f = frequency.get();
        if !(f.is_finite() && f > 0.0) {
            return None;
        }
        // The harmonics `n` with `n f < rate / 2`; counted down from the cap so no float rounds a
        // count.
        let below = |n: usize| (n as f64) * f < rate.get() / 2.0;
        let count = (0..MAX_PARTIALS)
            .take_while(|&k| below(self.harmonic(k)))
            .count();
        PartialCount::new(count as u16)
    }
}

/// A half cycle: the phase of `-sin`.
const HALF_CYCLE: Phase = match Phase::new(0.5) {
    Some(phase) => phase,
    None => Phase::START,
};

/// The list of sine waves an [`AdditiveBank`] plays, from 1 to [`MAX_PARTIALS`] of them.
///
/// Build it from a slice with `try_from`, or from a waveform with [`harmonics`](Self::harmonics).
///
/// # Errors
///
/// `try_from` returns an error when the slice is empty or longer than [`MAX_PARTIALS`].
///
/// # Serde
///
/// With the `serde` feature the partials are saved as a sequence. Loading goes through [`TryFrom`],
/// so it refuses the same lengths.
#[derive(Clone, Debug, PartialEq)]
pub struct Partials(Box<[Partial]>);

/// The bank's partials, in order.
///
/// # Errors
///
/// When the slice is empty or longer than [`MAX_PARTIALS`]; the error carries the count that was
/// refused (saturated at `u16::MAX`).
impl TryFrom<&[Partial]> for Partials {
    type Error = OutOfRange<PartialCount>;

    fn try_from(partials: &[Partial]) -> Result<Self, Self::Error> {
        PartialCount::try_from(u16::try_from(partials.len()).unwrap_or(u16::MAX))?;
        Ok(Self(partials.into()))
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for Partials {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_slice().serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Partials {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let partials = <alloc::vec::Vec<Partial> as serde::Deserialize>::deserialize(deserializer)?;
        Self::try_from(partials.as_slice()).map_err(serde::de::Error::custom)
    }
}

impl Partials {
    /// Returns the first `count` partials of `series`.
    ///
    /// The amplitudes and starting phases are those of [`HarmonicSeries`]. This allocates.
    ///
    /// # Examples
    ///
    /// A square wave has only the odd harmonics:
    ///
    /// ```
    /// use tutti_dsp_synthesis::{HarmonicSeries, PartialCount, Partials};
    ///
    /// let square = Partials::harmonics(HarmonicSeries::Square, PartialCount::new(3).unwrap());
    /// let ratios: Vec<f64> = square.into_iter().map(|p| p.ratio.get()).collect();
    /// assert_eq!(ratios, [1.0, 3.0, 5.0]);
    /// ```
    #[must_use]
    pub fn harmonics(series: HarmonicSeries, count: PartialCount) -> Self {
        use core::f64::consts::PI;
        let partials: Box<[Partial]> = (0..usize::from(count.get()))
            .map(|k| {
                let n = series.harmonic(k) as f64;
                let (amplitude, phase) = match series {
                    HarmonicSeries::Sawtooth => (2.0 / (PI * n), Phase::START),
                    HarmonicSeries::Square => (4.0 / (PI * n), Phase::START),
                    HarmonicSeries::Triangle => (
                        8.0 / (PI * PI * n * n),
                        // `(-1)^k` is the sign of the series: a half cycle on the odd `k`.
                        if k % 2 == 1 { HALF_CYCLE } else { Phase::START },
                    ),
                };
                Partial::new(
                    // `n` is at least 1 and at most 511, and the amplitude is positive and
                    // finite, so both are in range.
                    FrequencyRatio::new(n).unwrap_or(FrequencyRatio::UNISON),
                    Amplitude::new(amplitude).unwrap_or(Amplitude::UNITY),
                )
                .with_phase(phase)
            })
            .collect();
        Self(partials)
    }

    /// Returns how many partials there are.
    #[must_use]
    pub fn count(&self) -> PartialCount {
        // The length was checked against the range when the partials were built.
        PartialCount::new(self.0.len() as u16).unwrap_or(PartialCount::MAX)
    }

    /// Returns the partials, in order.
    #[must_use]
    pub fn as_slice(&self) -> &[Partial] {
        &self.0
    }
}

impl AsRef<[Partial]> for Partials {
    fn as_ref(&self) -> &[Partial] {
        &self.0
    }
}

impl<'a> IntoIterator for &'a Partials {
    type Item = &'a Partial;
    type IntoIter = core::slice::Iter<'a, Partial>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// The settings of an [`AdditiveBank`] that you change while it plays.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdditiveControls {
    /// The note's frequency, which each partial's ratio multiplies. If it is not finite the bank is
    /// silent.
    pub frequency: Hz,
    /// The output volume, as a multiplier. A new value arrives over the bank's `steps` frames.
    pub level: Amplitude,
}

impl AdditiveControls {
    /// 440 Hz at full level.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(440.0),
        level: Amplitude::UNITY,
    };
}

impl Default for AdditiveControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A tone built by adding sine waves together.
///
/// This is *additive synthesis*: each [`Partial`] is a sine at a multiple of the played frequency,
/// with its own loudness. The output is their sum and nothing else.
///
/// A partial at or above the Nyquist frequency (half the sample rate) is not played. A sine that
/// high would come out as a different, lower pitch, which is called *aliasing*.
///
/// # Examples
///
/// A sine and its third harmonic at 1/3, the start of a square wave:
///
/// ```
/// use tutti_dsp_synthesis::{AdditiveBank, AdditiveControls, Partial, Partials};
/// use tutti_units::{Amplitude, FrequencyRatio, Hz, SampleRate, Samples};
///
/// let partials = [
///     Partial::new(FrequencyRatio::UNISON, Amplitude::UNITY),
///     Partial::new(FrequencyRatio::new(3.0).unwrap(), Amplitude::new(1.0 / 3.0).unwrap()),
/// ];
/// let mut bank = AdditiveBank::<f32>::new(
///     Partials::try_from(&partials[..]).unwrap(),
///     SampleRate::HZ_48000,
///     Samples::new(480), // a new level takes 10 ms to arrive
/// );
/// bank.retarget(&AdditiveControls { frequency: Hz::new(1_000.0), ..AdditiveControls::DEFAULT });
/// let mut block = [0.0f32; 48];
/// bank.process(&mut block);
/// assert_eq!(block[0], 0.0); // every sine starts at phase 0
/// // A quarter of a cycle in, the two sines are at opposite peaks: 1 - 1/3.
/// assert!((block[12] - 2.0 / 3.0).abs() < 1e-6);
/// ```
///
/// # Changing settings while playing
///
/// A new frequency takes effect at once and does not click, because every sine carries on from
/// where it is. A partial that moves past the Nyquist frequency stops at the start of the next
/// block. It keeps its *phase* (its place in the cycle) while silent, so it comes back in step.
///
/// The level moves in a straight line and reaches its new value on the last of the `steps` frames,
/// however the stream is cut into blocks. Do not smooth it again yourself.
///
/// [`restart`](Self::restart) is the only call that moves the sines back to their starting phases.
///
/// # Memory
///
/// [`new`](Self::new) and `clone` allocate. Nothing else does.
///
/// # Background
///
/// Julius O. Smith, *Spectral Audio Signal Processing*, "Additive Synthesis".
#[derive(Clone, Debug)]
pub struct AdditiveBank<F: Real> {
    partials: Partials,
    rate: SampleRate,
    oscillators: Box<[Oscillator]>,
    /// Each partial's phase step and amplitude; an amplitude of 0 is a partial that is not played.
    steps: Box<[(OscillatorStep<F>, F)]>,
    /// The output gain, which moves toward the level of the controls.
    level: Ramp<F>,
}

impl<F: Real> AdditiveBank<F> {
    /// Creates a bank of `partials` at `rate`, at the
    /// [default settings](AdditiveControls::DEFAULT).
    ///
    /// `steps` is how many frames a new level takes to arrive; 0 means at once. This allocates, so
    /// call it while setting up, not in an audio callback.
    ///
    /// See [`AdditiveBank`] for an example.
    #[must_use]
    pub fn new(partials: Partials, rate: SampleRate, steps: Samples) -> Self {
        let n = partials.0.len();
        let oscillators = Self::oscillators(&partials);
        let mut bank = Self {
            partials,
            rate,
            oscillators,
            steps: vec![(OscillatorStep::new(Hz::ZERO, rate), F::ZERO); n].into(),
            level: Ramp::new(F::from_unit(AdditiveControls::DEFAULT.level)).with_steps(steps),
        };
        bank.retarget(&AdditiveControls::DEFAULT);
        bank
    }

    /// A sine for each partial, at the phase the partial starts at.
    fn oscillators(partials: &Partials) -> Box<[Oscillator]> {
        partials
            .0
            .iter()
            .map(|p| Oscillator::with_phase(OscillatorWave::Sine, p.phase))
            .collect()
    }

    /// Returns the partials the bank plays.
    #[must_use]
    pub fn partials(&self) -> &Partials {
        &self.partials
    }

    /// Sets the frequency and level for the next block.
    ///
    /// See [`AdditiveBank`] for an example.
    pub fn retarget(&mut self, controls: &AdditiveControls) {
        self.level.retarget(F::from_unit(controls.level));
        let nyquist = self.rate.get() / 2.0;
        for (slot, partial) in self.steps.iter_mut().zip(&*self.partials.0) {
            let frequency = controls.frequency * partial.ratio;
            let played = frequency.get().is_finite() && frequency.get() < nyquist;
            *slot = (
                OscillatorStep::new(frequency, self.rate),
                if played {
                    F::from_unit(partial.amplitude)
                } else {
                    F::ZERO
                },
            );
        }
    }

    /// Moves the level to its new value at once, skipping the glide.
    ///
    /// Call it after the first [`retarget`](Self::retarget), so that the bank does not fade in.
    pub fn jump_to_target(&mut self) {
        self.level.jump_to_target();
    }

    /// Moves every sine back to its starting phase.
    pub fn restart(&mut self) {
        for (oscillator, partial) in self.oscillators.iter_mut().zip(&*self.partials.0) {
            *oscillator = Oscillator::with_phase(OscillatorWave::Sine, partial.phase);
        }
    }

    /// Fills `output` with the next samples, replacing what was in it.
    ///
    /// The samples do not depend on how the stream is cut into blocks. This never allocates.
    ///
    /// See [`AdditiveBank`] for an example.
    pub fn process(&mut self, output: &mut [F]) {
        let level = self.level.block(Samples::new(output.len()));
        output.fill(F::ZERO);
        for (oscillator, &(step, amplitude)) in self.oscillators.iter_mut().zip(&*self.steps) {
            if amplitude == F::ZERO {
                continue;
            }
            for y in output.iter_mut() {
                *y += amplitude * oscillator.tick(step);
            }
        }
        if level.blended() == Samples::ZERO {
            let gain = level.target();
            for y in output.iter_mut() {
                *y *= gain;
            }
        } else {
            for (i, y) in output.iter_mut().enumerate() {
                *y *= level.value_at(i);
            }
        }
    }
}

#[cfg(test)]
mod tests;
