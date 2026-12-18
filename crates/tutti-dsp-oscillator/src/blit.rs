//! A band-limited impulse train ([`Blit`]) and the saw, square and triangle integrated from it
//! ([`BlitOscillator`]), after T. Stilson and J. Smith, "Alias-Free Digital Synthesis of Classic
//! Analog Waveforms", ICMC 1996.

use tutti_units::{PhaseStep, Real, RunningPhase};

use crate::oscillator::{HALF, OscillatorStep, at_count, sine};

/// `step` in cycles a sample, from the exact integer count.
#[inline]
fn cycles_of(step: PhaseStep) -> f64 {
    step.get() as f64 / CYCLE
}

/// The phase count of a full cycle, as a float.
const CYCLE: f64 = 18_446_744_073_709_551_616.0;

/// The harmonic count's integer arithmetic and the train at `phase`. See [`Blit`]. It is
/// computed in `f64` from the integer step whatever the width of the output, so the train's mean
/// is the step's `f` to the last bit and the integrators' DC input cancels.
#[inline]
fn train(phase: RunningPhase, step: PhaseStep) -> f64 {
    let inc = step.get();
    if inc == 0 {
        return 0.0;
    }
    // A harmonic `k` is below Nyquist when `k * (inc + slack) < 2^63`. The step was rounded from
    // a frequency in `f64`, so it is off by up to `2^-53` of itself; `slack` is `2^-50` of it
    // (and one count), so a frequency such as 1 kHz at 48 kHz, whose harmonic 24 is at Nyquist
    // and whose step is not exact, never gets that harmonic. `inc >= 1`, so `2 m + 1 < 2^64`.
    let harmonics = (HALF - 1) / (inc + (inc >> 50) + 1);
    let odd = 2 * harmonics + 1;
    let count = phase.get();
    let denominator = count >> 1;
    if denominator == 0 {
        // The impulse itself: the sum of `M` unit harmonics.
        return odd as f64 * cycles_of(step);
    }
    // `M x / 2` in cycles, from `(M * count) mod 2^65`, exact.
    let product = (u128::from(odd) * u128::from(count)) & ((1u128 << 65) - 1);
    let numerator = (product >> 1) as u64;
    cycles_of(step) * sine::<f64>(at_count(numerator)) / sine::<f64>(at_count(denominator))
}

/// A band-limited impulse train: `m` harmonics of equal amplitude, every one below Nyquist, and
/// the DC term, with unit area a cycle.
///
/// The method is T. Stilson and J. Smith, "Alias-Free Digital Synthesis of Classic Analog
/// Waveforms", ICMC 1996. A train of unit impulses with a period of `P` samples, low-passed at
/// Nyquist and sampled, is (section 3.7, equation 3)
///
/// ```text
/// y(n) = (M / P) sin(pi M n / P) / (M sin(pi n / P)),    n a sample index,
/// ```
///
/// with `M` the number of harmonics counted from `-m` to `m`, `M = 2m + 1`. With `x = n / P` the
/// phase in cycles and `f = 1 / P` the frequency in cycles per sample, this is `f sin(pi M x) /
/// sin(pi x)`: by the discrete summation formula `sum_{k=-m}^{m} cos(k w) = sin((2m+1) w / 2) /
/// sin(w / 2)` it is the sum `f (1 + 2 sum_{k=1}^{m} cos(2 pi k x))` of `m` harmonics of equal
/// amplitude and a DC term. Its mean over a cycle is `f`, the area of one impulse a cycle.
///
/// The paper writes `M = 2 floor(P / 2) + 1`, which at an even `P` counts a harmonic at exactly
/// Nyquist, a harmonic the paper's own text excludes ("provided no harmonic is allowed at exactly
/// `Fs/2`"). Here `m` is the number of harmonics `k` with `k f < 1/2`, counted from the integer
/// phase step (taken as larger than it is by `2^-50` of itself, for the rounding of the step from
/// a frequency in `f64`), so a harmonic at Nyquist is never added and `M` is the largest odd integer below `P` that keeps it out. A step of 0 has no period and gives 0.
///
/// The numerator and the denominator are evaluated from the exact 64-bit phase: `M x` is a
/// 128-bit product reduced modulo 2 cycles-of-`pi`, so the argument of the numerator carries no
/// rounding however large `M` is, and the sines are taken as [`Oscillator`](crate::Oscillator)
/// takes its sine, with full relative precision near each impulse.
///
/// The sum is `f (1 + 2 sum_{k=1}^{m} cos(2 pi k x))` with `f` the frequency in cycles per
/// sample and `x` the phase in cycles; it peaks at `f (2 m + 1)`, close to 1, at phase 0, and
/// its mean over a cycle is `f`. At Nyquist `m` is 0 and the train is the constant `1/2`; a
/// stopped phase gives 0. The train is `Copy`, so a copy continues from the same phase.
///
/// # Examples
///
/// A quarter of the sample rate has one harmonic below Nyquist (the second is Nyquist itself),
/// so the train is `1/4 + 1/2 cos(2 pi x)` at the phases 0, 1/4, 1/2 and 3/4:
///
/// ```
/// use tutti_dsp_oscillator::{Blit, OscillatorStep};
/// use tutti_units::{Hz, SampleRate};
///
/// let mut blit = Blit::new();
/// let step = OscillatorStep::<f64>::new(Hz::new(12_000.0), SampleRate::HZ_48000);
/// let cycle: Vec<f64> = (0..4).map(|_| blit.tick(step)).collect();
/// for (got, want) in cycle.iter().zip([0.75, 0.25, -0.25, 0.25]) {
///     assert!((got - want).abs() < 1e-12);
/// }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Blit {
    phase: RunningPhase,
}

impl Blit {
    /// A train at phase 0, where its first impulse is.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phase: RunningPhase::ZERO,
        }
    }

    /// Sets the phase back to 0.
    pub fn reset(&mut self) {
        self.phase = RunningPhase::ZERO;
    }

    /// Returns the next sample of the train and advances the phase by `step`, in `F`.
    #[inline]
    pub fn tick<F: Real>(&mut self, step: OscillatorStep<F>) -> F {
        let y = train(self.phase, step.step);
        self.phase = self.phase.wrapping_add(step.step);
        F::from_design(y)
    }
}

/// The wave a [`BlitOscillator`] integrates the impulse train into.
///
/// More waves may be added, so a `match` on it needs a wildcard arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum BlitWave {
    /// A rising ramp from -1 that jumps down at phase 0: the train integrated once.
    Saw,
    /// `+1` for the first half cycle and `-1` for the second: the difference of two trains half a
    /// cycle apart, integrated once.
    Square,
    /// `-1` at phase 0 and `+1` at the half cycle: the square integrated once more.
    Triangle,
}

/// A saw, square or triangle wave made by integrating a band-limited impulse train ([`Blit`]),
/// with no harmonic above Nyquist.
///
/// # Integration
///
/// The oscillator integrates the train (section 4.1, figures 12 and 13) with a leaky
/// one-pole integrator `s(n) = a s(n - 1) + x(n)`, whose pole is moved slightly in from the unit
/// circle (section 4.3):
///
/// - the saw integrates `2 (f - y)`: the train less its mean, so a rising ramp of slope `2 f` per
///   sample falls by 2 at each impulse;
/// - the square integrates `2 (y(x) - y(x - 1/2))`: the bipolar train, two impulses a cycle of
///   opposite sign, which has no mean;
/// - the triangle integrates the square once more, scaled by `4 f` so that its extrema are
///   `-1` and `+1` (the paper's `g(f, d)` of figure 13 for a duty cycle of one half).
///
/// The waves have the phase of [`OscillatorWave`](crate::OscillatorWave): the saw jumps down at
/// phase 0, the square is high for the first half cycle, the triangle is lowest at phase 0.
///
/// **The leak.** The pole is at [`BlitOscillator::LEAK`], so the integrator forgets its
/// initial state and any rounding error at a rate of `1 - a` a sample, and the output has no DC
/// offset in the steady state whatever the start (section 4.3, point 2). The price is a
/// high-pass at about `(1 - a) * rate / (2 pi)`, 0.76 Hz at 48 kHz: a harmonic of frequency `w`
/// is scaled by `1 / |1 - a e^{-jw}|`, which is the pure integrator's figure times about
/// `1 + (1 - a) / 2` (0.0004 dB) when `w` is well above the leak, delayed by `(1 - a) / w`
/// radians more (0.8% of a radian at 100 Hz and 48 kHz for each integration). The integrator starts in the state the ideal wave has
/// at phase 0, so the first cycles have only a transient of the size of one sample's step.
///
/// **The harmonic amplitudes.** The integrator is the discrete one of figure 12, `z / (z - 1)`
/// with the leak, not the continuous one, so harmonic `k` of the saw is `2 f / sin(pi k f)`
/// where the ideal saw has `2 / (pi k)`: a boost that grows from 0 at low frequency to a factor
/// `pi / 2` (3.9 dB) for a harmonic at Nyquist; the triangle has its square. The wave is the
/// ideal one's partial sum with these amplitudes, and nothing else: no energy above Nyquist and
/// none off the harmonics, up to the leak's transient.
///
/// The output samples the integrator after adding the sample's impulse, so it is the wave half
/// a sample ahead: a saw at phase `p` reads the ideal saw at `p + f / 2` (the triangle, which
/// integrates twice, `p + f`).
///
/// The frequency may change on every sample, because each call takes its own
/// [`OscillatorStep`], but the integrators carry state across the change (section 4.3: the old
/// state acts as a new initial condition). Each impulse of the train spreads over the whole period,
/// so when the frequency moves its area is not exactly 1 and the integrators gain a slow
/// wander, up to the leak's time constant. A vibrato of 5% at 5 Hz keeps the saw and the square
/// within their ripple at constant frequency (a mean of a few hundredths); the triangle, which
/// integrates twice, wanders far more (to about 14 under the same vibrato at 440 Hz), and a
/// frequency that jumps from sample to sample wanders further. The triangle suits a constant or
/// slowly moving frequency; [`Oscillator`](crate::Oscillator)'s corrected triangle does not have
/// this state.
///
/// The output is about `-1..=1`: it leaves that range by the Gibbs ripple of a wave with a
/// finite number of harmonics, which is largest for a saw or square with few harmonics.
///
/// # Examples
///
/// A saw at 1 kHz and 48 kHz rises from about -1 by `2 / 48` a sample, with the ripple of its 23
/// harmonics:
///
/// ```
/// use tutti_dsp_oscillator::{BlitOscillator, BlitWave, OscillatorStep};
/// use tutti_units::{Hz, SampleRate};
///
/// let mut saw = BlitOscillator::new(BlitWave::Saw);
/// let step = OscillatorStep::<f64>::new(Hz::new(1_000.0), SampleRate::HZ_48000);
/// let cycle: Vec<f64> = (0..48).map(|_| saw.tick(step)).collect();
/// assert!(cycle[0] < -0.8 && cycle[24] > -0.15 && cycle[24] < 0.15 && cycle[46] > 0.8);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlitOscillator {
    wave: BlitWave,
    phase: RunningPhase,
    /// The first integrator: the saw, or the square.
    first: f64,
    /// The second integrator: the triangle.
    second: f64,
}

impl BlitOscillator {
    /// The pole of each integrator, `0.9999`: a time constant of 10000 samples, a high-pass
    /// at 0.76 Hz at 48 kHz. See [`BlitOscillator`].
    pub const LEAK: f64 = 0.9999;

    /// Returns an oscillator that produces `wave`, starting at phase 0.
    #[must_use]
    pub const fn new(wave: BlitWave) -> Self {
        let (first, second) = Self::start(wave);
        Self {
            wave,
            phase: RunningPhase::ZERO,
            first,
            second,
        }
    }

    /// The integrators' state just before phase 0: the ideal wave's value there.
    const fn start(wave: BlitWave) -> (f64, f64) {
        match wave {
            BlitWave::Saw => (1.0, 0.0),
            BlitWave::Square => (-1.0, 0.0),
            BlitWave::Triangle => (-1.0, -1.0),
        }
    }

    /// Returns the wave.
    #[must_use]
    pub const fn wave(&self) -> BlitWave {
        self.wave
    }

    /// Sets the phase back to 0 and the integrators to their start state.
    pub fn reset(&mut self) {
        *self = Self::new(self.wave);
    }

    /// Returns the next sample and advances the phase by `step`, in `F`.
    #[inline]
    pub fn tick<F: Real>(&mut self, step: OscillatorStep<F>) -> F {
        let phase = self.phase;
        self.phase = phase.wrapping_add(step.step);
        let leak = Self::LEAK;
        let rate = cycles_of(step.step);
        let y = match self.wave {
            BlitWave::Saw => {
                let train = train(phase, step.step);
                self.first = leak * self.first + 2.0 * (rate - train);
                self.first
            }
            BlitWave::Square | BlitWave::Triangle => {
                let up = train(phase, step.step);
                let down = train(phase.wrapping_add(PhaseStep::new(HALF)), step.step);
                self.first = leak * self.first + 2.0 * (up - down);
                if self.wave == BlitWave::Square {
                    self.first
                } else {
                    self.second = leak * self.second + 4.0 * rate * self.first;
                    self.second
                }
            }
        };
        F::from_design(y)
    }
}

#[cfg(test)]
mod tests;
