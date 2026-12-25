use core::f64::consts::TAU;

use tutti_spectrum::{Bin, Complex, GridViewMut, magnitude, phase};
use tutti_units::Radians;

use tutti_buffers::Float;

use crate::FftFloat;
use crate::stft::FrameContext;

/// How far under the channels' summed power the sum's power may fall before the reference follows
/// the loudest channel instead: a sum 30 dB down (the channels within about 2.6 degrees of
/// antiphase) has no phase worth tracking.
const SUM_FLOOR: f64 = 1e-3;

/// The ratio of a bin's power to what it was a frame ago from which it counts as rising: 3 dB.
pub(crate) const RISE: f64 = 2.0;

/// Zero for a bin whose parts are finite, NaN for one that holds a NaN or an infinity (and NaN
/// absorbs, so a sum of them tests every bin at once).
#[expect(
    clippy::eq_op,
    reason = "`x - x` is 0 for a finite `x` and NaN for a NaN or an infinity, the one test of is_finite"
)]
fn poison_of<F: Float + FftFloat>(bin: Complex<F>) -> F {
    (bin.re - bin.re) + (bin.im - bin.im)
}

/// The phase of `z`, in radians.
fn arg<F: Float + FftFloat>(z: Complex<F>) -> f64 {
    phase(z).get()
}

/// `angle` wrapped to `[-pi, pi)`.
fn wrapped(angle: f64) -> f64 {
    Radians::new(angle).wrapped_signed().get()
}

/// The one phase solution every channel of a [`PhaseVocoder`](super::PhaseVocoder) shares: the
/// reference spectrum, its history, and the per-bin rotation solved from them.
///
/// The solution is solved on a reference spectrum (the channel sum) and applied to every channel
/// as a per-bin rotation, so each channel keeps the phase it had relative to the reference and the
/// inter-channel phase differences survive the stretch.
///
/// Identity phase locking (Laroche and Dolson, "Improved phase vocoder time-scale modification of
/// audio", IEEE Trans. Speech and Audio Processing 7(3), 1999): the reference's spectral peaks
/// are the only bins whose phase advance is measured and accumulated; every bin between two peaks,
/// up to the midpoint, takes its peak's rotation, so a partial's lobe keeps the phase
/// relationships its window gave it. A peak's phase advance is its bin's expected advance plus the
/// wrapped deviation of the measured one (the instantaneous frequency, Smith, "Phase Vocoder"),
/// carried over the synthesis hop from the phase the output last carried. The lock spans channels:
/// the rotation of bin `k` is one value for all channels.
pub(crate) struct PhaseLock<F: Float + FftFloat> {
    /// The reference of the frame in hand.
    reference: Vec<Complex<F>>,
    /// The previous frame's reference.
    previous: Vec<Complex<F>>,
    /// The previous frame's reference after its rotation: the phase the output last carried.
    synthesized: Vec<Complex<F>>,
    /// `|reference|^2` of the frame in hand.
    power: Vec<F>,
    /// The peak bins of the frame in hand, ascending. Allocated to `bins` in `new` and never grown.
    peaks: Vec<usize>,
    /// The rotation of each bin, a unit complex number.
    rotation: Vec<Complex<F>>,
    /// The phase advance of each bin per input frame, in radians, as last measured, or NaN with
    /// nothing measured: what a frame that does not move through the input carries on with.
    frequency: Vec<f64>,
    /// Whether the frame in hand is one of a transient's.
    transient: bool,
    /// The bins that have risen in the transient in hand, which keep their analysis phases until
    /// it is over.
    risen: Vec<bool>,
    /// Whether a frame has been solved since the last reset.
    primed: bool,
}

impl<F: Float + FftFloat> Clone for PhaseLock<F> {
    /// A lock with the same history. The peaks of the frame in hand are copied into a vector of the
    /// original's capacity (a derived `Clone` would shrink it to the length, and the next frame
    /// would then allocate).
    fn clone(&self) -> Self {
        let mut peaks = Vec::with_capacity(self.peaks.capacity());
        peaks.extend_from_slice(&self.peaks);
        Self {
            reference: self.reference.clone(),
            previous: self.previous.clone(),
            synthesized: self.synthesized.clone(),
            power: self.power.clone(),
            peaks,
            rotation: self.rotation.clone(),
            frequency: self.frequency.clone(),
            transient: self.transient,
            risen: self.risen.clone(),
            primed: self.primed,
        }
    }
}

impl<F: Float + FftFloat> PhaseLock<F> {
    /// A lock over spectra of `bins` bins, with no history.
    pub(crate) fn new(bins: usize) -> Self {
        let zero = Complex::new(F::ZERO, F::ZERO);
        Self {
            reference: vec![zero; bins],
            previous: vec![zero; bins],
            synthesized: vec![zero; bins],
            power: vec![F::ZERO; bins],
            peaks: Vec::with_capacity(bins),
            rotation: vec![Complex::new(F::ONE, F::ZERO); bins],
            frequency: vec![f64::NAN; bins],
            transient: false,
            risen: vec![false; bins],
            primed: false,
        }
    }

    /// Forgets every frame: the next one is adopted as it is.
    pub(crate) fn reset(&mut self) {
        let zero = Complex::new(F::ZERO, F::ZERO);
        self.previous.fill(zero);
        self.synthesized.fill(zero);
        self.frequency.fill(f64::NAN);
        self.risen.fill(false);
        self.primed = false;
    }

    /// Says whether the frames from the next one on are a transient's: a bin that rises in one
    /// keeps its analysis phase (no rotation) for as long as they are.
    pub(crate) fn set_transient(&mut self, transient: bool) {
        self.transient = transient;
    }

    /// Rotates the bins of every channel of the frame in hand so its partials continue where the
    /// last frame's left off after the synthesis hop `hop`: the phase handling of the vocoder,
    /// run as the hook of the transform.
    /// The state a silent frame leaves: no phase to carry on, and primed.
    pub(crate) fn silence(&mut self) {
        self.reset();
        self.primed = true;
    }

    pub(crate) fn rotate(
        &mut self,
        frame: &FrameContext,
        mut spectra: GridViewMut<'_, Complex<F>, Bin>,
        length: usize,
        hop: usize,
    ) {
        let bins = spectra.columns().get();
        let hops = frame.analysis_hop.map(|analysis| (analysis, hop));
        let rotation = self.solve(spectra.as_mut_slice(), hops, length);
        for row in spectra.as_mut_slice().chunks_exact_mut(bins) {
            for (bin, &rotate) in row.iter_mut().zip(rotation) {
                *bin = *bin * rotate;
            }
        }
    }

    /// The rotation of every bin for the frame whose channel spectra are `spectra`, one row of
    /// bins per channel.
    ///
    /// `hops` is `(analysis, synthesis)`, the frame's measured step through the input and the step
    /// the output takes, for every frame after the first; `length` is the window length. A frame
    /// with a bin that is not finite is not solved: the lock forgets its history, so the NaN or
    /// infinity does not latch. Allocates nothing.
    fn solve(
        &mut self,
        spectra: &[Complex<F>],
        hops: Option<(usize, usize)>,
        length: usize,
    ) -> &[Complex<F>] {
        let one = Complex::new(F::ONE, F::ZERO);
        self.rotation.fill(one);
        if !self.fold(spectra) {
            self.reset();
            return &self.rotation;
        }
        self.find_peaks();
        match hops.filter(|_| self.primed) {
            Some((analysis, synthesis)) => self.rotate_peaks(analysis, synthesis, length),
            // A frame that keeps its own phases measures nothing.
            None => self.frequency.fill(f64::NAN),
        }
        if self.transient {
            self.keep_risen();
        } else {
            self.risen.fill(false);
        }
        for ((previous, synthesized), (&reference, &rotation)) in self
            .previous
            .iter_mut()
            .zip(&mut self.synthesized)
            .zip(self.reference.iter().zip(&self.rotation))
        {
            *previous = reference;
            *synthesized = reference * rotation;
        }
        self.primed = true;
        &self.rotation
    }

    /// Gives every bin that has risen in the transient in hand its analysis phase (Röbel,
    /// "A new approach to transient processing in the phase vocoder", DAFx 2003: the phases of a
    /// transient's bins are reinitialised; the bins are told by their rise, as the percussive
    /// detector of Rubber Band tells them).
    fn keep_risen(&mut self) {
        let rise = F::from_design(RISE);
        let one = Complex::new(F::ONE, F::ZERO);
        for ((risen, rotation), (&power, previous)) in self
            .risen
            .iter_mut()
            .zip(&mut self.rotation)
            .zip(self.power.iter().zip(&self.previous))
        {
            *risen |= power > rise * previous.norm_sqr();
            if *risen {
                *rotation = one;
            }
        }
    }

    /// The reference: the channel sum, or the loudest channel's bin where the sum cancels. Whether
    /// every bin it read is finite.
    fn fold(&mut self, spectra: &[Complex<F>]) -> bool {
        let bins = self.reference.len();
        let floor = F::from_design(SUM_FLOOR);
        let mut poison = F::ZERO;
        for (k, reference) in self.reference.iter_mut().enumerate() {
            let mut sum = Complex::new(F::ZERO, F::ZERO);
            let (mut total, mut loudest, mut loudest_power) = (F::ZERO, 0, F::ZERO);
            for (c, spectrum) in spectra.chunks_exact(bins).enumerate() {
                let bin = spectrum[k];
                let power = bin.norm_sqr();
                poison += poison_of(bin);
                sum = sum + bin;
                total += power;
                if power > loudest_power {
                    (loudest, loudest_power) = (c, power);
                }
            }
            *reference = if sum.norm_sqr() >= floor * total {
                sum
            } else {
                spectra[loudest * bins + k]
            };
        }
        for (power, reference) in self.power.iter_mut().zip(&self.reference) {
            *power = reference.norm_sqr();
        }
        poison == F::ZERO
    }

    /// The bins whose power exceeds that of the two bins below and reaches that of the two above
    /// (so two peaks are never adjacent).
    fn find_peaks(&mut self) {
        self.peaks.clear();
        let power = &self.power;
        for k in 0..power.len() {
            let p = power[k];
            let left = (1..=2).all(|d| k < d || p > power[k - d]);
            let right = (1..=2).all(|d| k + d >= power.len() || p >= power[k + d]);
            if p > F::ZERO && left && right {
                // At most one peak per two bins, so the cap of `bins` is never reached.
                let room = self.peaks.len() < self.peaks.capacity();
                debug_assert!(room, "more peaks than bins");
                if room {
                    self.peaks.push(k);
                }
            }
        }
    }

    /// Solves each peak's rotation and spreads it over the bins up to the midpoint to its
    /// neighbouring peaks.
    fn rotate_peaks(&mut self, analysis: usize, synthesis: usize, length: usize) {
        let stretch = synthesis as f64 / analysis as f64;
        let bins = self.power.len();
        for (i, &peak) in self.peaks.iter().enumerate() {
            let current = self.reference[peak];
            let before = self.previous[peak];
            let mut measured_frequency = TAU * peak as f64 / length as f64;
            let carried = if before.norm_sqr() > F::ZERO && analysis > 0 {
                let expected = TAU * (peak as f64 * analysis as f64 / length as f64);
                let measured = arg(current * before.conj());
                let advance = expected + wrapped(measured - expected);
                measured_frequency = advance / analysis as f64;
                arg(self.synthesized[peak]) + advance * stretch
            } else if before.norm_sqr() > F::ZERO {
                // The same frame again measures nothing: the partial runs on as last measured, or
                // at its bin's frequency.
                if !self.frequency[peak].is_nan() {
                    measured_frequency = self.frequency[peak];
                }
                arg(self.synthesized[peak]) + measured_frequency * synthesis as f64
            } else {
                // A partial that was silent a frame ago has no advance to measure: it starts from
                // the phase it has.
                arg(current)
            };
            // The rotation `e^(i carried) * conj(current) / |current|`.
            let (re, im): (f64, f64) = (current.re.into(), current.im.into());
            let magnitude = magnitude(current);
            let (sin, cos) = libm::sincos(carried);
            let rotation = Complex::new(
                F::from_design((cos * re + sin * im) / magnitude),
                F::from_design((sin * re - cos * im) / magnitude),
            );
            let from = if i == 0 {
                0
            } else {
                (self.peaks[i - 1] + peak) / 2 + 1
            };
            let to = self
                .peaks
                .as_slice()
                .get(i + 1)
                .map_or(bins, |&next| (peak + next) / 2 + 1);
            self.rotation[from..to].fill(rotation);
            self.frequency[from..to].fill(measured_frequency);
        }
    }
}
