use alloc::sync::Arc;
#[cfg(feature = "fft")]
use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "fft")]
use realfft::RealFftPlanner;
use tutti_dsp_interpolation::{cubic_hermite, lerp};
use tutti_units::{
    Hz, Normalized, Phase, PhaseIncrement, PhaseStep, Real, RunningPhase, SampleRate, Unit,
};

/// The samples in one waveform of a [`Wavetable`]: a power of two from 16 to 65536.
///
/// `new` refuses any other count and never rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(what = "a power of two from 16 to 65536", valid = |raw| raw.is_power_of_two() && raw >= 16 && raw <= 65_536))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct TableSize(usize);

/// Why a [`Wavetable`] cannot be built from some waveforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum WavetableError {
    /// No waveforms were given.
    #[error("a wavetable has at least one waveform")]
    NoWaveforms,
    /// The first waveform's length is not a [`TableSize`].
    #[error("the waveform length is not a table size: {0}")]
    Size(#[from] tutti_units::OutOfRange<TableSize>),
    /// A waveform is not as long as the first.
    #[error("waveform {waveform} is not as long as waveform 0")]
    Mismatch {
        /// The index of the waveform.
        waveform: usize,
    },
    /// The samples given as levels are not a whole number of waveforms, each every level of the
    /// size.
    #[error("{samples} samples are not the mip levels of a whole number of waveforms")]
    Levels {
        /// The samples given.
        samples: usize,
    },
    /// A waveform holds a NaN or an infinity.
    #[error("waveform {waveform} holds a sample that is not finite")]
    NotFinite {
        /// The index of the waveform.
        waveform: usize,
    },
}

/// A set of single-cycle waveforms, band-limited at each pitch by a mip-map of levels, so that
/// each can be played at any pitch without aliasing.
///
/// The table and its separately generated envelope are after Julius O. Smith, *Spectral Audio
/// Signal Processing*, "Wavetable Synthesis"; the band-limiting mip-map cut by FFT, the level
/// crossfade in `log2 f` and the interpolation bound are this crate's.
///
/// A table holds one or more waveforms of `N` samples each ([`TableSize`], a power of two), and is
/// shared in an [`Arc`] by every [`WavetableOscillator`] that plays it. Each waveform is stored at
/// `L = log2(N) - 1` levels, from the full harmonic content down to a plain sine; a
/// [`WavetableOscillator`] picks and blends the levels for the pitch it plays (a mip-map, as in
/// image textures). Level `j` keeps the DC bin and the harmonics `1..=K_j` with
/// `K_j = N / 2^(j+2)` and none above. Level 0 is a table with a factor two of oversampling over
/// its harmonics; the top level is the fundamental alone.
///
/// There are two ways to a table. With the `fft` feature `new` cuts the levels out of each
/// waveform's DFT, by an inverse FFT of the cut spectrum (run in `f64`, narrowed once to `F`).
/// [`from_levels`](Self::from_levels) takes levels that are band-limited already, needs no FFT and
/// no `std`, and so is how a target without `std` gets a table: from levels made at build time and
/// kept, or summed from known harmonics.
///
/// A waveform is chosen by a position in `0..=1`: 0 is the first waveform and 1 the last (see
/// [`WavetableStep`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Wavetable<F: Real> {
    size: TableSize,
    waveforms: usize,
    levels: usize,
    /// `[waveform][level][sample]`, each `size` samples.
    data: Vec<F>,
}

impl<F: Real> Wavetable<F> {
    /// A table of levels that are band-limited already, `[waveform][level][sample]`: for each
    /// waveform its `L = log2(N) - 1` levels from level 0 up, each `N = size` samples of one cycle.
    /// The levels of a table, read back through [`mip`](Self::mip) in that order, rebuild it.
    ///
    /// That level `j` holds no harmonic above `N / 2^(j+2)` is the caller's to keep: nothing here
    /// measures it, and a harmonic above it aliases when the level plays near its top pitch.
    ///
    /// # Errors
    ///
    /// [`WavetableError::NoWaveforms`] for no samples, [`WavetableError::Levels`] for a count that
    /// is not a whole number of waveforms of `L N` samples, and [`WavetableError::NotFinite`] for a
    /// sample that is not finite.
    pub fn from_levels(size: TableSize, data: Vec<F>) -> Result<Self, WavetableError> {
        let n = size.get();
        let levels = levels(n);
        let waveform_samples = levels * n;
        if data.is_empty() {
            return Err(WavetableError::NoWaveforms);
        }
        if !data.len().is_multiple_of(waveform_samples) {
            return Err(WavetableError::Levels {
                samples: data.len(),
            });
        }
        if let Some(at) = data.iter().position(|&s| !Into::<f64>::into(s).is_finite()) {
            return Err(WavetableError::NotFinite {
                waveform: at / waveform_samples,
            });
        }
        Ok(Self {
            size,
            waveforms: data.len() / waveform_samples,
            levels,
            data,
        })
    }

    /// The table of `waveforms`, each a single cycle of `N` samples. A table is shared between
    /// oscillators in an [`Arc`], which the caller wraps it in. This allocates and runs the
    /// transforms: call it while setting up, not from the audio callback.
    ///
    /// # Errors
    ///
    /// [`WavetableError`] for no waveforms, a first waveform whose length is not a [`TableSize`], a
    /// waveform of another length, or a sample that is not finite.
    #[cfg(feature = "fft")]
    #[expect(
        clippy::missing_panics_doc,
        reason = "the transforms are planned for the waveform's length and run over buffers of it, which is all they refuse"
    )]
    pub fn new(waveforms: &[&[F]]) -> Result<Self, WavetableError> {
        let first = waveforms.first().ok_or(WavetableError::NoWaveforms)?;
        let size = TableSize::try_from(first.len())?;
        let n = size.get();
        let levels = levels(n);
        let mut planner = RealFftPlanner::<f64>::new();
        let forward = planner.plan_fft_forward(n);
        let inverse = planner.plan_fft_inverse(n);
        let mut scratch = forward.make_scratch_vec();
        let mut inverse_scratch = inverse.make_scratch_vec();
        let mut x = vec![0.0f64; n];
        let mut bins = forward.make_output_vec();
        let mut cut = inverse.make_input_vec();
        let mut data = Vec::with_capacity(waveforms.len() * levels * n);
        for (waveform, samples) in waveforms.iter().enumerate() {
            if samples.len() != n {
                return Err(WavetableError::Mismatch { waveform });
            }
            for (d, &s) in x.iter_mut().zip(*samples) {
                *d = s.into();
                if !d.is_finite() {
                    return Err(WavetableError::NotFinite { waveform });
                }
            }
            // `x` and `bins` are the plan's own lengths, so the transform cannot refuse them.
            forward
                .process_with_scratch(&mut x, &mut bins, &mut scratch)
                .expect("the waveform and its spectrum are the plan's lengths");
            for level in 0..levels {
                let keep = harmonics(n, level);
                for (k, (c, b)) in cut.iter_mut().zip(&bins).enumerate() {
                    *c = if k <= keep { *b } else { Default::default() };
                }
                // The DC bin is real by construction and the cut zeroes the Nyquist bin.
                cut[0].im = 0.0;
                inverse
                    .process_with_scratch(&mut cut, &mut x, &mut inverse_scratch)
                    .expect("the spectrum and its waveform are the plan's lengths");
                data.extend(x.iter().map(|&v| F::from_design(v / n as f64)));
            }
        }
        Ok(Self {
            size,
            waveforms: waveforms.len(),
            levels,
            data,
        })
    }

    /// The samples in a waveform.
    #[must_use]
    pub fn size(&self) -> TableSize {
        self.size
    }

    /// The waveforms.
    #[must_use]
    pub fn waveforms(&self) -> usize {
        self.waveforms
    }

    /// The number of mip-map levels of each waveform, `log2(size) - 1`.
    #[must_use]
    pub fn mip_levels(&self) -> usize {
        self.levels
    }

    /// The harmonics `level` keeps, `size / 2^(level + 2)`; `None` for a level the table does not
    /// have.
    #[must_use]
    pub fn harmonics(&self, level: usize) -> Option<usize> {
        (level < self.levels).then(|| harmonics(self.size.get(), level))
    }

    /// Mip level `index` of one waveform, `size` samples; `None` for a waveform or a level the table
    /// does not have.
    #[must_use]
    pub fn mip(&self, waveform: usize, index: usize) -> Option<&[F]> {
        if waveform >= self.waveforms || index >= self.levels {
            return None;
        }
        let n = self.size.get();
        let start = (waveform * self.levels + index) * n;
        Some(&self.data[start..start + n])
    }

    /// The interpolation error of reading a harmonic of unit amplitude: `E(h) = (4/81) w^3 + w^4 /
    /// 384` with `w = 2 pi h / N` for the table's `N` samples. A harmonic of amplitude `a` is read within `a E(h)`.
    #[must_use]
    pub fn interpolation_error(&self, harmonic: usize) -> f64 {
        let w = core::f64::consts::TAU * harmonic as f64 / self.size.get() as f64;
        4.0 / 81.0 * w * w * w + w * w * w * w / 384.0
    }

    /// The lower of the two levels that a phase moving `cycles` a sample reads, and the weight of
    /// the one above it (see [`WavetableStep`]).
    fn levels_at(&self, cycles: f64) -> (usize, F) {
        let top = self.levels - 1;
        if cycles <= 0.0 {
            return (0, F::ZERO);
        }
        // `log2(f / f_0) + 1`, with `f_j = fs 2^(j + 1) / n`: level `m` is the least with
        // `f <= f_m`, and `log2(f / f_{m-1}) = log2 r - m`.
        let r = Real::log2(cycles * self.size.get() as f64);
        let m = Real::ceil(r - 1.0).max(0.0) as usize;
        if m >= top {
            (top, F::ZERO)
        } else {
            (m, F::from_design((r - m as f64).clamp(0.0, 1.0)))
        }
    }

    /// The sample at `phase` of the levels and waveforms that `step` names, blended.
    #[inline]
    fn blend(&self, phase: RunningPhase, step: WavetableStep<F>) -> F {
        let top = self.levels - 1;
        let last = self.waveforms - 1;
        let on_level = |level: usize| {
            let level = level.min(top);
            let waveform = step.waveform.min(last);
            let a = self.read(waveform, level, phase, step.interpolation);
            if step.waveform_weight == F::ZERO || waveform == last {
                a
            } else {
                lerp(
                    a,
                    self.read(waveform + 1, level, phase, step.interpolation),
                    step.waveform_weight,
                )
            }
        };
        let low = on_level(step.level);
        if step.level_weight == F::ZERO {
            low
        } else {
            lerp(low, on_level(step.level + 1), step.level_weight)
        }
    }

    /// The sample of `level` of `waveform` at the running phase `phase`, by `interpolation`.
    #[inline]
    fn read(
        &self,
        waveform: usize,
        level: usize,
        phase: RunningPhase,
        interpolation: WavetableInterpolation,
    ) -> F {
        let n = self.size.get();
        // The phase as `f64` cycles (53 bits, exact), times the power of two `n`: the table
        // position, whose whole part is the index and whose rest is the Hermite fraction.
        let position = f64::from_phase(phase) * n as f64;
        let i = position as usize;
        let t = F::from_design(position - i as f64);
        let start = (waveform * self.levels + level) * n;
        let point = |k: usize| self.data[start + (i.wrapping_add(k) & (n - 1))];
        match interpolation {
            WavetableInterpolation::Nearest => {
                if position - (i as f64) < 0.5 {
                    point(0)
                } else {
                    point(1)
                }
            }
            WavetableInterpolation::Linear => lerp(point(0), point(1), t),
            WavetableInterpolation::Cubic => {
                cubic_hermite(point(n - 1), point(0), point(1), point(2), t)
            }
        }
    }
}

/// The mip levels of a table of `size` samples, `log2(size) - 1`.
fn levels(size: usize) -> usize {
    size.trailing_zeros() as usize - 1
}

/// The harmonics level `level` of a table of `size` samples keeps.
fn harmonics(size: usize, level: usize) -> usize {
    size >> (level + 2)
}

/// How a [`Wavetable`] is read between its samples. For a harmonic of unit amplitude, with
/// `w = 2 pi h / N`: the sample nearest is within `w / 2` of it, a line within `w^2 / 8` and the
/// cubic within [`interpolation_error`](Wavetable::interpolation_error).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum WavetableInterpolation {
    /// The sample nearest the phase.
    Nearest,
    /// A line between the two samples around the phase.
    Linear,
    /// Catmull-Rom cubic Hermite over the four around it.
    #[default]
    Cubic,
}

/// One sample's advance of a [`WavetableOscillator`]: the phase step, the pair of levels and their
/// weight, and the pair of waveforms and theirs, for one frequency and position.
///
/// Built when the frequency or the position changes; the levels and the waveforms are chosen here, so
/// a block that holds both builds one.
///
/// # Level selection
///
/// Level `j` played at `f` puts its top harmonic at `K_j f`, so it has no partial above the
/// Nyquist while `f <= f_j = fs / (2 K_j)`, which is `fs 2^(j+1) / N`. A frequency `f` is read from
/// two adjacent levels `m` and `m + 1`, crossfaded linearly in `log2 f`, where `m` is the least
/// level with `f <= f_m` and the weight of level `m + 1` is `log2(f / f_{m-1})` clamped to `0..=1`:
/// the fade runs over the octave below `f_m`, so level `m + 1` plays alone from `f_m` up, and level
/// `m` is never played above its own limit. Below `f_0 / 2` level 0 plays alone, and the top level
/// has no partial above the Nyquist up to the Nyquist itself. A frequency outside `0..=Nyquist` is
/// clamped for the step.
///
/// The crossfade moves no phase, so a sweep through a level boundary is continuous: the output is
/// a convex blend of two band-limited tables read at one phase.
///
/// A frequency with a sign ([`signed`](Self::signed)) reads the table backwards below 0 Hz, and
/// the levels are chosen by its size.
///
/// # The waveform position
///
/// A table of `M` waveforms is read at a [`Normalized`] position `p`: waveform `p (M - 1)`, the two
/// waveforms either side of it crossfaded linearly by the fractional part. Position `i / (M - 1)`
/// plays waveform `i` alone, exactly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WavetableStep<F: Real> {
    step: PhaseStep,
    level: usize,
    level_weight: F,
    waveform: usize,
    waveform_weight: F,
    interpolation: WavetableInterpolation,
    /// Whether the two levels are blended.
    crossfade: bool,
}

impl<F: Real> WavetableStep<F> {
    /// The step of `frequency` at `rate` over `table`, at `position` of its waveforms. The frequency
    /// is clamped to `0..=Nyquist` and one that is not finite stops the phase.
    #[must_use]
    pub fn new(
        table: &Wavetable<F>,
        frequency: Hz,
        rate: SampleRate,
        position: Normalized,
    ) -> Self {
        Self::clamped(table, frequency, rate, position, PhaseIncrement::ZERO)
    }

    /// The step of a frequency with a sign at `rate`: below 0 Hz the phase runs backwards, as
    /// linear FM through 0 Hz asks. A frequency beyond half the sample rate either way is limited
    /// to it, and one that is not finite stops the phase. From 0 Hz up it is [`new`](Self::new).
    #[must_use]
    pub fn signed(
        table: &Wavetable<F>,
        frequency: Hz,
        rate: SampleRate,
        position: Normalized,
    ) -> Self {
        Self::clamped(table, frequency, rate, position, -PhaseIncrement::NYQUIST)
    }

    /// The step of `frequency` kept from `least` to the Nyquist.
    fn clamped(
        table: &Wavetable<F>,
        frequency: Hz,
        rate: SampleRate,
        position: Normalized,
        least: PhaseIncrement,
    ) -> Self {
        let cycles =
            PhaseIncrement::from_frequency(Hz::finite(frequency.get()).unwrap_or(Hz::ZERO), rate)
                .clamp(least, PhaseIncrement::NYQUIST);
        let (level, level_weight) = table.levels_at(cycles.get().abs());
        let x = position.get() * (table.waveforms - 1) as f64;
        let waveform = (x as usize).min(table.waveforms - 1);
        let waveform_weight = if waveform + 1 < table.waveforms {
            x - waveform as f64
        } else {
            0.0
        };
        Self {
            step: PhaseStep::from(cycles),
            level,
            level_weight,
            waveform,
            waveform_weight: F::from_design(waveform_weight),
            interpolation: WavetableInterpolation::Cubic,
            crossfade: true,
        }
    }

    /// This step, read between the samples by `interpolation`; a new step reads by the cubic.
    #[must_use]
    pub fn with_interpolation(mut self, interpolation: WavetableInterpolation) -> Self {
        self.interpolation = interpolation;
        self
    }

    /// This step reading the lower of its two mip levels alone, which has no partial above the
    /// Nyquist either: half the reads, and a sweep through a level boundary steps from one level
    /// to the next.
    #[must_use]
    pub fn with_one_level(mut self) -> Self {
        self.crossfade = false;
        self.level_weight = F::ZERO;
        self
    }

    /// The lower of the two mip levels read, and the weight of the next one above it, `0..=1`.
    #[must_use]
    pub fn mip(&self) -> (usize, F) {
        (self.level, self.level_weight)
    }

    /// The lower of the two waveforms read, and the weight of the next one above it, `0..=1`.
    #[must_use]
    pub fn waveform(&self) -> (usize, F) {
        (self.waveform, self.waveform_weight)
    }
}

/// The running phase of a wavetable oscillator, without its table: what a voice keeps where
/// something else owns the table and lends it to each call. A [`WavetableOscillator`] is one with
/// a share in its table, and renders the same samples.
///
/// It is `Copy` and holds nothing to free, so an audio thread drops or replaces it freely.
///
/// # Examples
///
/// ```
/// use tutti_dsp_synthesis::{TableSize, Wavetable, WavetablePhase, WavetableStep};
/// use tutti_units::{Hz, Normalized, Phase, SampleRate, Unit};
///
/// let levels: Vec<f64> = (0..5 * 64)
///     .map(|i| (core::f64::consts::TAU * (i % 64) as f64 / 64.0).sin())
///     .collect();
/// let table = Wavetable::from_levels(TableSize::new(64).unwrap(), levels).unwrap();
/// let step = WavetableStep::new(&table, Hz::ZERO, SampleRate::HZ_48000, Normalized::MIN);
/// let mut phase = WavetablePhase::with_phase(Phase::wrapped(0.25).unwrap());
/// assert!((phase.tick(&table, step) - 1.0).abs() < 1e-6);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WavetablePhase {
    phase: RunningPhase,
    /// The offset of the last [`tick_modulated`](Self::tick_modulated), which the next one takes
    /// its speed from.
    offset: Option<PhaseStep>,
}

impl WavetablePhase {
    /// At the start of a cycle.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phase: RunningPhase::ZERO,
            offset: None,
        }
    }

    /// At `phase` cycles from the start.
    #[must_use]
    pub fn with_phase(phase: Phase) -> Self {
        Self {
            phase: RunningPhase::at(phase),
            offset: None,
        }
    }

    /// Returns the phase to 0 and forgets the offset of the last
    /// [`tick_modulated`](Self::tick_modulated).
    pub fn restart(&mut self) {
        *self = Self::new();
    }

    /// The sample of `table` at the current phase, then the phase advanced by `step`. `step` is
    /// built over that table: one built over a table with fewer levels or waveforms reads the
    /// nearest it has.
    #[inline]
    pub fn tick<F: Real>(&mut self, table: &Wavetable<F>, step: WavetableStep<F>) -> F {
        let y = table.blend(self.phase, step);
        self.phase = self.phase.wrapping_add(step.step);
        y
    }

    /// The sample of `table` at the phase plus `offset` cycles, then the phase advanced by `step`:
    /// phase modulation, as `Oscillator::tick_modulated` of `tutti-dsp-oscillator`. The offset
    /// moves what is read and never the phase; any size and sign is taken modulo a cycle, and NaN
    /// or infinite reads as 0.
    ///
    /// The mip levels are those of the way the read phase has moved since the last call: `step`
    /// plus the change of the offset, taken modulo a cycle to the nearer side. The first call
    /// after [`new`](Self::new) or [`restart`](Self::restart) takes `step` alone, as does one
    /// whose offset has not changed.
    #[inline]
    pub fn tick_modulated<F: Real>(
        &mut self,
        table: &Wavetable<F>,
        step: WavetableStep<F>,
        offset: PhaseIncrement,
    ) -> F {
        const CYCLE: f64 = 18_446_744_073_709_551_616.0;
        let offset = PhaseStep::from(offset);
        let moved = offset
            .get()
            .wrapping_sub(self.offset.map_or(offset.get(), PhaseStep::get));
        let mut read = step;
        if moved != 0 {
            let velocity = step.step.get().wrapping_add(moved) as i64;
            (read.level, read.level_weight) =
                table.levels_at(velocity.unsigned_abs() as f64 / CYCLE);
            if !step.crossfade {
                read.level_weight = F::ZERO;
            }
        }
        let y = table.blend(self.phase.wrapping_add(offset), read);
        self.phase = self.phase.wrapping_add(step.step);
        self.offset = Some(offset);
        y
    }
}

/// A scalar wavetable oscillator: a [`WavetablePhase`] reading a shared [`Wavetable`] at a frequency
/// that may change every sample, given as a [`WavetableStep`].
///
/// `Clone` shares the table and copies the phase, so a voice is built per note from one table.
/// The phase runs on across steps of different frequency and position, so a change of either does
/// not click; only [`restart`](Self::restart) returns the phase to 0.
///
/// # Interpolation and its bound
///
/// A table is read by Catmull-Rom cubic Hermite interpolation ([`cubic_hermite`]) at the phase,
/// taken exactly from the running phase's count (a step may name another
/// [`WavetableInterpolation`]). For a harmonic `h` of amplitude `a`, sampled at
/// `N` points per cycle with `w = 2 pi h / N`, the interpolation error is at most `a E(h)` with
/// `E(h) = (4/81) w^3 + w^4 / 384`: the Hermite basis maxima `4/27` twice, times the
/// central-difference tangent error `w^3 / 6`, plus the Hermite remainder `w^4 / 384`. Level
/// selection puts no kept harmonic above Nyquist, so this error
/// ([`interpolation_error`](Wavetable::interpolation_error)), summed over a level's harmonics, is
/// the whole deviation of the output from the band-limited table's exact value, aliasing
/// included, and twice it bounds the amplitude of any single partial in the output that the
/// table does not hold.
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use tutti_dsp_synthesis::{TableSize, Wavetable, WavetableOscillator, WavetableStep};
/// use tutti_units::{Hz, Normalized, SampleRate, Unit};
///
/// // A sine holds one harmonic, so all five levels of a table of 64 samples are the same cycle.
/// let levels: Vec<f64> = (0..5 * 64)
///     .map(|i| (core::f64::consts::TAU * (i % 64) as f64 / 64.0).sin())
///     .collect();
/// let size = TableSize::new(64).unwrap();
/// let table = Arc::new(Wavetable::from_levels(size, levels).unwrap());
/// let step = WavetableStep::new(&table, Hz::new(12_000.0), SampleRate::HZ_48000, Normalized::MIN);
/// let mut osc = WavetableOscillator::new(table);
/// assert!(osc.tick(step).abs() < 1e-9);
/// // A quarter of a cycle later: the peak.
/// assert!((osc.tick(step) - 1.0).abs() < 1e-6);
/// ```
#[derive(Clone, Debug)]
pub struct WavetableOscillator<F: Real> {
    table: Arc<Wavetable<F>>,
    phase: WavetablePhase,
}

impl<F: Real> WavetableOscillator<F> {
    /// An oscillator of `table` at phase 0.
    #[must_use]
    pub fn new(table: Arc<Wavetable<F>>) -> Self {
        Self {
            table,
            phase: WavetablePhase::new(),
        }
    }

    /// An oscillator of `table` at `phase` cycles from the start.
    #[must_use]
    pub fn with_phase(table: Arc<Wavetable<F>>, phase: Phase) -> Self {
        Self {
            table,
            phase: WavetablePhase::with_phase(phase),
        }
    }

    /// The table it reads.
    #[must_use]
    pub fn table(&self) -> &Arc<Wavetable<F>> {
        &self.table
    }

    /// Returns the phase to 0 and forgets the offset of the last
    /// [`tick_modulated`](Self::tick_modulated).
    pub fn restart(&mut self) {
        self.phase.restart();
    }

    /// The sample at the current phase, then the phase advanced by `step`. `step` is built over
    /// this oscillator's table: one built over a table with fewer levels or waveforms reads the
    /// nearest it has.
    #[inline]
    pub fn tick(&mut self, step: WavetableStep<F>) -> F {
        self.phase.tick(&self.table, step)
    }

    /// [`WavetablePhase::tick_modulated`] over this oscillator's table: phase modulation.
    #[inline]
    pub fn tick_modulated(&mut self, step: WavetableStep<F>, offset: PhaseIncrement) -> F {
        self.phase.tick_modulated(&self.table, step, offset)
    }

    /// Renders `output.len()` frames at one `step`, overwriting `output`. Allocates nothing.
    pub fn process(&mut self, step: WavetableStep<F>, output: &mut [F]) {
        for y in output {
            *y = self.tick(step);
        }
    }
}

#[cfg(test)]
mod level_tests;
#[cfg(all(test, feature = "fft"))]
mod tests;
