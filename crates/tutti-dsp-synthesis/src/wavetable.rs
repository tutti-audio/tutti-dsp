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

/// The number of samples in one stored waveform: a power of two from 16 to 65536.
///
/// `new` returns `None` for any other count and never rounds.
///
/// # Examples
///
/// ```
/// use tutti_dsp_synthesis::TableSize;
///
/// assert_eq!(TableSize::new(2048).map(TableSize::get), Some(2048));
/// assert_eq!(TableSize::new(1000), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(what = "a power of two from 16 to 65536", valid = |raw| raw.is_power_of_two() && raw >= 16 && raw <= 65_536))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct TableSize(usize);

/// Why a [`Wavetable`] cannot be built from some samples.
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

/// Stored waveforms that can be played at any pitch without aliasing.
///
/// A *wavetable* is one cycle of a waveform kept in memory, `N` samples long ([`TableSize`]), and
/// read round and round. The faster it is read, the higher the note.
///
/// Read fast, its upper harmonics would pass half the sample rate and come out as wrong pitches.
/// This is *aliasing*. So the table keeps several copies of each waveform, the *levels*, each with
/// fewer harmonics, and playing picks the ones that fit the pitch.
///
/// A table can hold several waveforms, chosen by a position from 0 (the first) to 1 (the last). Put
/// it in an [`Arc`] and every [`WavetableOscillator`] can share it.
///
/// # Examples
///
/// A table holding a sine. A sine has one harmonic, so all its levels are the same cycle:
///
/// ```
/// use tutti_dsp_synthesis::{TableSize, Wavetable};
///
/// let size = TableSize::new(64).unwrap();
/// // 64 samples have 5 levels.
/// let levels: Vec<f64> = (0..5 * 64)
///     .map(|i| (core::f64::consts::TAU * (i % 64) as f64 / 64.0).sin())
///     .collect();
/// let table = Wavetable::from_levels(size, levels).unwrap();
/// assert_eq!((table.waveforms(), table.mip_levels()), (1, 5));
/// // The top level keeps the fundamental only, the first one 16 harmonics.
/// assert_eq!((table.harmonics(0), table.harmonics(4)), (Some(16), Some(1)));
/// ```
///
/// # The levels
///
/// Each waveform has `L = log2(N) - 1` levels, from full harmonic content down to a plain sine.
/// Level `j` keeps the constant (DC) offset and the harmonics `1..=K_j`, with `K_j = N / 2^(j+2)`.
/// The levels are a *mip-map*, as used for textures in graphics.
///
/// # Building one
///
/// With the `fft` feature, `Wavetable::new` cuts the levels out of each waveform's spectrum.
/// [`from_levels`](Self::from_levels) takes levels that are already band-limited. It needs neither
/// the feature nor `std`, so it is how a target without `std` gets a table: from levels made at
/// build time, or summed from known harmonics.
///
/// # Background
///
/// The wavetable with a separately generated envelope is that of Julius O. Smith, *Spectral Audio
/// Signal Processing*, "Wavetable Synthesis". The band-limiting levels, the crossfade between them
/// and the error bound are this crate's own.
#[derive(Debug, Clone, PartialEq)]
pub struct Wavetable<F: Real> {
    size: TableSize,
    waveforms: usize,
    levels: usize,
    /// `[waveform][level][sample]`, each `size` samples.
    data: Vec<F>,
}

impl<F: Real> Wavetable<F> {
    /// Creates a table from levels that are already band-limited.
    ///
    /// `data` is `[waveform][level][sample]`: for each waveform its levels from level 0 up, each
    /// `size` samples of one cycle. The levels of a table read back with [`mip`](Self::mip) in that
    /// order rebuild it.
    ///
    /// Nothing checks that level `j` holds no harmonic above `N / 2^(j+2)`. A harmonic above that
    /// aliases when the level plays near its top pitch.
    ///
    /// # Errors
    ///
    /// - [`WavetableError::NoWaveforms`] if `data` is empty.
    /// - [`WavetableError::Levels`] if its length is not a whole number of waveforms of `L N`
    ///   samples.
    /// - [`WavetableError::NotFinite`] if a sample is NaN or infinite.
    ///
    /// See [`Wavetable`] for an example.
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

    /// Creates a table from `waveforms`, each a single cycle of `N` samples.
    ///
    /// This allocates and runs Fourier transforms, so call it while setting up, not in an audio
    /// callback. Wrap the result in an [`Arc`] to share it.
    ///
    /// # Errors
    ///
    /// Returns a [`WavetableError`] for no waveforms, a first waveform whose length is not a
    /// [`TableSize`], a waveform of another length, or a sample that is not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::Wavetable;
    ///
    /// let saw: Vec<f32> = (0..64).map(|i| i as f32 / 32.0 - 1.0).collect();
    /// let table = Wavetable::new(&[&saw]).unwrap();
    /// assert_eq!(table.harmonics(0), Some(16));
    /// ```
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

    /// Returns the number of samples in a waveform.
    #[must_use]
    pub fn size(&self) -> TableSize {
        self.size
    }

    /// Returns the number of waveforms.
    #[must_use]
    pub fn waveforms(&self) -> usize {
        self.waveforms
    }

    /// Returns the number of levels of each waveform, `log2(size) - 1`.
    #[must_use]
    pub fn mip_levels(&self) -> usize {
        self.levels
    }

    /// Returns how many harmonics `level` keeps, `size / 2^(level + 2)`.
    ///
    /// Returns `None` for a level the table does not have. See [`Wavetable`] for an example.
    #[must_use]
    pub fn harmonics(&self, level: usize) -> Option<usize> {
        (level < self.levels).then(|| harmonics(self.size.get(), level))
    }

    /// Returns the samples of level `index` of one waveform.
    ///
    /// Returns `None` for a waveform or a level the table does not have.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::{TableSize, Wavetable};
    ///
    /// let size = TableSize::new(16).unwrap();
    /// let table = Wavetable::from_levels(size, vec![0.0f32; 3 * 16]).unwrap();
    /// assert_eq!(table.mip(0, 2).map(<[f32]>::len), Some(16));
    /// assert_eq!(table.mip(0, 3), None);
    /// ```
    #[must_use]
    pub fn mip(&self, waveform: usize, index: usize) -> Option<&[F]> {
        if waveform >= self.waveforms || index >= self.levels {
            return None;
        }
        let n = self.size.get();
        let start = (waveform * self.levels + index) * n;
        Some(&self.data[start..start + n])
    }

    /// Returns how far the cubic read of `harmonic` can be from its true value, at unit amplitude.
    ///
    /// A harmonic of amplitude `a` is read within `a` times this.
    ///
    /// # Examples
    ///
    /// A longer table reads more exactly:
    ///
    /// ```
    /// use tutti_dsp_synthesis::{TableSize, Wavetable};
    ///
    /// let table = |n| {
    ///     let size = TableSize::new(n).unwrap();
    ///     let levels = (n.trailing_zeros() - 1) as usize;
    ///     Wavetable::from_levels(size, vec![0.0f64; levels * n]).unwrap()
    /// };
    /// assert!(table(2048).interpolation_error(1) < table(64).interpolation_error(1));
    /// ```
    ///
    /// # Background
    ///
    /// `E(h) = (4/81) w^3 + w^4 / 384` with `w = 2 pi h / N` for a table of `N` samples.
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

/// How a [`Wavetable`] is read between two of its samples.
///
/// This is *interpolation*. For a harmonic of unit amplitude, with `w = 2 pi h / N`: the nearest
/// sample is within `w / 2` of the true value, a line within `w^2 / 8`, and the cubic within
/// [`Wavetable::interpolation_error`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum WavetableInterpolation {
    /// Takes the nearest sample.
    Nearest,
    /// Draws a line between the two samples around the phase.
    Linear,
    /// Fits a curve through the four samples around it (Catmull-Rom cubic Hermite).
    #[default]
    Cubic,
}

/// How far a wavetable oscillator moves each sample, for one pitch.
///
/// It holds the step through the table, which levels and waveforms to read and how to read them.
/// Make one when the frequency or position changes. A block at one pitch needs only one.
///
/// # The position
///
/// A table of `M` waveforms is read at a position `p` from 0 to 1: waveform `p (M - 1)`, blending
/// the two on either side. Position `i / (M - 1)` plays waveform `i` alone, exactly.
///
/// # Which levels are read
///
/// Level `j` played at `f` has its top harmonic at `K_j f`, so nothing passes the Nyquist frequency
/// while `f <= f_j = fs / (2 K_j) = fs 2^(j+1) / N`.
///
/// A frequency is read from two neighbouring levels `m` and `m + 1`, crossfaded in `log2 f`. Here
/// `m` is the lowest level with `f <= f_m`, and level `m + 1` has the weight `log2(f / f_{m-1})`,
/// clamped to `0..=1`.
///
/// So the fade runs over the octave below `f_m`, and level `m` never plays above its limit. Below
/// `f_0 / 2` level 0 plays alone. The top level is safe up to the Nyquist frequency.
///
/// The crossfade moves no phase, so sweeping the pitch across a level boundary is smooth.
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
    /// Creates the step of `frequency` at `rate` over `table`, at `position` of its waveforms.
    ///
    /// The frequency is clamped between 0 and half the sample rate. One that is not finite stops
    /// the oscillator.
    ///
    /// See [`WavetableOscillator`] for an example.
    #[must_use]
    pub fn new(
        table: &Wavetable<F>,
        frequency: Hz,
        rate: SampleRate,
        position: Normalized,
    ) -> Self {
        Self::clamped(table, frequency, rate, position, PhaseIncrement::ZERO)
    }

    /// Creates a step whose frequency may be below 0 Hz, which plays the table backwards.
    ///
    /// That is what linear FM (frequency modulation) through 0 Hz needs. The frequency is limited
    /// to half the sample rate either way, and one that is not finite stops the oscillator. From 0
    /// Hz up it is [`new`](Self::new).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::{TableSize, Wavetable, WavetablePhase, WavetableStep};
    /// use tutti_units::{Hz, Normalized, SampleRate};
    ///
    /// let sine: Vec<f64> = (0..5 * 64)
    ///     .map(|i| (core::f64::consts::TAU * (i % 64) as f64 / 64.0).sin())
    ///     .collect();
    /// let table = Wavetable::from_levels(TableSize::new(64).unwrap(), sine).unwrap();
    /// let rate = SampleRate::HZ_48000;
    /// let back = WavetableStep::signed(&table, Hz::new(-12_000.0), rate, Normalized::MIN);
    /// let mut phase = WavetablePhase::new();
    /// phase.tick(&table, back);
    /// assert!((phase.tick(&table, back) + 1.0).abs() < 1e-6); // the trough comes first
    /// ```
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

    /// Returns this step reading between samples by `interpolation`. A new step uses the cubic.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::{TableSize, Wavetable, WavetableInterpolation, WavetableStep};
    /// use tutti_units::{Hz, Normalized, SampleRate};
    ///
    /// let table = Wavetable::from_levels(TableSize::new(16).unwrap(), vec![0.0f32; 48]).unwrap();
    /// let step = WavetableStep::new(&table, Hz::new(440.0), SampleRate::HZ_48000, Normalized::MIN);
    /// let cheap = step.with_interpolation(WavetableInterpolation::Linear);
    /// assert_ne!(cheap, step);
    /// ```
    #[must_use]
    pub fn with_interpolation(mut self, interpolation: WavetableInterpolation) -> Self {
        self.interpolation = interpolation;
        self
    }

    /// Returns this step reading only the lower of its two levels.
    ///
    /// That is half the reads and still has nothing above the Nyquist frequency. A sweep then jumps
    /// from one level to the next.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::{TableSize, Wavetable, WavetableStep};
    /// use tutti_units::{Hz, Normalized, SampleRate};
    ///
    /// let table = Wavetable::from_levels(TableSize::new(64).unwrap(), vec![0.0f32; 5 * 64]).unwrap();
    /// let step = WavetableStep::new(&table, Hz::new(1_000.0), SampleRate::HZ_48000, Normalized::MIN);
    /// assert_eq!(step.with_one_level().mip().1, 0.0);
    /// ```
    #[must_use]
    pub fn with_one_level(mut self) -> Self {
        self.crossfade = false;
        self.level_weight = F::ZERO;
        self
    }

    /// Returns the lower of the two levels read, and the weight of the one above it, from 0 to 1.
    #[must_use]
    pub fn mip(&self) -> (usize, F) {
        (self.level, self.level_weight)
    }

    /// Returns the lower of the two waveforms read, and the weight of the one above it, from 0 to
    /// 1.
    #[must_use]
    pub fn waveform(&self) -> (usize, F) {
        (self.waveform, self.waveform_weight)
    }
}

/// The position of a wavetable oscillator in its cycle, without the table.
///
/// Use it where something else owns the table and lends it to each call. A [`WavetableOscillator`]
/// is this plus a shared table, and produces the same samples.
///
/// It is `Copy` and owns no memory, so an audio thread can drop or replace it freely.
///
/// # Examples
///
/// Starting a quarter of the way round a sine gives its peak:
///
/// ```
/// use tutti_dsp_synthesis::{TableSize, Wavetable, WavetablePhase, WavetableStep};
/// use tutti_units::{Hz, Normalized, Phase, SampleRate};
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
    /// Creates a phase at the start of a cycle.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phase: RunningPhase::ZERO,
            offset: None,
        }
    }

    /// Creates a phase `phase` cycles from the start.
    ///
    /// See [`WavetablePhase`] for an example.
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

    /// Returns the sample of `table` at the current phase, then moves on by `step`.
    ///
    /// Build `step` over the same table. One built over a table with fewer levels or waveforms
    /// reads the nearest it has.
    ///
    /// See [`WavetablePhase`] for an example.
    #[inline]
    pub fn tick<F: Real>(&mut self, table: &Wavetable<F>, step: WavetableStep<F>) -> F {
        let y = table.blend(self.phase, step);
        self.phase = self.phase.wrapping_add(step.step);
        y
    }

    /// Like [`tick`](Self::tick), but reads at the phase plus `offset` cycles.
    ///
    /// This is *phase modulation*, the usual way to do FM. The offset moves what is read and never
    /// the phase itself. Any size and sign is taken modulo a cycle, and NaN or infinite reads as 0.
    ///
    /// The levels follow how fast the read position moves: `step` plus the change of the offset
    /// since the last call. The first call after [`new`](Self::new) or [`restart`](Self::restart)
    /// uses `step` alone, as does a call whose offset has not changed.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::{TableSize, Wavetable, WavetablePhase, WavetableStep};
    /// use tutti_units::{Hz, Normalized, PhaseIncrement, SampleRate};
    ///
    /// let sine: Vec<f64> = (0..5 * 64)
    ///     .map(|i| (core::f64::consts::TAU * (i % 64) as f64 / 64.0).sin())
    ///     .collect();
    /// let table = Wavetable::from_levels(TableSize::new(64).unwrap(), sine).unwrap();
    /// let still = WavetableStep::new(&table, Hz::ZERO, SampleRate::HZ_48000, Normalized::MIN);
    /// let mut phase = WavetablePhase::new();
    /// let y = phase.tick_modulated(&table, still, PhaseIncrement::new(0.25));
    /// assert!((y - 1.0).abs() < 1e-6);
    /// ```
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

/// An oscillator that plays a [`Wavetable`] at a pitch you may change every sample.
///
/// Each call takes a [`WavetableStep`], which holds the pitch. The phase runs on across steps, so
/// changing pitch or waveform does not click. Only [`restart`](Self::restart) returns to the start.
///
/// `clone` shares the table and copies the phase, so make one per note from one table.
///
/// For plain sine, saw and square waves, `Oscillator` of `tutti-dsp-oscillator` needs no table.
///
/// # Examples
///
/// A sine table played at 12 kHz, a quarter of a cycle per sample at 48 kHz:
///
/// ```
/// use std::sync::Arc;
/// use tutti_dsp_synthesis::{TableSize, Wavetable, WavetableOscillator, WavetableStep};
/// use tutti_units::{Hz, Normalized, SampleRate};
///
/// let levels: Vec<f64> = (0..5 * 64)
///     .map(|i| (core::f64::consts::TAU * (i % 64) as f64 / 64.0).sin())
///     .collect();
/// let size = TableSize::new(64).unwrap();
/// let table = Arc::new(Wavetable::from_levels(size, levels).unwrap());
/// let step = WavetableStep::new(&table, Hz::new(12_000.0), SampleRate::HZ_48000, Normalized::MIN);
/// let mut osc = WavetableOscillator::new(table);
/// assert!(osc.tick(step).abs() < 1e-9);
/// assert!((osc.tick(step) - 1.0).abs() < 1e-6); // the peak
/// ```
///
/// # How exact it is
///
/// The table is read by Catmull-Rom cubic Hermite interpolation ([`cubic_hermite`]) at the exact
/// phase, unless the step names another [`WavetableInterpolation`].
///
/// For a harmonic `h` of amplitude `a`, the cubic is within `a E(h)`, with
/// `E(h) = (4/81) w^3 + w^4 / 384` and `w = 2 pi h / N`. The level choice keeps every stored
/// harmonic below the Nyquist frequency. So the sum of these errors is the whole difference from
/// the band-limited wave, aliasing included. Twice it bounds any partial in the output that the
/// table does not hold.
///
/// The bound is the Hermite basis maxima `4/27`, twice, times the central-difference tangent error
/// `w^3 / 6`, plus the Hermite remainder `w^4 / 384`.
#[derive(Clone, Debug)]
pub struct WavetableOscillator<F: Real> {
    table: Arc<Wavetable<F>>,
    phase: WavetablePhase,
}

impl<F: Real> WavetableOscillator<F> {
    /// Creates an oscillator of `table` at the start of the cycle.
    ///
    /// See [`WavetableOscillator`] for an example.
    #[must_use]
    pub fn new(table: Arc<Wavetable<F>>) -> Self {
        Self {
            table,
            phase: WavetablePhase::new(),
        }
    }

    /// Creates an oscillator of `table` starting `phase` cycles in.
    ///
    /// See [`WavetablePhase`] for an example of a starting phase.
    #[must_use]
    pub fn with_phase(table: Arc<Wavetable<F>>, phase: Phase) -> Self {
        Self {
            table,
            phase: WavetablePhase::with_phase(phase),
        }
    }

    /// Returns the table it reads.
    #[must_use]
    pub fn table(&self) -> &Arc<Wavetable<F>> {
        &self.table
    }

    /// Returns the phase to 0 and forgets the offset of the last
    /// [`tick_modulated`](Self::tick_modulated).
    pub fn restart(&mut self) {
        self.phase.restart();
    }

    /// Returns the sample at the current phase, then moves on by `step`.
    ///
    /// Build `step` over this oscillator's table. One built over a table with fewer levels or
    /// waveforms reads the nearest it has.
    ///
    /// See [`WavetableOscillator`] for an example.
    #[inline]
    pub fn tick(&mut self, step: WavetableStep<F>) -> F {
        self.phase.tick(&self.table, step)
    }

    /// Phase modulation: [`WavetablePhase::tick_modulated`] over this oscillator's table.
    ///
    /// See [`WavetablePhase::tick_modulated`] for an example.
    #[inline]
    pub fn tick_modulated(&mut self, step: WavetableStep<F>, offset: PhaseIncrement) -> F {
        self.phase.tick_modulated(&self.table, step, offset)
    }

    /// Fills `output` with the next samples at one `step`. This never allocates.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tutti_dsp_synthesis::{TableSize, Wavetable, WavetableOscillator, WavetableStep};
    /// use tutti_units::{Hz, Normalized, SampleRate};
    ///
    /// let levels = vec![0.0f32; 5 * 64];
    /// let table = Arc::new(Wavetable::from_levels(TableSize::new(64).unwrap(), levels).unwrap());
    /// let step = WavetableStep::new(&table, Hz::new(440.0), SampleRate::HZ_48000, Normalized::MIN);
    /// let mut output = [1.0f32; 8];
    /// WavetableOscillator::new(table).process(step, &mut output);
    /// assert_eq!(output, [0.0; 8]); // a table of silence
    /// ```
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
