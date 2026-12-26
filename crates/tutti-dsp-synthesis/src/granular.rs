use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use tutti_buffers::{Float, PlanesBuf, PlanesMut};
use tutti_dsp_interpolation::cubic_hermite;
use tutti_dsp_noise::{Noise, NoiseColour};
use tutti_dsp_window::{CosineWindow, Window};
use tutti_units::{
    Bipolar, Cents, Hz, Losses, Normalized, PlaybackRate, ReadPosition, Real, SampleRate,
    SampleSpan, Samples, Seconds, Unit,
};

/// The most grains that sound at once, from 1 to 1024.
///
/// `new` returns `None` outside the range and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_synthesis::MaxGrains;
///
/// assert!(MaxGrains::new(32).is_some());
/// assert!(MaxGrains::new(0).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 1024))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct MaxGrains(u16);

/// The points of the window a grain reads: a power of two, so the read wraps with a mask.
const WINDOW_POINTS: usize = 4096;

/// How a cloud of grains is made: how often, how long, from where, at what pitch and how randomly.
///
/// A *grain* is a very short piece of a recording with a soft start and end. The settings are read
/// when a grain starts, so a change applies from the next grain.
///
/// # Examples
///
/// ```
/// use tutti_dsp_synthesis::GrainSettings;
/// use tutti_units::{Cents, Hz, Normalized, Seconds};
///
/// let settings = GrainSettings {
///     position: Normalized::new(0.3).unwrap(), // 30 % into the recording
///     pitch: Cents::new(700.0),                // a fifth up
///     position_jitter: Normalized::new(0.05).unwrap(),
///     timing_jitter: Normalized::new(0.25).unwrap(),
///     ..GrainSettings::new(Hz::new(20.0), Seconds::new(0.08))
/// };
/// # let _ = settings;
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrainSettings {
    /// Grains started per second.
    ///
    /// One that is not above zero or not finite starts none. At most one grain starts per frame, so
    /// a density above the sample rate is limited to it.
    pub density: Hz,
    /// How long a grain lasts, at least one frame.
    pub length: Seconds,
    /// Where in the recording a grain starts, before jitter: 0 is its first frame and 1 its end.
    pub position: Normalized,
    /// The pitch a grain is read at, against the recording's own, in cents (100 to a semitone).
    ///
    /// Limited to `+-2400` cents, a [`PlaybackRate`] of 0.25 to 4.
    pub pitch: Cents,
    /// How far a grain's start may stray from `position`, uniformly to either side, as a fraction
    /// of the recording. The result stays within the recording.
    pub position_jitter: Normalized,
    /// How far each grain may start from its regular time, as a fraction of the time between
    /// grains. The average density does not change.
    pub timing_jitter: Normalized,
}

impl GrainSettings {
    /// Returns settings for grains of `length` started `density` times a second.
    ///
    /// They read from the start of the recording, at its own pitch, with no jitter.
    ///
    /// See [`GrainSettings`] for an example.
    #[must_use]
    pub const fn new(density: Hz, length: Seconds) -> Self {
        Self {
            density,
            length,
            position: Normalized::MIN,
            pitch: Cents::new(0.0),
            position_jitter: Normalized::MIN,
            timing_jitter: Normalized::MIN,
        }
    }
}

/// When a grain starts and where it reads from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrainStart {
    /// The output frame of the grain's first sample.
    pub frame: Samples,
    /// Where its first sample is in the recording: 0 is the first frame, 1 the end.
    pub position: Normalized,
}

/// Decides when grains start and where they read from.
///
/// The same seed and settings give the same [`GrainStart`]s every time. [`Granular`] uses one; use
/// it yourself if you play grains your own way.
///
/// # Examples
///
/// Ten grains a second at 1 kHz start every 100 frames:
///
/// ```
/// use tutti_dsp_synthesis::{GrainScheduler, GrainSettings};
/// use tutti_units::{Hz, SampleRate, Samples, Seconds};
///
/// let rate = SampleRate::new(1_000.0).unwrap();
/// let settings = GrainSettings::new(Hz::new(10.0), Seconds::new(0.05));
/// let mut scheduler = GrainScheduler::new(1);
/// let first = scheduler.restart(Samples::new(0), &settings, rate).unwrap();
/// let second = scheduler.next(&settings, rate).unwrap();
/// assert_eq!((first.frame.get(), second.frame.get()), (0, 100));
/// ```
///
/// # Timing
///
/// Onset `k` of a run is at the whole frame of `k * rate / density` after the run's first. It is
/// computed from `k`, never added up, so it stays exact however long the run: `7 * 48000 / 7` is
/// 48000, not one frame short.
///
/// Jitter moves each onset from its own regular time, not from the one before, so it does not build
/// up and the average density is unchanged. A change of density starts a new run from the last
/// onset's regular time.
///
/// Each onset draws two random numbers, one for its time and one for its position, whatever the
/// settings.
#[derive(Clone, Debug)]
pub struct GrainScheduler {
    seed: u64,
    /// The white stream the onsets' jitter is drawn from, uniform in `[-1, 1)`.
    draws: Noise<f64>,
    /// The nominal time of the run's onset 0, in output frames from the start.
    base: SampleSpan,
    /// The index of the last onset in the run.
    index: u64,
    /// The density of the run.
    density: Hz,
}

impl GrainScheduler {
    /// Creates a scheduler with the random stream that `seed` names.
    ///
    /// See [`GrainScheduler`] for an example.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            draws: Noise::new(NoiseColour::White, seed),
            base: SampleSpan::MIN,
            index: 0,
            density: Hz::ZERO,
        }
    }

    /// Starts the random stream again and forgets the run, as if new.
    pub fn reseed(&mut self) {
        *self = Self::new(self.seed);
    }

    /// A uniform draw in `[-1, 1)`.
    fn draw(&mut self) -> Bipolar {
        Bipolar::clamped(self.draws.tick())
    }

    /// The nominal time of onset `index` of a run from `base` at `density`: `index * rate /
    /// density` frames on. The product of the integer index and the rate is exact below `2^53`
    /// and the division rounds once, so a quotient that is a whole number is exact.
    fn nominal(base: SampleSpan, index: u64, density: Hz, rate: SampleRate) -> SampleSpan {
        base + SampleSpan::clamped(index as f64 * rate.get() / density.get())
    }

    /// The onset at the run's current index, its timing moved by `settings`' jitter.
    fn onset(&mut self, settings: &GrainSettings, rate: SampleRate) -> GrainStart {
        let nominal = Self::nominal(self.base, self.index, self.density, rate);
        let (timing, place) = (self.draw().get(), self.draw().get());
        let interval = Self::nominal(SampleSpan::MIN, 1, self.density, rate);
        let moved = interval
            .scaled(settings.timing_jitter.get() * timing.abs())
            .unwrap_or(SampleSpan::MIN);
        let time = if timing < 0.0 {
            nominal.saturating_sub(moved)
        } else {
            nominal + moved
        };
        GrainStart {
            frame: time.to_samples_floor(),
            position: Normalized::clamped(
                settings.position.get() + settings.position_jitter.get() * place,
            ),
        }
    }

    /// Whether `settings` has a density a run can have.
    fn is_valid(settings: &GrainSettings) -> bool {
        settings.density.get() > 0.0 && settings.density.get().is_finite()
    }

    /// The density of the run `settings` asks for at `rate`: at most one onset a frame, so the
    /// onsets a block of `n` frames holds are at most `n` however high the density is.
    fn density_at(settings: &GrainSettings, rate: SampleRate) -> Hz {
        Hz::new(settings.density.get().min(rate.get()))
    }

    /// Begins a run at frame `at` and returns its first grain.
    ///
    /// Returns `None` when the density is not above zero.
    ///
    /// See [`GrainScheduler`] for an example.
    pub fn restart(
        &mut self,
        at: Samples,
        settings: &GrainSettings,
        rate: SampleRate,
    ) -> Option<GrainStart> {
        if !Self::is_valid(settings) {
            return None;
        }
        self.base = SampleSpan::from_samples(at);
        self.index = 0;
        self.density = Self::density_at(settings, rate);
        Some(self.onset(settings, rate))
    }

    /// Returns the grain after the last one.
    ///
    /// A density different from the run's starts a new run. Returns `None` when the density is not
    /// above zero.
    ///
    /// See [`GrainScheduler`] for an example.
    pub fn next(&mut self, settings: &GrainSettings, rate: SampleRate) -> Option<GrainStart> {
        if !Self::is_valid(settings) {
            return None;
        }
        let density = Self::density_at(settings, rate);
        if density != self.density {
            self.base = Self::nominal(self.base, self.index, self.density, rate);
            self.index = 0;
            self.density = density;
        }
        self.index += 1;
        Some(self.onset(settings, rate))
    }
}

/// The recording that grains are cut from, with the sample rate it was recorded at.
///
/// The audio sits in an [`Arc`], so every voice can share it.
#[derive(Clone, Debug)]
pub struct GrainSource<F: Float> {
    audio: Arc<PlanesBuf<F>>,
    rate: SampleRate,
}

impl<F: Float> GrainSource<F> {
    /// Creates a source from `audio`, recorded at `rate`.
    ///
    /// See [`Granular`] for an example.
    #[must_use]
    pub fn new(audio: Arc<PlanesBuf<F>>, rate: SampleRate) -> Self {
        Self { audio, rate }
    }
}

/// A grain in flight.
#[derive(Clone, Copy, Debug)]
struct Grain {
    /// The source frame the first output frame reads.
    start: SampleSpan,
    /// Source frames read per output frame.
    step: f64,
    /// Output frames played.
    age: usize,
    /// Output frames in the grain, at least 1 and at most `u32::MAX`.
    length: usize,
    /// Window points per output frame: `WINDOW_POINTS / length`.
    window_step: f64,
}

impl Grain {
    fn new(start: SampleSpan, step: f64, length: usize) -> Self {
        Self {
            start,
            step,
            age: 0,
            length,
            window_step: WINDOW_POINTS as f64 / length as f64,
        }
    }

    /// Where this frame reads in the source: the start plus the age times the step, from the age
    /// each time, so the read position does not drift.
    fn position(&self) -> ReadPosition {
        let advance = SampleSpan::from_samples(Samples::new(self.age))
            .scaled(self.step)
            .unwrap_or(SampleSpan::MIN);
        ReadPosition::from_span(self.start + advance)
    }

    /// The window at this frame: the table read at `age / length` of its period.
    fn window<F: Real>(&self, table: &[F]) -> F {
        let position = self.age as f64 * self.window_step;
        let i = position as usize;
        let t = F::from_design(position - i as f64);
        let point = |k: usize| table[(i + k).wrapping_sub(1) & (WINDOW_POINTS - 1)];
        cubic_hermite(point(0), point(1), point(2), point(3), t)
    }

    fn is_done(&self) -> bool {
        self.age >= self.length
    }
}

/// A cloud of grains: many short, overlapping pieces of a recording.
///
/// *Granular synthesis* turns a recording into textures: freeze a moment, stretch it, or scatter it
/// in pitch and time.
///
/// # Examples
///
/// A steady recording, cut into 10 ms grains 100 times a second:
///
/// ```
/// use std::sync::Arc;
/// use tutti_buffers::{PlanesBuf, PlanesMut};
/// use tutti_dsp_synthesis::{GrainSettings, GrainSource, Granular, MaxGrains};
/// use tutti_units::{Hz, SampleRate, Seconds};
///
/// let rate = SampleRate::HZ_48000;
/// let source = GrainSource::new(Arc::new(PlanesBuf::<f32>::from_mono(&[0.5; 4800])), rate);
/// let mut cloud = Granular::new(source, rate, MaxGrains::new(8).unwrap(), 1);
/// let settings = GrainSettings::new(Hz::new(100.0), Seconds::new(0.01));
/// let mut out = [0.0f32; 480];
/// cloud.process(&settings, &mut PlanesMut::mono(&mut out));
/// assert!(out.iter().any(|&x| x > 0.4));
/// ```
///
/// # How a grain sounds
///
/// Each grain is shaped by a *window*, a soft rise and fall over its length. [`new`](Self::new)
/// uses the Hann window; [`with_window`](Self::with_window) takes another. A grain has no volume of
/// its own, so a cloud of density `d` and length `L` sums to about `d L` times the recording's
/// level. Hann grains of `N` frames started every `N / 2` sum to exactly 1.
///
/// A positive pitch reads the recording faster. Nothing filters it first, so content above
/// `Nyquist / ratio` comes back as wrong pitches (aliasing).
///
/// # Channels and grain limit
///
/// A grain reads every channel at the same place. A mono recording feeds every output channel. A
/// wider one feeds the channel of the same number, and further output channels are silent. A NaN in
/// the recording is passed on while a grain reads it and no longer.
///
/// A grain that finds every slot busy is not started. It is counted in [`losses`](Self::losses).
/// [`new`](Self::new) and `clone` allocate the slots; nothing else allocates.
///
/// # Algorithm
///
/// This construction is the crate's own and follows no textbook.
///
/// A grain plays at a ratio of `2^(cents / 1200)`, within [`PlaybackRate`]'s 0.25 to 4. It reads
/// the recording by [`cubic_hermite`] at a [`ReadPosition`] (whole frames and a `2^-32` fraction),
/// stepping `ratio * source rate / output rate` frames per output frame. A tap before the first
/// frame or past the last is silence. The cubic costs four taps per channel, and its error on a
/// tone of `omega` radians per source frame is within `omega^3 / 4`.
///
/// The window is a table of 4096 points read by cubic Hermite interpolation at `age / length`. It
/// peaks at 1. For Hann the table values are exact and a read is within `0.5 E(1)` of the window,
/// with `E(1) = (4/81) w^3 + w^4 / 384` at `w = 2 pi / 4096`, under `1e-10`.
///
/// Grains start on whole frames: each at the whole frame of its onset, which the [`GrainScheduler`]
/// keeps in fractional frames, so the average density is exact. Jitter comes from seeded white
/// noise ([`Noise`]).
#[derive(Clone, Debug)]
pub struct Granular<F: Float> {
    source: GrainSource<F>,
    rate: SampleRate,
    scheduler: GrainScheduler,
    /// The window, `WINDOW_POINTS` samples over one period.
    window: Arc<[F]>,
    /// The onset to start next, `None` until one is placed.
    pending: Option<GrainStart>,
    /// Output frames rendered since the start.
    now: usize,
    slots: Vec<Option<Grain>>,
    losses: Losses,
}

impl<F: Float> Granular<F> {
    /// Creates a cloud of up to `max` grains over `source`, rendering at `rate`.
    ///
    /// `seed` picks the random jitter. The window is Hann. This allocates the grain slots.
    ///
    /// See [`Granular`] for an example.
    #[must_use]
    pub fn new(source: GrainSource<F>, rate: SampleRate, max: MaxGrains, seed: u64) -> Self {
        Self {
            source,
            rate,
            scheduler: GrainScheduler::new(seed),
            window: table_of(&CosineWindow::HANN),
            pending: None,
            now: 0,
            slots: vec![None; usize::from(max.get())],
            losses: Losses::ZERO,
        }
    }

    /// Returns the cloud using `window` for grains started from now on. This allocates.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tutti_buffers::PlanesBuf;
    /// use tutti_dsp_synthesis::{GrainSource, Granular, MaxGrains};
    /// use tutti_dsp_window::CosineWindow;
    /// use tutti_units::SampleRate;
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let source = GrainSource::new(Arc::new(PlanesBuf::<f32>::from_mono(&[0.0; 64])), rate);
    /// let cloud = Granular::new(source, rate, MaxGrains::new(4).unwrap(), 1)
    ///     .with_window(&CosineWindow::HANN);
    /// # let _ = cloud;
    /// ```
    #[must_use]
    pub fn with_window(mut self, window: &impl Window) -> Self {
        self.window = table_of(window);
        self
    }

    /// Returns how many grains found every slot busy and were not started.
    ///
    /// The count is since the start or the last [`restart`](Self::restart), which clears it.
    #[must_use]
    pub const fn losses(&self) -> Losses {
        self.losses
    }

    /// Returns how many grains are sounding now.
    #[must_use]
    pub fn active(&self) -> usize {
        self.slots.iter().flatten().count()
    }

    /// Returns to the start: no grain sounding, the random stream reseeded, the count cleared. This
    /// never allocates.
    pub fn restart(&mut self) {
        self.scheduler.reseed();
        self.pending = None;
        self.now = 0;
        self.slots.fill(None);
        self.losses = Losses::ZERO;
    }

    /// Starts the grain of `onset` in a free slot, or counts it dropped.
    fn start(&mut self, onset: GrainStart, settings: &GrainSettings) {
        let Some(slot) = self.slots.iter_mut().find(|s| s.is_none()) else {
            self.losses += Losses::refused(1);
            return;
        };
        let frames = self.source.audio.frames().get() as f64;
        let at = SampleSpan::clamped(onset.position.get() * frames);
        let step = PlaybackRate::clamped(settings.pitch.to_pitch_ratio()).get()
            * self.source.rate.get()
            / self.rate.get();
        let length = settings.length.to_samples(self.rate).get();
        let length = length.clamp(1, u32::MAX as usize);
        *slot = Some(Grain::new(at, step, length));
    }

    /// Adds the sounding grains over `out`'s frames from `from`, `frames` of them.
    fn mix(&mut self, out: &mut PlanesMut<'_, F>, from: usize, frames: usize) {
        let audio = self.source.audio.as_planes();
        let mono = audio.channels().count() == 1;
        let channels = if mono {
            out.channels().count()
        } else {
            out.channels().count().min(audio.channels().count())
        };
        for slot in &mut self.slots {
            let Some(grain) = slot else { continue };
            let run = frames.min(grain.length - grain.age);
            for n in 0..run {
                let window = grain.window(&self.window);
                let position = grain.position();
                for c in 0..channels {
                    let tap = read(audio.plane(if mono { 0 } else { c }), position);
                    out.plane_mut(c)[from + n] += window * tap;
                }
                grain.age += 1;
            }
            if grain.is_done() {
                *slot = None;
            }
        }
    }

    /// Fills `out` with the next frames of the cloud, replacing what was in it.
    ///
    /// Grains start at their own frames whatever the block size. This never allocates.
    ///
    /// See [`Granular`] for an example.
    pub fn process(&mut self, settings: &GrainSettings, out: &mut PlanesMut<'_, F>) {
        out.silence();
        let frames = out.frames().get();
        if self.pending.is_none() {
            self.pending = self
                .scheduler
                .restart(Samples::new(self.now), settings, self.rate);
        }
        let mut done = 0;
        while done < frames {
            // Start every grain due at this frame, then play up to the next onset or the end.
            let frame = self.now + done;
            while let Some(onset) = self.pending.filter(|o| o.frame.get() <= frame) {
                self.start(onset, settings);
                self.pending = self.scheduler.next(settings, self.rate);
            }
            let until = self
                .pending
                .map_or(frames, |o| (o.frame.get() - self.now).min(frames));
            self.mix(out, done, until - done);
            done = until;
        }
        self.now += frames;
    }
}

/// `window` over one period, `WINDOW_POINTS` samples, designed in `f64` and narrowed once.
fn table_of<F: Real>(window: &impl Window) -> Arc<[F]> {
    window
        .coefficients(WINDOW_POINTS)
        .into_iter()
        .map(F::from_design)
        .collect()
}

/// The source at `position`, by cubic Hermite interpolation; silence for a tap outside it.
fn read<F: Real>(source: &[F], position: ReadPosition) -> F {
    let i = position.frames().get();
    let fraction = F::from_fraction_bits(position.fraction_bits());
    let tap = |k: usize| {
        // The tap at `i - 1 + k`.
        (i + k)
            .checked_sub(1)
            .and_then(|j| source.get(j))
            .copied()
            .unwrap_or(F::ZERO)
    };
    cubic_hermite(tap(0), tap(1), tap(2), tap(3), fraction)
}

#[cfg(test)]
mod tests;
