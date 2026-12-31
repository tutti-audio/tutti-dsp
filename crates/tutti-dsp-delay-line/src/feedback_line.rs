use alloc::boxed::Box;
use alloc::vec;

use tutti_units::{ReadPosition, Real, Samples};

use crate::ring_out::read_weight_sum;
use crate::{DelayLine, InterpolationMode, LagrangeOrder};

/// The frames one stored maximum covers.
const STRETCH: usize = 256;

/// The stretches either side of a read whose maxima the limit takes.
const AROUND: usize = 4;

/// The frames past a loop's delay that the limit of a [`FeedbackLine`] reaches: the stretches
/// beyond the read, the one the oldest of them ends in, and the taps of the longest read.
pub(crate) const PEAK_REACH: usize = (AROUND + 1) * STRETCH + LagrangeOrder::MAX_FRAMES;

/// The most a pass of a loop of feedback `gain` keeps of the peak: the feedback times the read's
/// weight sum, at most `(3 + gain) / 4`, so that a pass loses at least a quarter of what the
/// feedback alone loses.
pub(crate) fn pass_gain(weights: f64, gain: f64) -> f64 {
    f64::min(weights * gain, (3.0 + gain) / 4.0)
}

/// The feedback above which [`pass_gain`] is under `weights * gain`, so that the limit can act:
/// 0.75 for a cubic read, and 1 or more for a read of non-negative weights, which it never touches.
pub(crate) fn limit_above(weights: f64) -> f64 {
    3.0 / (4.0 * weights - 1.0)
}

/// A delay line for a feedback loop whose delay can change as fast as you like without running
/// away.
///
/// In a feedback loop the output is scaled and fed back in. With cubic or higher Lagrange reads, a
/// read can peak higher than the samples it reads.
///
/// A delay swept very fast can pick such a peak on every pass. A loop built on [`DelayLine::tick`]
/// then gets louder and louder, even with silent input.
///
/// This type limits the value fed back, not what you hear from [`read`](Self::read). Use it for a
/// swept loop; otherwise a [`DelayLine`] is enough. [`Delay`](crate::Delay) is built from these.
///
/// # Examples
///
/// A cubic loop at feedback 0.99 whose delay jumps between 7.5 and 4.5 frames every frame. The
/// plain loop grows without limit; this one stays small:
///
/// ```
/// use tutti_dsp_delay_line::{DelayLine, FeedbackLine, InterpolationMode};
/// use tutti_units::{ReadPosition, Samples};
///
/// let cubic = InterpolationMode::CubicHermite;
/// let mut plain = DelayLine::<f64>::new(Samples::new(8));
/// let mut line = FeedbackLine::<f64>::new(Samples::new(8), cubic);
/// let (mut grown, mut kept) = (0.0f64, 0.0f64);
/// for n in 0..2_000 {
///     let x = if n < 8 { [1.0, -1.0][n / 4] } else { 0.0 };
///     let halves = if n % 2 == 0 { 15 } else { 9 };
///     let delay = ReadPosition::new(halves << 31);
///     grown = grown.max(plain.tick(x, delay, 0.99, cubic).abs());
///     kept = kept.max(line.tick(x, delay, 0.99).abs());
/// }
/// assert!(grown > 1e6);
/// assert!(kept < 4.0);
/// ```
///
/// # When the limit acts
///
/// It never acts with [`Nearest`](InterpolationMode::Nearest) or
/// [`Linear`](InterpolationMode::Linear) reads, which cannot peak above their input.
///
/// With the others it acts only above a feedback of `3 / (4w - 1)`, where `w` is the read's
/// [weight sum](LagrangeOrder::weight_sum): 0.75 for cubic. Below that the samples are the same as
/// from [`DelayLine::tick`].
///
/// Above it, a peak that stands higher than every stored sample around it is trimmed. A loud high
/// tone or noise can lose a little of its peaks.
///
/// # How the limit works
///
/// Call `g` the feedback: the sum of the magnitudes of everything fed into one line, at most 1.
///
/// The value fed back is at most `k * M`, with `k = min(w, (3 + g) / (4 g))`. `M` is the largest
/// magnitude in a window around the read, reaching at most 1288 frames past the loop's delay.
///
/// So one pass keeps at most `p = g * k = min(w g, (3 + g) / 4)` of that peak. This gives:
///
/// - The loop cannot grow: `|v[n]| <= |x[n]| + p * max |v[n - j]|`, for `j` from 1 to `T`. Here `v`
///   is what is stored, `x` the input and `T` the longest delay plus 1288 frames.
/// - For `g < 1`, an input of peak 1 keeps `v` within `1 / (1 - p)`. After the input stops, each
///   further `T` frames peak at most `p` times the one before, so the
///   [ring-out](crate::echo_train_to_input_limited) is finite however the delay moves.
/// - At `g = 1` (a frozen loop) `p` is 1 and the peak never rises.
/// - Several lines that feed each other have the same bound, over the largest of their windows.
/// - While the feedback or delay glides, the bound holds at the largest `g` and `T`.
///
/// A filter may sit between [`loop_tap`](Self::loop_tap) and [`push`](Self::push). The loop still
/// cannot grow if the absolute values of its impulse response sum to at most 1, as for a one-pole
/// low-pass with unity gain at 0 Hz. A filter that can raise a peak breaks the bound.
///
/// With such a filter the peak of `v` is within the input's over `1 - p`. The filter also rings for
/// its own memory, which `echo_train_to_input_limited` does not count.
///
/// # Memory
///
/// Only [`new`](Self::new) and cloning allocate. A frame costs one comparison to track the peaks,
/// and at most 10 more when a read stands above its neighbours.
#[derive(Clone, Debug)]
pub struct FeedbackLine<F> {
    line: DelayLine<F>,
    mode: InterpolationMode,
    /// The feedback above which the limit can act.
    above: F,
    /// The read's weight sum, the most the limit ever allows over the window's peak.
    weights: F,
    /// `None` for a read the limit never touches.
    peaks: Option<Peaks<F>>,
}

impl<F: Real> FeedbackLine<F> {
    /// Creates a silent line that can delay by up to `capacity` frames and reads as `mode` says.
    ///
    /// The capacity is limited to [`MAX_CAPACITY`](crate::MAX_CAPACITY). It allocates.
    ///
    /// See [`FeedbackLine`](Self#examples) for an example.
    #[must_use]
    pub fn new(capacity: Samples, mode: InterpolationMode) -> Self {
        let line = DelayLine::new(capacity);
        let weights = read_weight_sum(mode.taps());
        let peaks =
            (limit_above(weights) < 1.0).then(|| Peaks::new(line.capacity().get() + PEAK_REACH));
        Self {
            line,
            mode,
            above: F::from_design(limit_above(weights)),
            weights: F::from_design(weights),
            peaks,
        }
    }

    /// Returns the longest delay the line holds, in frames.
    #[must_use]
    pub fn capacity(&self) -> Samples {
        self.line.capacity()
    }

    /// Appends one value, as [`DelayLine::push`] does.
    ///
    /// Pair it with [`loop_tap`](Self::loop_tap) to build a loop with a filter in it.
    ///
    /// # Examples
    ///
    /// A loop of 3 frames whose filter halves what goes round:
    ///
    /// ```
    /// use tutti_dsp_delay_line::{FeedbackLine, InterpolationMode};
    /// use tutti_units::{ReadPosition, Samples};
    ///
    /// let mut line = FeedbackLine::<f32>::new(Samples::new(3), InterpolationMode::Linear);
    /// let three = ReadPosition::from_samples(Samples::new(3));
    /// let mut out = [0.0; 10];
    /// for (n, y) in out.iter_mut().enumerate() {
    ///     let x = if n == 0 { 1.0 } else { 0.0 };
    ///     let back = 0.5 * line.loop_tap(three, 0.5);
    ///     line.push(x + back);
    ///     *y = line.read(three);
    /// }
    /// assert_eq!((out[3], out[6], out[9]), (1.0, 0.5, 0.25));
    /// ```
    #[inline]
    pub fn push(&mut self, x: F) {
        self.push_in::<true>(x);
    }

    /// Returns `true` once no read can reach anything forgotten: [`DelayLine::settle`]. Then the
    /// methods with `MARKED` false may be used, until the next [`forget`](Self::forget).
    pub(crate) fn settle(&mut self) -> bool {
        self.line.settle()
    }

    /// [`push`](Self::push), which keeps the line's mark up only if `MARKED`.
    #[inline]
    pub(crate) fn push_in<const MARKED: bool>(&mut self, x: F) {
        self.line.push_in::<MARKED>(x);
        if let Some(peaks) = &mut self.peaks {
            // A line at rest has no peak left to remember, so a skipped silence and a rendered one
            // leave the same state.
            if self.line.is_at_rest() {
                peaks.clear();
            } else {
                peaks.push(self.line.read_whole_in::<MARKED>(Samples::ZERO).abs());
            }
        }
    }

    /// Returns the output `delay` frames back from the last push.
    ///
    /// No limit is applied: this is [`DelayLine::read`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::{FeedbackLine, InterpolationMode};
    /// use tutti_units::{ReadPosition, Samples};
    ///
    /// let mut line = FeedbackLine::<f32>::new(Samples::new(8), InterpolationMode::Linear);
    /// line.push(1.0);
    /// line.push(3.0);
    /// // Half way between the last value (delay 0) and the one before.
    /// assert_eq!(line.read(ReadPosition::new(1 << 31)), 2.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn read(&self, delay: ReadPosition) -> F {
        self.read_in::<true>(delay)
    }

    /// [`read`](Self::read), which looks at the line's mark only if `MARKED`.
    #[inline]
    pub(crate) fn read_in<const MARKED: bool>(&self, delay: ReadPosition) -> F {
        self.line.read_in::<MARKED>(delay, self.mode)
    }

    /// Returns the value to feed back in a loop that repeats every `delay` frames, limited.
    ///
    /// Call it before the push, as [`DelayLine::loop_tap`]. `gain` is the sum of the magnitudes of
    /// everything that scales the values fed back into one line. Its sign is ignored.
    ///
    /// # Examples
    ///
    /// A linear read is never limited:
    ///
    /// ```
    /// use tutti_dsp_delay_line::{FeedbackLine, InterpolationMode};
    /// use tutti_units::{ReadPosition, Samples};
    ///
    /// let mut line = FeedbackLine::<f32>::new(Samples::new(3), InterpolationMode::Linear);
    /// for x in [1.0, 2.0, 3.0] {
    ///     line.push(x);
    /// }
    /// let three = ReadPosition::from_samples(Samples::new(3));
    /// assert_eq!(line.loop_tap(three, 0.99), 1.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn loop_tap(&self, delay: ReadPosition, gain: F) -> F {
        self.loop_tap_in::<true>(delay, gain)
    }

    /// [`loop_tap`](Self::loop_tap), which looks at the line's mark only if `MARKED`.
    #[inline]
    pub(crate) fn loop_tap_in<const MARKED: bool>(&self, delay: ReadPosition, gain: F) -> F {
        let tap = self.line.loop_tap_in::<MARKED>(delay, self.mode);
        let gain = gain.abs();
        match &self.peaks {
            Some(peaks) if gain > self.above => self.limit::<MARKED>(peaks, delay, gain, tap),
            _ => tap,
        }
    }

    /// `tap`, the loop's read at `delay`, within the limit for a feedback of `gain`, which is above
    /// [`limit_above`].
    #[inline]
    fn limit<const MARKED: bool>(
        &self,
        peaks: &Peaks<F>,
        delay: ReadPosition,
        gain: F,
        tap: F,
    ) -> F {
        let whole = delay
            .min(ReadPosition::from_samples(self.line.capacity()))
            .saturating_sub(Samples::new(1))
            .frames()
            .get();
        let larger = |a: F, b: F| if b > a { b } else { a };
        // The frames around the read, which the window holds: most reads stay within them.
        let near = (whole.saturating_sub(1)..=whole + 2).fold(F::ZERO, |peak, k| {
            larger(
                peak,
                self.line.read_whole_in::<MARKED>(Samples::new(k)).abs(),
            )
        });
        let magnitude = tap.abs();
        if magnitude <= near {
            return tap;
        }
        let over = F::lit(0.25) + F::lit(0.75) / gain;
        let over = if over < self.weights {
            over
        } else {
            self.weights
        };
        if magnitude <= over * near {
            return tap;
        }
        // Ages count from 1, the last frame pushed, which is delay 0.
        let newest = (whole + 1).saturating_sub(AROUND * STRETCH).max(1);
        let oldest = whole + LagrangeOrder::MAX_FRAMES + 1 + AROUND * STRETCH;
        let bound = over * larger(near, peaks.over(newest, oldest));
        if tap > bound {
            bound
        } else if tap < -bound {
            -bound
        } else {
            tap
        }
    }

    /// Runs one frame of a feedback echo and returns the output.
    ///
    /// It is [`DelayLine::tick`] with the value fed back limited.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::{FeedbackLine, InterpolationMode};
    /// use tutti_units::{ReadPosition, Samples};
    ///
    /// let mut line = FeedbackLine::<f32>::new(Samples::new(2), InterpolationMode::Linear);
    /// let two = ReadPosition::from_samples(Samples::new(2));
    /// let out = [1.0, 0.0, 0.0, 0.0, 0.0].map(|x| line.tick(x, two, 0.5));
    /// assert_eq!(out, [0.0, 0.0, 1.0, 0.0, 0.5]);
    /// ```
    #[inline]
    pub fn tick(&mut self, x: F, delay: ReadPosition, feedback: F) -> F {
        self.tick_in::<true>(x, delay, feedback)
    }

    /// [`tick`](Self::tick), which looks at the line's mark and keeps it up only if `MARKED`.
    #[inline]
    pub(crate) fn tick_in<const MARKED: bool>(
        &mut self,
        x: F,
        delay: ReadPosition,
        feedback: F,
    ) -> F {
        let tap = self.loop_tap_in::<MARKED>(delay, feedback);
        self.push_in::<MARKED>(x + tap * feedback);
        self.read_in::<MARKED>(delay)
    }

    /// Returns `false` if a NaN or an infinity has been pushed since the line was built or
    /// [reset](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.line.is_finite()
    }

    /// Returns `true` if every value in the line is exactly 0 (see [`DelayLine::is_at_rest`]).
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.line.is_at_rest()
    }

    /// Fills the line with silence.
    pub fn reset(&mut self) {
        self.line.reset();
        if let Some(peaks) = &mut self.peaks {
            peaks.clear();
        }
    }

    /// Forgets everything in the line without writing to the buffer (see [`DelayLine::forget`]).
    ///
    /// A line read by cubic or Lagrange interpolation also clears its record of the frames'
    /// largest magnitudes, one value for each 256 frames of its length.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::{FeedbackLine, InterpolationMode};
    /// use tutti_units::{ReadPosition, Samples};
    ///
    /// let mut line = FeedbackLine::<f32>::new(Samples::new(4), InterpolationMode::Linear);
    /// line.push(1.0);
    /// line.forget();
    /// assert!(line.is_at_rest());
    /// assert_eq!(line.read(ReadPosition::from_samples(Samples::new(0))), 0.0);
    /// ```
    pub fn forget(&mut self) {
        self.line.forget();
        if let Some(peaks) = &mut self.peaks {
            peaks.clear();
        }
    }
}

/// The largest magnitude of each stretch of the frames pushed, newest first from the open one.
#[derive(Clone, Debug)]
struct Peaks<F> {
    /// The maxima of the full stretches, a ring whose newest is at `newest`.
    full: Box<[F]>,
    newest: usize,
    /// The maximum of the stretch being filled, and its frames so far.
    open: F,
    filled: usize,
    clear: bool,
}

impl<F: Real> Peaks<F> {
    /// Maxima reaching `frames` frames back.
    fn new(frames: usize) -> Self {
        Self {
            full: vec![F::ZERO; frames / STRETCH + 2].into_boxed_slice(),
            newest: 0,
            open: F::ZERO,
            filled: 0,
            clear: true,
        }
    }

    #[inline]
    fn push(&mut self, magnitude: F) {
        self.clear = false;
        if magnitude > self.open {
            self.open = magnitude;
        }
        self.filled += 1;
        if self.filled == STRETCH {
            self.newest += 1;
            if self.newest == self.full.len() {
                self.newest = 0;
            }
            self.full[self.newest] = self.open;
            self.open = F::ZERO;
            self.filled = 0;
        }
    }

    fn clear(&mut self) {
        if !self.clear {
            self.full.fill(F::ZERO);
            self.newest = 0;
            self.open = F::ZERO;
            self.filled = 0;
            self.clear = true;
        }
    }

    /// The largest magnitude of the stretches that the ages `newest..=oldest` touch: every frame of
    /// those ages, and none older than `oldest + STRETCH - 1`.
    fn over(&self, newest: usize, oldest: usize) -> F {
        // Stretch 0 is the open one; stretch `j` ends `filled + (j - 1) STRETCH` frames back.
        let stretch = |age: usize| {
            if age <= self.filled {
                0
            } else {
                (age - self.filled - 1) / STRETCH + 1
            }
        };
        let (first, last) = (stretch(newest), stretch(oldest).min(self.full.len()));
        let len = self.full.len();
        let mut peak = if first == 0 { self.open } else { F::ZERO };
        for j in first.max(1)..=last {
            let i = self.newest + len + 1 - j;
            let value = self.full[if i >= len { i - len } else { i }];
            if value > peak {
                peak = value;
            }
        }
        peak
    }
}

#[cfg(test)]
mod tests;
