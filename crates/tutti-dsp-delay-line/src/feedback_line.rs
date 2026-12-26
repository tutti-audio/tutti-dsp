use alloc::boxed::Box;
use alloc::vec;

use tutti_units::{ReadPosition, Real, Samples};

use crate::ring_out::read_weight_sum;
use crate::{DelayLine, InterpolationMode, LagrangeOrder};

/// The frames one stored maximum covers.
const STRETCH: usize = 256;

/// The stretches either side of a read whose maxima the limit takes.
const AROUND: usize = 4;

/// The frames past a loop's delay that the limit of a [`FeedbackLine`] reaches: the stretches beyond
/// the read, the one the oldest of them ends in, and the taps of the longest read.
pub(crate) const PEAK_REACH: usize = (AROUND + 1) * STRETCH + LagrangeOrder::MAX_FRAMES;

/// The most a pass of a loop of feedback `gain` keeps of the peak: the feedback times the read's
/// weight sum, at most `(3 + gain) / 4`, so that a pass loses at least a quarter of what the
/// feedback alone loses.
pub(crate) fn pass_gain(weights: f64, gain: f64) -> f64 {
    f64::min(weights * gain, (3.0 + gain) / 4.0)
}

/// The feedback above which [`pass_gain`] is under `weights * gain`, so that the limit can act: 0.75
/// for a cubic read, and 1 or more for a read of non-negative weights, which it never touches.
pub(crate) fn limit_above(weights: f64) -> f64 {
    3.0 / (4.0 * weights - 1.0)
}

/// A delay line for a feedback loop whose delay time can change as fast as you like without the
/// loop running away.
///
/// In a feedback loop the output is scaled and fed back into the line. With cubic or higher
/// Lagrange interpolation, a read can peak higher than the samples it reads. A delay that is swept
/// very fast can pick such a peak on every pass, and a loop built on [`DelayLine::tick`] then gets
/// louder and louder, even with silent input. This type limits the value fed back so that cannot
/// happen. What you hear, [`read`](Self::read), is not limited.
///
/// Use it for a swept or modulated loop. For a fixed delay, or a delay that only reads and never
/// feeds back, a [`DelayLine`] is enough. [`Delay`](crate::Delay) is built from these.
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
/// [`Linear`](InterpolationMode::Linear) interpolation, which cannot peak above their input. With
/// the others it acts only above a feedback of `3 / (4w - 1)`, where `w` is the read's
/// [weight sum](LagrangeOrder::weight_sum): 0.75 for cubic. Below that the loop gives exactly the
/// same samples as [`DelayLine::tick`].
///
/// Above it, a sharp peak that stands higher than every stored sample around it is trimmed. A loud
/// high tone or noise at a high feedback can lose a little of its peaks.
///
/// # How the limit works
///
/// Call `g` the feedback: the sum of the magnitudes of everything fed into one line, at most 1. The
/// value fed back is at most `k * M`, where `k = min(w, (3 + g) / (4 g))` and `M` is the largest
/// magnitude stored in a window around the read. The window reaches at most 1288 frames past the
/// loop's delay. So one pass keeps at most `p = g * k = min(w g, (3 + g) / 4)` of that peak. This
/// gives:
///
/// - The loop cannot grow. `|v[n]| <= |x[n]| + p * max |v[n - j]|` for `j` from 1 to `T`, where
///   `v` is what is stored, `x` the input and `T` the longest delay plus 1288 frames. For `g < 1`,
///   an input of peak 1 keeps `v` within `1 / (1 - p)`, and after the input stops the peak of
///   each further `T` frames is at most `p` times the one before. So the ring-out is finite
///   however the delay moves ([`echo_train_to_input_limited`](crate::echo_train_to_input_limited)).
/// - At `g = 1` (a frozen loop) `p` is 1 and the peak never rises.
/// - Several lines that feed each other have the same bound over the largest of their windows,
///   with `g` the sum of the magnitudes that feed one line.
/// - A filter in the loop, between [`loop_tap`](Self::loop_tap) and [`push`](Self::push), keeps
///   the loop from growing if the absolute values of its impulse response sum to at most 1, as
///   those of a one-pole low-pass with unity gain at 0 Hz do. The peak of `v` is then within the
///   input's divided by `1 - p`. The filter rings for its own memory too, which the figure of
///   `echo_train_to_input_limited` does not count. A filter that can raise a peak breaks the bound.
/// - While the feedback or delay glides, `g` and `T` change from frame to frame, and the bound
///   holds at the largest of each.
///
/// # Memory
///
/// Only [`new`](Self::new) (and cloning) allocates. Keeping track of the peaks costs a comparison
/// a frame, and at most 10 more when a read stands above its neighbours.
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
    #[inline]
    pub fn push(&mut self, x: F) {
        self.line.push(x);
        if let Some(peaks) = &mut self.peaks {
            // A line at rest has no peak left to remember, so a skipped silence and a rendered one
            // leave the same state.
            if self.line.is_at_rest() {
                peaks.clear();
            } else {
                peaks.push(self.line.read_whole(Samples::ZERO).abs());
            }
        }
    }

    /// Returns the output `delay` frames back from the last push, with no limit applied, as
    /// [`DelayLine::read`] does.
    #[inline]
    #[must_use]
    pub fn read(&self, delay: ReadPosition) -> F {
        self.line.read(delay, self.mode)
    }

    /// Returns the value to feed back in a loop that repeats every `delay` frames, limited.
    ///
    /// Use it as [`DelayLine::loop_tap`] is used: before the push. `gain` is the loop's feedback: the
    /// sum of the magnitudes of everything that scales the values fed back into one line. The sign of
    /// `gain` is ignored.
    #[inline]
    #[must_use]
    pub fn loop_tap(&self, delay: ReadPosition, gain: F) -> F {
        let tap = self.line.loop_tap(delay, self.mode);
        let gain = gain.abs();
        match &self.peaks {
            Some(peaks) if gain > self.above => self.limit(peaks, delay, gain, tap),
            _ => tap,
        }
    }

    /// `tap`, the loop's read at `delay`, within the limit for a feedback of `gain`, which is above
    /// [`limit_above`].
    #[inline]
    fn limit(&self, peaks: &Peaks<F>, delay: ReadPosition, gain: F, tap: F) -> F {
        let whole = delay
            .min(ReadPosition::from_samples(self.line.capacity()))
            .saturating_sub(Samples::new(1))
            .frames()
            .get();
        let larger = |a: F, b: F| if b > a { b } else { a };
        // The frames around the read, which the window holds: most reads stay within them.
        let near = (whole.saturating_sub(1)..=whole + 2).fold(F::ZERO, |peak, k| {
            larger(peak, self.line.read_whole(Samples::new(k)).abs())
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

    /// Runs one frame of a feedback echo, as [`DelayLine::tick`] does, with the fed-back value
    /// limited, and returns the output.
    #[inline]
    pub fn tick(&mut self, x: F, delay: ReadPosition, feedback: F) -> F {
        let tap = self.loop_tap(delay, feedback);
        self.push(x + tap * feedback);
        self.read(delay)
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
