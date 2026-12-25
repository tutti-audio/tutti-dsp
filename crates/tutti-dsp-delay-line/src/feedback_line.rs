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

/// A [`DelayLine`] in a feedback loop whose delay may move however it likes, at any rate: what it
/// feeds back is limited so that the loop cannot grow.
///
/// A read with negative weights (cubic Hermite, or Lagrange of order 2 or more) may answer more than
/// any frame it reads, up to the sum of its weights' magnitudes (5/4 for a cubic read,
/// [`LagrangeOrder::weight_sum`] for the others). A delay that moves at an audio rate can pick such a
/// fraction on every pass, and a loop of [`DelayLine::tick`] then grows in silence. Here the value
/// that [`loop_tap`](Self::loop_tap) answers, which the loop scales by its feedback and writes back,
/// is limited; [`read`](Self::read), the output, is not.
///
/// **The limit.** Call `g` the loop's feedback, the sum of the magnitudes of all that is fed to one
/// line, at most 1. The value fed back is then at most `k M` in magnitude, with
/// `k = min(w, (3 + g) / (4 g))`, `w` the read's weight sum and `M` the largest magnitude stored in
/// a window around the read that reaches at most 1288 frames past the loop's delay. A pass
/// therefore keeps at most `p = g k = min(w g, (3 + g) / 4)` of the window's peak:
///
/// - **The loop cannot grow.** `|v[n]| <= |x[n]| + p max |v[n - j]|`, `j` from 1 to `T`, `T` the
///   longest delay and 1288 frames. With `p < 1` for `g < 1`, an input of peak 1 keeps `v` within
///   `1 / (1 - p)`, and once it stops the peak of every further `T` frames is at most `p` times the
///   peak before: a finite ring-out for every trajectory of the delay
///   ([`echo_train_to_input_limited`](crate::echo_train_to_input_limited)). At `g = 1` (a frozen
///   loop) `p` is 1 and the peak never rises.
/// - **Several lines** that feed each other have the same bound over the largest window of them all,
///   `g` being the sum of the magnitudes that feed a line, since each value fed is within `k M`.
/// - **A filter in the loop**, between [`loop_tap`](Self::loop_tap) and [`push`](Self::push),
///   leaves the loop unable to grow when the absolute values of its impulse response sum to at most
///   1, as those of a one-pole lowpass of unity gain at DC do: the peak of all `v` so far is then
///   within the input's over `1 - p`. It rings for its own memory too, which the figure of
///   `echo_train_to_input_limited` does not count. A filter that can raise a peak breaks the bound.
/// - **A ramp** of the feedback or the delay changes `g` and `T` from frame to frame; the bound
///   holds at the largest of each.
///
/// Up to `g = 3 / (4 w - 1)` (0.75 for a cubic read) `k` is `w`, no value can pass it, and the loop
/// is [`DelayLine::tick`] bit for bit; a [`Nearest`](InterpolationMode::Nearest) or
/// [`Linear`](InterpolationMode::Linear) read is never limited, at any feedback. Above it the limit
/// acts on a crest that stands over every stored sample around it, so a loud high tone or noise in a
/// loop at a high feedback is trimmed a little where a sweep or the signal brings such a crest up.
///
/// The window's maxima are kept in stretches of 256 frames; a frame costs a comparison to push, and
/// at most 10 more where the read stands above its neighbours. Only [`new`](Self::new) allocates.
///
/// # Examples
///
/// A cubic loop of feedback 0.99 whose delay swaps between seven and a half and four and a half
/// frames every frame, a trajectory a plain loop grows without limit through:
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
    /// A silent line of `capacity` frames, saturated to [`MAX_CAPACITY`](crate::MAX_CAPACITY), read
    /// as `mode` says. Allocates.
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

    /// Writes one frame, as [`DelayLine::push`] does.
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

    /// Reads the output `delay` back from the last push, as [`DelayLine::read`] does: not limited.
    #[inline]
    #[must_use]
    pub fn read(&self, delay: ReadPosition) -> F {
        self.line.read(delay, self.mode)
    }

    /// The value a loop of period `delay` feeds back, read before the push as
    /// [`DelayLine::loop_tap`] reads it, and limited for a loop whose feedback is `gain`: the sum of
    /// the magnitudes of everything that scales such values into one line.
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

    /// Runs one frame of a feedback delay, as [`DelayLine::tick`] does with what is fed back
    /// limited.
    #[inline]
    pub fn tick(&mut self, x: F, delay: ReadPosition, feedback: F) -> F {
        let tap = self.loop_tap(delay, feedback);
        self.push(x + tap * feedback);
        self.read(delay)
    }

    /// Returns `false` if a NaN or an infinity has been pushed since the line was built or last
    /// [reset](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.line.is_finite()
    }

    /// Whether every frame the line holds is exactly 0 ([`DelayLine::is_at_rest`]).
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.line.is_at_rest()
    }

    /// Silences the line.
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
