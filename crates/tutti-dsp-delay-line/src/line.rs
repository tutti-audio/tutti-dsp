//! [`DelayLine`], the tapped delay line, and [`InterpolationMode`], how it reads between frames.

use alloc::boxed::Box;
use alloc::vec;
use tutti_dsp_interpolation::{cubic_hermite, lerp};
use tutti_units::{ReadPosition, Real, Samples};

/// The frames the buffer holds past the longest delay: the taps an interpolating read reaches
/// beyond a delay at the end of the line (a linear read one, a cubic read two).
const SPARE: usize = 3;

/// Half a frame, the step that rounds a position to its nearest whole frame.
const HALF: ReadPosition = ReadPosition::new(1 << (ReadPosition::FRACTION_BITS - 1));

/// How a [`DelayLine`] reads a delay that falls between two frames, as in Julius O. Smith,
/// *Physical Audio Signal Processing*, "Delay-Line Interpolation".
///
/// A delay that is swept lands between frames, and how the gap is filled is the difference
/// between a clean chorus and a gritty one. At a whole delay all three modes return the same
/// frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum InterpolationMode {
    /// The nearest whole frame (nearest-neighbour interpolation; a half rounds to the older
    /// frame). A swept delay steps by a whole frame at a time and is heard as zipper noise, so
    /// it suits a delay that does not move.
    Nearest,
    /// Linear interpolation between the two frames around the delay: `(1 - f) a + f b`. No
    /// stepping under modulation, at the price of a lowpass that is deepest at half a frame.
    #[default]
    Linear,
    /// The cubic Hermite spline with Catmull-Rom tangents through the four frames around the
    /// delay ([`cubic_hermite`]). It keeps the high frequencies that
    /// [`Linear`](Self::Linear) loses, for four reads a sample in place of two.
    CubicHermite,
}

impl InterpolationMode {
    /// The frames beyond a delay that this read reaches and so spreads an echo over, past the two
    /// that the tail already allows: the cubic read's fourth tap.
    pub(crate) const fn spread(self) -> usize {
        match self {
            Self::CubicHermite => 1,
            Self::Nearest | Self::Linear => 0,
        }
    }
}

/// A delay line over frames of the float `F`: one frame is pushed each step and any earlier
/// frame is read back, at a whole or fractional delay, up to the line's capacity.
///
/// Delay `0` is the frame pushed last. A recurrence that reads before it writes (a comb, an
/// all-pass, [`tick`](Self::tick)) reads the frame `D` steps before the one it is about to push
/// at delay `D - 1`.
///
/// A delay is a [`ReadPosition`], a count of `2^-32` frames, so a fraction keeps its precision
/// at any distance: 9.9 s at 192 kHz is 1.9 million frames and an `f32` delay has steps of an
/// eighth of a frame there. A delay past the capacity reads the capacity; the line never grows.
/// Everything is allocated in [`new`](Self::new).
///
/// A read at a whole delay is the stored frame itself, whatever its neighbours hold: it does not
/// weigh the next frame by a zero, so a non-finite neighbour does not reach it.
///
/// Every word that enters the line is checked once, as one accumulated sum, and
/// [`is_finite`](Self::is_finite) reads it: the line is not scanned (a 10 s line at 192 kHz holds
/// 1.9 million words).
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
/// use tutti_units::{ReadPosition, Samples};
///
/// let mut line = DelayLine::<f32>::new(Samples::new(8));
/// for x in [0.0, 1.0, 0.0] {
///     line.push(x);
/// }
/// // The impulse is at delay 1 (one push before the last) and the silence before it at delay 2:
/// // halfway between them the linear read is their mean.
/// let half = ReadPosition::new((1 << 32) + (1 << 31));
/// assert_eq!(line.read(half, InterpolationMode::Linear), 0.5);
/// ```
#[derive(Clone, Debug)]
pub struct DelayLine<F> {
    buf: Box<[F]>,
    /// The slot the next push writes.
    write: usize,
    capacity: Samples,
    end: ReadPosition,
    /// The sum of `v - v` over the words pushed: 0, or NaN once one was not finite.
    pushed: F,
}

/// The longest capacity a [`DelayLine`] is built with: 2^24 frames, 87 s at 192 kHz.
/// [`DelayLine::new`] saturates a longer `capacity` to it, so a rate or a length no device has
/// cannot make an allocation that aborts. [`DelayTime`](crate::DelayTime) sizes lines up to it.
pub const MAX_CAPACITY: Samples = Samples::new(1 << 24);

impl<F: Real> DelayLine<F> {
    /// A silent line that holds delays from 0 to `capacity` frames, saturated to
    /// [`MAX_CAPACITY`]: [`capacity`](Self::capacity) reports what it holds.
    /// Allocates `capacity + 3` words: build it on the control side.
    #[must_use]
    pub fn new(capacity: Samples) -> Self {
        let capacity = Samples::new(capacity.get().min(MAX_CAPACITY.get()));
        Self {
            buf: vec![F::ZERO; capacity.get() + SPARE].into_boxed_slice(),
            write: 0,
            capacity,
            end: ReadPosition::from_samples(capacity),
            pushed: F::ZERO,
        }
    }

    /// The longest delay the line holds, in frames.
    #[must_use]
    pub fn capacity(&self) -> Samples {
        self.capacity
    }

    /// Writes one frame, which becomes delay 0 and moves every earlier frame one further back.
    /// Call it once per frame: the pushes are the line's clock.
    #[inline]
    #[expect(
        clippy::eq_op,
        reason = "`x - x` is 0 for a finite `x` and NaN for a NaN or an infinity, the one test of is_finite"
    )]
    pub fn push(&mut self, x: F) {
        self.pushed += x - x;
        self.buf[self.write] = x;
        self.write += 1;
        if self.write == self.buf.len() {
            self.write = 0;
        }
    }

    /// Adds `x` to the frame `delay` whole frames back, which is a wave injected at a point along a
    /// line (Julius O. Smith, *Physical Audio Signal Processing*, "Digital Waveguide Models": a
    /// force on a string adds to the traveling wave at its place). The frame is read at `delay`
    /// from then on, and one push later at `delay + 1`. A `delay` past the capacity adds to the
    /// capacity's frame. Like [`push`](Self::push), it takes `x` into the accumulator
    /// [`is_finite`](Self::is_finite) reads, so an injected NaN or infinity is found. A finite `x` whose sum
    /// with the frame overflows to infinity inside the cell is not flagged here: it reaches the accumulator
    /// when the loop reads and pushes the frame, so it is flagged one trip late. No allocation.
    #[inline]
    #[expect(
        clippy::eq_op,
        reason = "`x - x` is 0 for a finite `x` and NaN for a NaN or an infinity, the one test of is_finite"
    )]
    pub fn add(&mut self, delay: Samples, x: F) {
        self.pushed += x - x;
        let k = delay.get().min(self.capacity.get());
        let len = self.buf.len();
        let i = self.write + len - 1 - k;
        self.buf[if i >= len { i - len } else { i }] += x;
    }

    /// The frame `k` pushes before the last, `k` below the buffer's length.
    #[inline]
    fn tap(&self, k: usize) -> F {
        let len = self.buf.len();
        debug_assert!(k < len, "{k} frames back in a line of {len}");
        // `write < len` and `k < len`, so the sum is below `2 len`: one subtraction wraps it.
        let i = self.write + len - 1 - k;
        self.buf[if i >= len { i - len } else { i }]
    }

    /// Reads the line `delay` back from the last push, filling a fraction of a frame as `mode`
    /// says. A `delay` past [`capacity`](Self::capacity) reads the capacity. No allocation.
    ///
    /// A cubic read at the newest frame has no frame before it and uses the newest in its place.
    #[inline]
    #[must_use]
    pub fn read(&self, delay: ReadPosition, mode: InterpolationMode) -> F {
        let delay = delay.min(self.end);
        match mode {
            InterpolationMode::Nearest => {
                self.tap(delay.saturating_add(HALF, Samples::new(1)).frames().get())
            }
            InterpolationMode::Linear => {
                let whole = delay.frames().get();
                let a = self.tap(whole);
                let fraction = F::from_fraction_bits(delay.fraction_bits());
                if fraction == F::ZERO {
                    return a;
                }
                lerp(a, self.tap(whole + 1), fraction)
            }
            InterpolationMode::CubicHermite => {
                let whole = delay.frames().get();
                let y1 = self.tap(whole);
                let fraction = F::from_fraction_bits(delay.fraction_bits());
                if fraction == F::ZERO {
                    return y1;
                }
                let y0 = self.tap(whole.saturating_sub(1));
                cubic_hermite(y0, y1, self.tap(whole + 1), self.tap(whole + 2), fraction)
            }
        }
    }

    /// Reads the frame `delay` whole frames back, with no interpolation. A `delay` past the
    /// capacity reads the capacity. No allocation.
    #[inline]
    #[must_use]
    pub fn read_whole(&self, delay: Samples) -> F {
        self.tap(delay.get().min(self.capacity.get()))
    }

    /// The feedback tap of a loop whose output is read at `delay` after the push: the frame one
    /// nearer, read before the push, so that the loop's period is `delay` and not `delay + 1`.
    ///
    /// A loop of `D` whole frames (a comb, an all-pass, an FDN line, a plate's lattice, a
    /// waveguide's rail) is a line of capacity `D - 1`, this tap at `D - 1`, then the push, then the
    /// output at `D`. A `delay` past the capacity is the capacity, and one under a frame reads the
    /// frame pushed last. [`tick`](Self::tick) is the scalar loop built from it. No allocation.
    #[inline]
    #[must_use]
    pub fn loop_tap(&self, delay: ReadPosition, mode: InterpolationMode) -> F {
        self.read(delay.min(self.end).saturating_sub(Samples::new(1)), mode)
    }

    /// One frame of a feedback delay: reads the feedback tap, pushes `x` plus the tap scaled by
    /// `feedback`, and returns the output read at `delay`.
    ///
    /// The tap is read one frame nearer than the output (before the push), so the loop's period
    /// is the output delay: with a whole `delay` of `D` frames the impulse response is
    /// `feedback^k` at `(k + 1) D` (PASP, "Feedback Comb Filters"). A `delay` under one frame
    /// feeds back the frame just pushed. A `delay` past the capacity is the capacity. No
    /// allocation.
    #[inline]
    pub fn tick(&mut self, x: F, delay: ReadPosition, feedback: F, mode: InterpolationMode) -> F {
        let tap = self.loop_tap(delay, mode);
        self.push(x + tap * feedback);
        self.read(delay, mode)
    }

    /// Whether every frame pushed since the line was built or last [reset](Self::reset) is
    /// finite: `false` means a non-finite value has ever entered since the reset, not that one is
    /// in the line now, so a feedforward reader, which does not recirculate it, does not reset on
    /// it. A line whose recurrence feeds a frame back into itself keeps a NaN or an infinity
    /// for as long as it circulates: the caller that runs one asks at the end of a block and
    /// resets the line if the answer is no.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.pushed.is_finite()
    }

    /// Silences the line, forgets every non-finite frame pushed, and returns to delay 0 of
    /// silence. No allocation.
    pub fn reset(&mut self) {
        self.buf.fill(F::ZERO);
        self.write = 0;
        self.pushed = F::ZERO;
    }
}

#[cfg(test)]
mod tests;
