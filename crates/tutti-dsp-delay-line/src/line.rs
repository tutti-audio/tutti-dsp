use alloc::boxed::Box;
use alloc::vec;
use tutti_dsp_interpolation::{cubic_hermite, lagrange, lerp};
use tutti_dsp_section::negligible;
use tutti_units::{ReadPosition, Real, Samples};

use crate::LagrangeOrder;

/// The frames the buffer holds past the longest delay: the taps an interpolating read reaches
/// beyond a delay at the end of the line (a linear read one, a cubic read two, and a Lagrange read
/// of the highest order near the newest frame, whose nodes are that order plus one frames from
/// the newest).
const SPARE: usize = LagrangeOrder::MAX_FRAMES;

/// Half a frame, the step that rounds a position to its nearest whole frame.
const HALF: ReadPosition = ReadPosition::new(1 << (ReadPosition::FRACTION_BITS - 1));

/// How a [`DelayLine`] reads a delay that falls between two frames.
///
/// After Julius O. Smith, *Physical Audio Signal Processing*, "Delay-Line Interpolation". A delay
/// that is swept lands between frames, and how the gap is filled sets how clean a chorus sounds.
/// At a whole delay every mode returns the same frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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
    /// The Lagrange polynomial of the order given, through the order plus one frames around the
    /// delay ([`lagrange`]): a delay-centred read for an odd order, which reproduces every
    /// polynomial of that degree exactly (Julius O. Smith, *Physical Audio Signal Processing*,
    /// "Lagrange Interpolation"). Its magnitude is 1 at DC and never above 1 at any frequency, so it
    /// only loses high frequencies, and the weights it gives a frame sum to at most
    /// [`LagrangeOrder::weight_sum`] in magnitude, whatever the fraction.
    ///
    /// The nodes are the `order + 1` frames from `floor(delay) - (order - 1) / 2` (an integer
    /// division), so an odd order has the delay between the middle two nodes and an even order
    /// has it in the interval one before the middle node: the integer part of the delay never
    /// jumps within the interval it is read in, which a rounded centre would do. A delay near
    /// the newest frame has fewer frames before it than the centre wants. It is then read at the
    /// highest order that still has its nodes centred, `2 floor(delay) + 2` (the nodes start at the
    /// newest frame): a polynomial through nodes with the delay off to one side boosts the high
    /// frequencies (at half a frame from the newest frame the order 5 read has magnitude 2.5 at the
    /// Nyquist frequency and the order 7 read over 6), which a lower centred order does not. Every
    /// order reads a whole delay as the stored frame, so the read is continuous where the order steps.
    Lagrange(LagrangeOrder),
}

impl InterpolationMode {
    /// The frames one read weighs: 1 for [`Nearest`](Self::Nearest), 2 for [`Linear`](Self::Linear), 4 for
    /// [`CubicHermite`](Self::CubicHermite) and the order plus one for [`Lagrange`](Self::Lagrange).
    #[must_use]
    pub const fn taps(self) -> usize {
        match self {
            Self::Nearest => 1,
            Self::Linear => 2,
            Self::CubicHermite => 4,
            Self::Lagrange(order) => order.get() as usize + 1,
        }
    }

    /// The frames beyond a delay that this read reaches and so spreads an echo over, past the two
    /// that the tail already allows: the cubic read's fourth tap.
    pub(crate) const fn spread(self) -> usize {
        match self {
            Self::CubicHermite => 1,
            Self::Lagrange(order) => order.spread(),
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
    buffer: Box<[F]>,
    /// The slot the next push writes.
    write: usize,
    capacity: Samples,
    end: ReadPosition,
    /// The sum of `v - v` over the words pushed: 0, or NaN once one was not finite.
    pushed: F,
    /// The words written one after another that are exactly 0, up to the buffer's length: the line
    /// is at rest when it reaches that.
    silent: usize,
}

/// The longest capacity a [`DelayLine`] is built with: 2^24 frames, 87 s at 192 kHz.
/// [`DelayLine::new`] saturates a longer `capacity` to it, so a rate or a length no device has
/// cannot make an allocation that aborts. [`DelayTime`](crate::DelayTime) sizes lines up to it.
pub const MAX_CAPACITY: Samples = Samples::new(1 << 24);

impl<F: Real> DelayLine<F> {
    /// A silent line that holds delays from 0 to `capacity` frames, saturated to
    /// [`MAX_CAPACITY`]: [`capacity`](Self::capacity) reports what it holds.
    /// Allocates `capacity + 8` words, so call it when setting up and not from a real-time audio
    /// callback.
    #[must_use]
    pub fn new(capacity: Samples) -> Self {
        let capacity = Samples::new(capacity.get().min(MAX_CAPACITY.get()));
        Self {
            buffer: vec![F::ZERO; capacity.get() + SPARE].into_boxed_slice(),
            write: 0,
            capacity,
            end: ReadPosition::from_samples(capacity),
            pushed: F::ZERO,
            silent: capacity.get() + SPARE,
        }
    }

    /// Returns the longest delay the line holds, in frames.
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
        // A word under `negligible` is 0: under flush-to-zero a loop through an interpolated read
        // may sustain a cycle near the smallest normal float, and the line is at rest only at 0.
        // A word that is NaN is not under it, and is stored as it is.
        let x = if x.abs() < negligible::<F>() {
            F::ZERO
        } else {
            x
        };
        self.silent = if x == F::ZERO {
            (self.silent + 1).min(self.buffer.len())
        } else {
            0
        };
        self.buffer[self.write] = x;
        self.write += 1;
        if self.write == self.buffer.len() {
            self.write = 0;
        }
    }

    /// Adds `x` to the frame stored `delay` frames back, as a wave injected at a point along the
    /// line.
    ///
    /// Use it to excite a digital waveguide at a position along the string (Julius O. Smith,
    /// *Physical Audio Signal Processing*, "Digital Waveguide Models": a force on a string adds to
    /// the traveling wave at its place). The frame keeps the sum from then on: it is read at `delay`
    /// now and at `delay + 1` after the next [`push`](Self::push). A `delay` past the capacity adds
    /// to the oldest frame.
    ///
    /// A NaN or an infinity in `x` is recorded as for `push`, so [`is_finite`](Self::is_finite)
    /// reports it. A finite `x` that makes the stored frame overflow to infinity is reported one loop
    /// trip later, when the frame is read and pushed again.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::DelayLine;
    /// use tutti_units::Samples;
    ///
    /// let mut line = DelayLine::<f64>::new(Samples::new(4));
    /// line.push(1.0);
    /// line.push(0.0);
    /// // The frame pushed first is now at delay 1; add to it.
    /// line.add(Samples::new(1), 0.5);
    /// assert_eq!(line.read_whole(Samples::new(1)), 1.5);
    /// // One push later it is at delay 2.
    /// line.push(0.0);
    /// assert_eq!(line.read_whole(Samples::new(2)), 1.5);
    /// ```
    #[inline]
    #[expect(
        clippy::eq_op,
        reason = "`x - x` is 0 for a finite `x` and NaN for a NaN or an infinity, the one test of is_finite"
    )]
    pub fn add(&mut self, delay: Samples, x: F) {
        self.pushed += x - x;
        if x != F::ZERO {
            self.silent = 0;
        }
        let k = delay.get().min(self.capacity.get());
        let len = self.buffer.len();
        let i = self.write + len - 1 - k;
        self.buffer[if i >= len { i - len } else { i }] += x;
    }

    /// A loop over this line, `N` frames at once: for each `x` of each group in order, takes the
    /// frame `capacity` back, pushes the first of `step(old, x)` and leaves the second in `x`.
    ///
    /// `N` is `capacity + 1`, so the frames a group takes are the ones the group before pushed:
    /// they are carried from one to the next, and no step waits on another of its group. `step`
    /// keeps a non-finite `old` non-finite. The line is left as that many calls of `read_whole`
    /// and [`push`](Self::push) leave it.
    #[inline]
    pub(crate) fn exchange<const N: usize>(
        &mut self,
        groups: &mut [[F; N]],
        step: impl Fn(F, F) -> (F, F),
    ) {
        debug_assert_eq!(
            N,
            self.capacity.get() + 1,
            "a group is one trip of the loop"
        );
        let len = self.buffer.len();
        let wrap = |i: usize| if i >= len { i - len } else { i };
        let negligible = negligible::<F>();
        let mut write = self.write;
        let mut silent = self.silent;
        let mut old: [F; N] = core::array::from_fn(|k| self.buffer[wrap(write + len - N + k)]);
        for group in groups.iter_mut() {
            let mut stored = [F::ZERO; N];
            for ((x, stored), old) in group.iter_mut().zip(&mut stored).zip(old) {
                (*stored, *x) = step(old, *x);
            }
            for v in &mut stored {
                if v.abs() < negligible {
                    *v = F::ZERO;
                }
            }
            silent = if stored[N - 1] != F::ZERO {
                0
            } else {
                match stored.iter().rposition(|&v| v != F::ZERO) {
                    Some(last) => N - 1 - last,
                    None => (silent + N).min(len),
                }
            };
            match self.buffer[write..].first_chunk_mut() {
                Some(chunk) => *chunk = stored,
                None => {
                    for (k, v) in stored.into_iter().enumerate() {
                        self.buffer[wrap(write + k)] = v;
                    }
                }
            }
            write = wrap(write + N);
            old = stored;
        }
        if !groups.is_empty() {
            // A non-finite frame stays in the loop, so the last group shows any that was pushed.
            for v in old {
                #[expect(
                    clippy::eq_op,
                    reason = "`x - x` is 0 for a finite `x` and NaN for a NaN or an infinity"
                )]
                let finite = v - v;
                self.pushed += finite;
            }
        }
        self.write = write;
        self.silent = silent;
    }

    /// The frame `k` pushes before the last, `k` below the buffer's length.
    #[inline]
    fn tap(&self, k: usize) -> F {
        let len = self.buffer.len();
        debug_assert!(k < len, "{k} frames back in a line of {len}");
        // `write < len` and `k < len`, so the sum is below `2 len`: one subtraction wraps it.
        let i = self.write + len - 1 - k;
        self.buffer[if i >= len { i - len } else { i }]
    }

    /// Reads the line `delay` back from the last push, filling a fraction of a frame as `mode`
    /// says. A `delay` past [`capacity`](Self::capacity) reads the capacity.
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
            InterpolationMode::Lagrange(order) => {
                let whole = delay.frames().get();
                let fraction = F::from_fraction_bits(delay.fraction_bits());
                if fraction == F::ZERO {
                    return self.tap(whole);
                }
                // The highest order whose nodes start no earlier than the newest frame while the
                // delay stays in its centred interval, and the first node and the delay's offset
                // from it.
                let order = order
                    .get()
                    .min(u8::try_from(2 * whole + 2).unwrap_or(u8::MAX));
                let first = whole - LagrangeOrder::reach_of(order);
                let x = F::lit((whole - first) as f64) + fraction;
                match order {
                    1 => self.lagrange_read::<2>(first, x),
                    2 => self.lagrange_read::<3>(first, x),
                    3 => self.lagrange_read::<4>(first, x),
                    4 => self.lagrange_read::<5>(first, x),
                    5 => self.lagrange_read::<6>(first, x),
                    6 => self.lagrange_read::<7>(first, x),
                    _ => self.lagrange_read::<8>(first, x),
                }
            }
        }
    }

    /// The Lagrange polynomial through the `M` frames from `first` back, read at `x` frames from
    /// the first.
    #[inline]
    fn lagrange_read<const M: usize>(&self, first: usize, x: F) -> F {
        let weights = lagrange::<F, M>(x);
        let mut sum = F::ZERO;
        for (k, weight) in weights.into_iter().enumerate() {
            sum += weight * self.tap(first + k);
        }
        sum
    }

    /// Reads the frame `delay` whole frames back, with no interpolation. A `delay` past the
    /// capacity reads the capacity.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::DelayLine;
    /// use tutti_units::Samples;
    ///
    /// let mut line = DelayLine::<f32>::new(Samples::new(2));
    /// for x in [1.0, 2.0, 3.0] {
    ///     line.push(x);
    /// }
    /// assert_eq!(line.read_whole(Samples::new(0)), 3.0);
    /// assert_eq!(line.read_whole(Samples::new(2)), 1.0);
    /// // Past the capacity it reads the capacity.
    /// assert_eq!(line.read_whole(Samples::new(9)), 1.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn read_whole(&self, delay: Samples) -> F {
        self.tap(delay.get().min(self.capacity.get()))
    }

    /// The `N` frames that end `back` whole frames back, oldest first: element `k` is
    /// [`read_whole(back + N - 1 - k)`](Self::read_whole), so a frame past the capacity reads the
    /// capacity.
    ///
    /// Within the capacity the frames are one copy, two where they cross the end of the buffer, so
    /// a sum over a tap can be computed for `N` outputs side by side.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::DelayLine;
    /// use tutti_units::Samples;
    ///
    /// let mut line = DelayLine::<f32>::new(Samples::new(4));
    /// for x in [1.0, 2.0, 3.0, 4.0, 5.0] {
    ///     line.push(x);
    /// }
    /// assert_eq!(line.read_whole_chunk(Samples::new(1)), [2.0, 3.0, 4.0]);
    /// ```
    #[inline]
    #[must_use]
    pub fn read_whole_chunk<const N: usize>(&self, back: Samples) -> [F; N] {
        let oldest = back.get().saturating_add(N.saturating_sub(1));
        if oldest > self.capacity.get() {
            return core::array::from_fn(|k| {
                self.read_whole(Samples::new(back.get().saturating_add(N - 1 - k)))
            });
        }
        let len = self.buffer.len();
        let i = self.write + len - 1 - oldest;
        let (start, end) = self.buffer.split_at(if i >= len { i - len } else { i });
        if let Some(chunk) = end.first_chunk::<N>() {
            return *chunk;
        }
        let mut chunk = [F::ZERO; N];
        let (older, newer) = chunk.split_at_mut(end.len());
        older.copy_from_slice(end);
        newer.copy_from_slice(&start[..newer.len()]);
        chunk
    }

    /// The feedback tap of a loop whose output is read at `delay` after the push: the frame one
    /// nearer, read before the push, so that the loop's period is `delay` and not `delay + 1`.
    ///
    /// A loop of `D` whole frames (a comb, an all-pass, an FDN line, a plate's lattice, a
    /// waveguide's rail) reads this tap at `D - 1`, pushes, then reads the output at `D`. A `delay`
    /// past the capacity is the capacity, and one under a frame reads the frame pushed last.
    /// [`tick`](Self::tick) is the scalar loop built from it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
    /// use tutti_units::{ReadPosition, Samples};
    ///
    /// let mut line = DelayLine::<f64>::new(Samples::new(3));
    /// for x in [1.0, 2.0, 3.0] {
    ///     line.push(x);
    /// }
    /// // The tap of a loop of 3 frames is the frame 2 back from the last push, which is 1.0.
    /// let three = ReadPosition::from_samples(Samples::new(3));
    /// assert_eq!(line.loop_tap(three, InterpolationMode::Nearest), 1.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn loop_tap(&self, delay: ReadPosition, mode: InterpolationMode) -> F {
        self.read(delay.min(self.end).saturating_sub(Samples::new(1)), mode)
    }

    /// Runs one frame of a feedback delay: reads the feedback tap, pushes `x` plus the tap scaled by
    /// `feedback`, and returns the output read at `delay`.
    ///
    /// With a read of negative weights (cubic, or Lagrange of order 2 and up) and a `delay` that
    /// moves at an audio rate at a high `feedback`, this loop can grow without limit: a loop whose
    /// delay is swept is a [`FeedbackLine`](crate::FeedbackLine).
    ///
    /// The tap is read one frame nearer than the output (before the push), so the loop's period is
    /// the output delay: with a whole `delay` of `D` frames the impulse response is `feedback^k` at
    /// `(k + 1) D` (PASP, "Feedback Comb Filters"). A line of capacity `D` holds a loop of `D`: a
    /// `delay` past the capacity is the capacity. A `delay` under one frame feeds back the frame just
    /// pushed.
    ///
    /// # Examples
    ///
    /// A loop of 3 frames that keeps half of what comes round echoes an impulse at 3, 6 and 9:
    ///
    /// ```
    /// use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
    /// use tutti_units::{ReadPosition, Samples};
    ///
    /// let mut line = DelayLine::<f64>::new(Samples::new(3));
    /// let delay = ReadPosition::from_samples(Samples::new(3));
    /// let mut out = [0.0; 10];
    /// for (n, y) in out.iter_mut().enumerate() {
    ///     let x = if n == 0 { 1.0 } else { 0.0 };
    ///     *y = line.tick(x, delay, 0.5, InterpolationMode::Nearest);
    /// }
    /// assert_eq!(out, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.25]);
    /// ```
    #[inline]
    pub fn tick(&mut self, x: F, delay: ReadPosition, feedback: F, mode: InterpolationMode) -> F {
        let tap = self.loop_tap(delay, mode);
        self.push(x + tap * feedback);
        self.read(delay, mode)
    }

    /// Returns `false` if a NaN or an infinity has been pushed (or added) since the line was built
    /// or last [reset](Self::reset), even if it has since left the line.
    ///
    /// A feedback loop recirculates such a value, so after a block that fed one in, call
    /// [`reset`](Self::reset). A feedforward reader does not recirculate it and need not reset.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::DelayLine;
    /// use tutti_units::Samples;
    ///
    /// let mut line = DelayLine::<f32>::new(Samples::new(2));
    /// line.push(1.0);
    /// assert!(line.is_finite());
    /// line.push(f32::NAN);
    /// assert!(!line.is_finite());
    /// line.reset();
    /// assert!(line.is_finite());
    /// ```
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.pushed.is_finite()
    }

    /// Silences the line, forgets every non-finite frame pushed, and returns to delay 0 of
    /// silence.
    pub fn reset(&mut self) {
        self.buffer.fill(F::ZERO);
        self.write = 0;
        self.pushed = F::ZERO;
        self.silent = self.buffer.len();
    }

    /// Whether every frame the line holds is exactly 0, so that a read of it is 0 until a nonzero
    /// frame is pushed or added. It is one comparison: the line counts the exact-zero frames it was
    /// given one after another, and a new line, a [reset](Self::reset) one and one pushed its whole
    /// length of zeros is at rest. A frame under [`negligible`] in magnitude is written as 0, so a
    /// loop that fades ends at rest.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::DelayLine;
    /// use tutti_units::Samples;
    ///
    /// let mut line = DelayLine::<f32>::new(Samples::new(2));
    /// assert!(line.is_at_rest());
    /// line.push(1.0);
    /// assert!(!line.is_at_rest());
    /// // The line holds 2 frames and a spare 8: ten zeros after the one clear it.
    /// for _ in 0..10 {
    ///     line.push(0.0);
    /// }
    /// assert!(line.is_at_rest());
    /// ```
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.silent >= self.buffer.len()
    }
}

#[cfg(test)]
mod tests;
