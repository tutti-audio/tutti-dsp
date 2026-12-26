use alloc::boxed::Box;
use alloc::vec;
use tutti_dsp_interpolation::{cubic_hermite, lagrange, lerp};
use tutti_dsp_section::negligible;
use tutti_units::{ReadPosition, Real, Samples};

use crate::LagrangeOrder;

/// The frames the buffer holds past the longest delay, for the neighbours an interpolating read
/// takes beyond a delay at the end of the line (a linear read one, a cubic read two, and a Lagrange
/// read of the highest order near the newest frame, which starts at the newest frame and takes that
/// order plus one).
const SPARE: usize = LagrangeOrder::MAX_FRAMES;

/// Half a frame, the step that rounds a position to its nearest whole frame.
const HALF: ReadPosition = ReadPosition::new(1 << (ReadPosition::FRACTION_BITS - 1));

/// How a [`DelayLine`] works out the signal between two stored frames.
///
/// A delay need not be a whole number of frames, and a delay that is swept (as in a chorus) almost
/// never is. The line then estimates the value in between from the frames around it
/// (*interpolation*). The choices trade speed for how much of the treble survives. At a whole delay
/// every mode returns the stored frame.
///
/// [`Linear`](Self::Linear) is the default and a good first choice. Use
/// [`CubicHermite`](Self::CubicHermite) or [`Lagrange`](Self::Lagrange) when the loss of treble is
/// audible, and [`Nearest`](Self::Nearest) only for a delay that does not move.
///
/// After Julius O. Smith, *Physical Audio Signal Processing*, "Delay-Line Interpolation".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum InterpolationMode {
    /// The nearest stored frame, with no interpolation between frames.
    ///
    /// A half rounds to the older frame. A swept delay jumps a whole frame at a time, which is heard
    /// as a crackle ("zipper noise").
    Nearest,
    /// A straight line between the two frames around the delay: `(1 - f) a + f b`.
    ///
    /// It sweeps without steps. It also dulls the sound a little (a low-pass), most when the delay is
    /// halfway between two frames.
    #[default]
    Linear,
    /// A smooth curve through the four frames around the delay.
    ///
    /// It keeps more of the treble than [`Linear`](Self::Linear), for four reads a sample in place of
    /// two. The curve is the cubic Hermite spline with Catmull-Rom tangents ([`cubic_hermite`]).
    CubicHermite,
    /// The polynomial through `order + 1` frames around the delay.
    ///
    /// A higher [`LagrangeOrder`] keeps more of the treble and costs more reads. It never boosts any
    /// frequency: its gain is 1 at 0 Hz and at most 1 everywhere else. A read can still peak higher
    /// than the frames it reads, by at most [`LagrangeOrder::weight_sum`] times.
    ///
    /// # Delays close to the newest frame
    ///
    /// The read needs frames on both sides of the delay. A delay near 0 does not have enough frames
    /// before it, so the line lowers the order there, to at most `2 * floor(delay) + 2`. The output
    /// stays continuous where the order changes, because every order returns the stored frame at a
    /// whole delay.
    ///
    /// # Algorithm
    ///
    /// The frames used are the `order + 1` frames starting at `floor(delay) - (order - 1) / 2`
    /// (integer division). An odd order has the delay between the middle two, and an even order has
    /// it in the interval one before the middle frame. So the set of frames never jumps while the
    /// delay stays between the same two whole numbers, as it would if the set were centred on the
    /// rounded delay.
    ///
    /// An off-centre polynomial would boost high frequencies (at half a frame from the newest frame,
    /// the gain at the Nyquist frequency, half the sample rate, would be 2.5 for order 5 and over 6
    /// for order 7). This is why the order is lowered instead.
    ///
    /// See Julius O. Smith, *Physical Audio Signal Processing*, "Lagrange Interpolation".
    Lagrange(LagrangeOrder),
}

impl InterpolationMode {
    /// Returns the number of stored frames one read combines.
    ///
    /// That is 1 for [`Nearest`](Self::Nearest), 2 for [`Linear`](Self::Linear), 4 for
    /// [`CubicHermite`](Self::CubicHermite) and the order plus one for [`Lagrange`](Self::Lagrange).
    /// The `taps` argument of [`echo_train_to_input`](crate::echo_train_to_input) is this number.
    #[must_use]
    pub const fn taps(self) -> usize {
        match self {
            Self::Nearest => 1,
            Self::Linear => 2,
            Self::CubicHermite => 4,
            Self::Lagrange(order) => order.get() as usize + 1,
        }
    }

    /// The extra frames an echo is smeared over by this read, past the two that the tail already
    /// allows for: the cubic read's fourth tap.
    pub(crate) const fn spread(self) -> usize {
        match self {
            Self::CubicHermite => 1,
            Self::Lagrange(order) => order.spread(),
            Self::Nearest | Self::Linear => 0,
        }
    }
}

/// A buffer that remembers the last samples of a signal, so you can read one from some time ago.
///
/// [Push](Self::push) one value per frame (a *frame* is one time step of audio), then
/// [read](Self::read) the value any number of frames back, up to the *capacity* chosen when the
/// line is built. The number of frames back is the *delay*. Delay 0 is the value pushed last.
/// One line holds one channel. `F` is the sample type, `f32` or `f64`.
///
/// This is the raw building block. For a finished echo effect use [`Delay`](crate::Delay). For a
/// feedback loop whose delay is swept while it runs, use [`FeedbackLine`](crate::FeedbackLine).
///
/// # Examples
///
/// Push three samples and read between two of them:
///
/// ```
/// use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
/// use tutti_units::{ReadPosition, Samples};
///
/// let mut line = DelayLine::<f32>::new(Samples::new(8));
/// for x in [0.0, 1.0, 0.0] {
///     line.push(x);
/// }
/// // The 1.0 is at delay 1 and the 0.0 before it at delay 2. A `ReadPosition` counts
/// // 2^-32 frames, so this is a delay of 1.5 frames.
/// let half = ReadPosition::new((1 << 32) + (1 << 31));
/// assert_eq!(line.read(half, InterpolationMode::Linear), 0.5);
/// ```
///
/// # Delays between frames
///
/// A delay is a [`ReadPosition`], a fixed-point count of `2^-32` frames, so it is as precise far
/// back as it is near. A floating-point count would not be: at 192 kHz a delay of 9.9 s is 1.9
/// million frames, where an `f32` moves in steps of an eighth of a frame.
///
/// A delay past the capacity reads the capacity. A read at a whole delay returns the stored value
/// exactly and does not touch its neighbours, so a NaN next to it does not leak in.
///
/// # Silence and bad values
///
/// A value quieter than [`negligible`] (about 380 dB below full scale) is stored as exactly 0, so
/// a fading feedback loop reaches true silence. See [`is_at_rest`](Self::is_at_rest).
///
/// The line keeps note of any NaN or infinity that goes in, and [`is_finite`](Self::is_finite)
/// reports it without searching the buffer.
///
/// # Memory
///
/// [`new`](Self::new) allocates the whole buffer. The line never grows, and nothing else allocates.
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

/// The largest capacity of a [`DelayLine`]: 2^24 frames, which is 87 s at 192 kHz.
///
/// [`DelayLine::new`] lowers a larger request to this, so an absurd sample rate or length cannot
/// cause an allocation that aborts the program. [`DelayTime`](crate::DelayTime) stays within it
/// too.
pub const MAX_CAPACITY: Samples = Samples::new(1 << 24);

impl<F: Real> DelayLine<F> {
    /// Creates a silent line that can delay by up to `capacity` frames.
    ///
    /// A `capacity` over [`MAX_CAPACITY`] is lowered to it. [`capacity`](Self::capacity) returns what
    /// was built. A capacity of 0 allows delay 0 only.
    ///
    /// It allocates `capacity + 8` values, so call it while setting up and not from a real-time audio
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

    /// Appends one value, which becomes delay 0.
    ///
    /// Every earlier value moves one frame further back. Call it once per frame: the pushes are how
    /// the line counts time.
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

    /// Adds `x` to the value already stored `delay` frames back.
    ///
    /// Use it to feed a signal into the middle of a line, as when exciting a simulated string
    /// (a *digital waveguide*) partway along. The sum stays in the line: it is at `delay` now and at
    /// `delay + 1` after the next [`push`](Self::push). A `delay` past the capacity adds to the
    /// oldest value, the one at the capacity.
    ///
    /// A NaN or an infinity in `x` is recorded, so [`is_finite`](Self::is_finite) returns `false`. A
    /// finite `x` whose sum overflows to infinity is recorded only later, if that value is read and
    /// pushed again.
    ///
    /// See Julius O. Smith, *Physical Audio Signal Processing*, "Digital Waveguide Models".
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
    /// // The value pushed first is now at delay 1. Add to it.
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

    /// Returns the signal `delay` frames back from the last push.
    ///
    /// `mode` says how to estimate the value when `delay` falls between two frames. A `delay` past
    /// [`capacity`](Self::capacity) reads the capacity. A cubic read between delay 0 and delay 1 has
    /// no newer value to use on one side, so it uses the newest value twice.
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

    /// Returns the value stored a whole number of frames back.
    ///
    /// A `delay` past the capacity reads the capacity.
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

    /// Returns `N` consecutive values, oldest first, the newest of them `back` frames back.
    ///
    /// Element `k` is [`read_whole(back + N - 1 - k)`](Self::read_whole), so anything past the
    /// capacity reads the capacity. Within the capacity this is one or two memory copies, which is
    /// faster than `N` separate reads and lets the compiler vectorize what you do with the result.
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

    /// Returns the value to feed back in a loop that repeats every `delay` frames.
    ///
    /// Use it when you build your own feedback loop, for example with a filter inside it. Call it
    /// before this frame's [`push`](Self::push). It reads at `delay - 1`, because the push that
    /// follows moves everything one frame back. Then [`read`](Self::read) at `delay` gives the output.
    /// [`tick`](Self::tick) does these three steps for a plain loop.
    ///
    /// A `delay` past the capacity is treated as the capacity, and one under a frame reads the value
    /// pushed last.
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
    /// // For a loop of 3 frames, this is the value 2 frames back from the last push.
    /// let three = ReadPosition::from_samples(Samples::new(3));
    /// assert_eq!(line.loop_tap(three, InterpolationMode::Nearest), 1.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn loop_tap(&self, delay: ReadPosition, mode: InterpolationMode) -> F {
        self.read(delay.min(self.end).saturating_sub(Samples::new(1)), mode)
    }

    /// Runs one frame of a feedback echo and returns the output.
    ///
    /// It pushes `x` plus `feedback` times the value from one loop ago, then reads `delay` frames
    /// back. With a whole `delay` of `D` frames, one impulse (a single sample of 1) comes out as
    /// `feedback^k` at frame `(k + 1) * D`: at `D`, `2D`, `3D` and so on. The output does not contain
    /// `x` itself unless `delay` is under one frame.
    ///
    /// A line of capacity `D` is enough for a loop of `D` frames, and a longer `delay` is treated as
    /// the capacity. A `delay` under one frame feeds back the value pushed last.
    ///
    /// If `delay` moves quickly while `feedback` is high and `mode` is cubic or a Lagrange order of 2
    /// or more, the loop can grow without limit. Use [`FeedbackLine`](crate::FeedbackLine) for a
    /// swept delay.
    ///
    /// # Examples
    ///
    /// A loop of 3 frames that keeps half each time round:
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

    /// Returns `false` if a NaN or an infinity has gone into the line since it was built or reset.
    ///
    /// It stays `false` even after the bad value has moved out of reach. A feedback loop would repeat
    /// such a value for ever, so check this after each block and call [`reset`](Self::reset). A line
    /// that does not feed back into itself need not be reset.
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

    /// Fills the line with silence and forgets any NaN or infinity seen.
    pub fn reset(&mut self) {
        self.buffer.fill(F::ZERO);
        self.write = 0;
        self.pushed = F::ZERO;
        self.silent = self.buffer.len();
    }

    /// Returns `true` if every value in the line is exactly 0.
    ///
    /// Reads then give exactly 0 until something else is pushed or added, so a caller can skip
    /// processing silent input. A new or [reset](Self::reset) line is at rest, and so is one that has
    /// been pushed zeros over its whole buffer. The check is one comparison, not a search.
    ///
    /// Values quieter than [`negligible`] are pushed as 0, so a loop that fades does reach rest.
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
    /// // The buffer is the capacity of 2 and 8 spare values: ten zeros clear it.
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
