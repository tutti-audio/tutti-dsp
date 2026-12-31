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
/// A delay need not be a whole number of frames, and a swept delay (as in a chorus) almost never
/// is. The line then estimates the value in between. This is called *interpolation*.
///
/// [`Linear`](Self::Linear) is the default and a good first choice. At a whole delay every mode
/// returns the stored frame:
///
/// - [`Nearest`](Self::Nearest): cheapest, for a delay that does not move.
/// - [`Linear`](Self::Linear): smooth, but dulls the sound a little.
/// - [`CubicHermite`](Self::CubicHermite) and [`Lagrange`](Self::Lagrange): keep more treble, for
///   more work.
///
/// See [`DelayLine::read`] for an example.
///
/// After Julius O. Smith, *Physical Audio Signal Processing*, "Delay-Line Interpolation".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum InterpolationMode {
    /// The nearest stored frame, with no interpolation between frames.
    ///
    /// A half rounds to the older frame. A swept delay jumps a whole frame at a time, which is
    /// heard as a crackle ("zipper noise").
    Nearest,
    /// A straight line between the two frames around the delay: `(1 - f) a + f b`.
    ///
    /// It sweeps without steps. It also dulls the sound a little (a low-pass), most when the delay
    /// is halfway between two frames.
    #[default]
    Linear,
    /// A smooth curve through the four frames around the delay.
    ///
    /// It keeps more of the treble than [`Linear`](Self::Linear), for four reads a sample in place
    /// of two. The curve is the cubic Hermite spline with Catmull-Rom tangents ([`cubic_hermite`]).
    CubicHermite,
    /// The polynomial through `order + 1` frames around the delay.
    ///
    /// A higher [`LagrangeOrder`] keeps more of the treble and costs more reads. Its gain is 1 at 0
    /// Hz and at most 1 at every other frequency.
    ///
    /// A read can still peak higher than the frames it reads. The most is
    /// [`LagrangeOrder::weight_sum`] times.
    ///
    /// # Delays close to the newest frame
    ///
    /// The read needs frames on both sides of the delay. Near 0 there are too few before it, so the
    /// line lowers the order to at most `2 * floor(delay) + 2`.
    ///
    /// The output stays continuous where the order changes, because every order returns the stored
    /// frame at a whole delay.
    ///
    /// # Algorithm
    ///
    /// The frames used start at `floor(delay) - (order - 1) / 2` (integer division). An odd order
    /// has the delay between the middle two frames. An even order has it just before the middle
    /// one.
    ///
    /// So the set of frames changes only when the delay crosses a whole number. Centring on the
    /// rounded delay would not do that.
    ///
    /// The order is lowered near the newest frame because an off-centre polynomial boosts high
    /// frequencies. At half a frame back, order 5 would reach a gain of 2.5 at the Nyquist
    /// frequency (half the sample rate), and order 7 over 6.
    ///
    /// See Julius O. Smith, *Physical Audio Signal Processing*, "Lagrange Interpolation".
    Lagrange(LagrangeOrder),
}

impl InterpolationMode {
    /// Returns the number of stored frames one read combines.
    ///
    /// That is 1 for [`Nearest`](Self::Nearest), 2 for [`Linear`](Self::Linear), 4 for
    /// [`CubicHermite`](Self::CubicHermite) and the order plus one for
    /// [`Lagrange`](Self::Lagrange). The `taps` argument of
    /// [`echo_train_to_input`](crate::echo_train_to_input) is this number.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::InterpolationMode;
    ///
    /// assert_eq!(InterpolationMode::Linear.taps(), 2);
    /// assert_eq!(InterpolationMode::CubicHermite.taps(), 4);
    /// ```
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
/// [Push](Self::push) one value per frame, then [read](Self::read) any number of frames back. A
/// *frame* is one time step of audio, and the number of frames back is the *delay*.
///
/// A delay between two frames is estimated as an [`InterpolationMode`] says.
///
/// One line holds one channel of `f32` or `f64`. For a finished echo use [`Delay`](crate::Delay).
/// For a loop whose delay is swept use [`FeedbackLine`](crate::FeedbackLine).
///
/// # Examples
///
/// Delay 0 is the value pushed last:
///
/// ```
/// use tutti_dsp_delay_line::DelayLine;
/// use tutti_units::Samples;
///
/// let mut line = DelayLine::<f32>::new(Samples::new(8));
/// line.push(1.0);
/// line.push(2.0);
/// assert_eq!(line.read_whole(Samples::new(0)), 2.0);
/// assert_eq!(line.read_whole(Samples::new(1)), 1.0);
/// ```
///
/// A loop with something in it, here a sign flip. Read the value to feed back with
/// [`loop_tap`](Self::loop_tap), change it, push, then read the output:
///
/// ```
/// use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
/// use tutti_units::{ReadPosition, Samples};
///
/// let mut line = DelayLine::<f32>::new(Samples::new(3));
/// let delay = ReadPosition::from_samples(Samples::new(3));
/// let mut out = [0.0; 10];
/// for (n, y) in out.iter_mut().enumerate() {
///     let x = if n == 0 { 1.0 } else { 0.0 };
///     let back = -0.5 * line.loop_tap(delay, InterpolationMode::Nearest);
///     line.push(x + back);
///     *y = line.read(delay, InterpolationMode::Nearest);
/// }
/// assert_eq!((out[3], out[6], out[9]), (1.0, -0.5, 0.25));
/// ```
///
/// # Delays between frames
///
/// A delay is a [`ReadPosition`], a fixed-point count of `2^-32` frames. It is as precise far back
/// as it is near. An `f32` count would move in steps of an eighth of a frame at 1.9 million frames
/// (9.9 s at 192 kHz).
///
/// A delay past the capacity reads the capacity. A read at a whole delay returns the stored value
/// exactly, even next to a NaN.
///
/// # Silence and bad values
///
/// A value quieter than [`negligible`] (about 380 dB below full scale) is stored as exactly 0. So a
/// fading loop reaches true silence: see [`is_at_rest`](Self::is_at_rest).
///
/// The line also notes any NaN or infinity that goes in: see [`is_finite`](Self::is_finite).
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
    /// What [`since_forget`](Self::since_forget) adds to the write cursor. It changes at a
    /// [`forget`](Self::forget) and where the cursor wraps, so that a push costs nothing for it.
    cursor_offset: usize,
}

/// The largest capacity of a [`DelayLine`]: 2^24 frames, which is 87 s at 192 kHz.
///
/// [`DelayLine::new`] lowers a larger request to this. An absurd sample rate or length then cannot
/// cause an allocation that aborts the program.
pub const MAX_CAPACITY: Samples = Samples::new(1 << 24);

impl<F: Real> DelayLine<F> {
    /// Creates a silent line that can delay by up to `capacity` frames.
    ///
    /// A `capacity` over [`MAX_CAPACITY`] is lowered to it. [`capacity`](Self::capacity) returns
    /// what was built. A capacity of 0 allows delay 0 only.
    ///
    /// It allocates `capacity + 8` values, so call it while setting up and not from a real-time
    /// audio callback.
    ///
    /// See [`DelayLine`](Self#examples) for an example.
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
            cursor_offset: capacity.get() + SPARE,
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
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::DelayLine;
    /// use tutti_units::Samples;
    ///
    /// let mut line = DelayLine::<f32>::new(Samples::new(1));
    /// line.push(5.0);
    /// assert_eq!(line.read_whole(Samples::new(0)), 5.0);
    /// line.push(6.0);
    /// assert_eq!(line.read_whole(Samples::new(1)), 5.0);
    /// ```
    #[inline]
    pub fn push(&mut self, x: F) {
        self.push_in::<true>(x);
    }

    /// [`push`](Self::push) on a line that is [whole](Self::settle), without the upkeep of the
    /// mark: it stays whole.
    #[inline]
    pub(crate) fn push_whole(&mut self, x: F) {
        debug_assert!(self.cursor_offset >= self.buffer.len(), "the line is whole");
        self.push_in::<false>(x);
    }

    /// The push. `MARKED` moves the mark of [`forget`](Self::forget) on with the cursor.
    #[inline]
    #[expect(
        clippy::eq_op,
        reason = "`x - x` is 0 for a finite `x` and NaN for a NaN or an infinity, the one test of is_finite"
    )]
    pub(crate) fn push_in<const MARKED: bool>(&mut self, x: F) {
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
            if MARKED {
                self.cursor_offset = self
                    .cursor_offset
                    .wrapping_add(self.buffer.len())
                    .min(2 * self.buffer.len());
            }
        }
    }

    /// Adds `x` to the value already stored `delay` frames back.
    ///
    /// Use it to feed a signal into the middle of a line, as when plucking a simulated string (a
    /// *digital waveguide*) partway along. A `delay` past the capacity adds to the oldest value.
    ///
    /// The sum stays in the line. After the next [`push`](Self::push) it is at `delay + 1`.
    ///
    /// The first `add` after a [`forget`](Self::forget) that reaches back past what was pushed
    /// since writes 0 to every value in between, which takes time in proportion to `delay`.
    ///
    /// A NaN or an infinity in `x` is noted by [`is_finite`](Self::is_finite). A finite `x` whose
    /// sum overflows is noted only once that value is read and pushed again.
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
        // A value from before a `forget` is put to 0 before anything is added to it, and so are
        // the ones between it and the newest that was not.
        for age in self.since_forget()..=k {
            let i = self.write + len - 1 - age;
            self.buffer[if i >= len { i - len } else { i }] = F::ZERO;
        }
        self.set_since_forget(self.since_forget().max(k + 1));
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
    ///
    /// `MARKED` is for a line that may not be [whole](Self::settle).
    #[inline]
    pub(crate) fn exchange<const N: usize, const MARKED: bool>(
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
        let kept = if MARKED { self.since_forget() } else { len };
        debug_assert!(MARKED || self.cursor_offset >= len, "the line is whole");
        let mut old: [F; N] = core::array::from_fn(|k| {
            if N - 1 - k < kept {
                self.buffer[wrap(write + len - N + k)]
            } else {
                F::ZERO
            }
        });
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
        if MARKED {
            self.set_since_forget(kept.saturating_add(N * groups.len()));
        }
        self.silent = silent;
    }

    /// The value `k` frames back from the last push. The mark of [`forget`](Self::forget) is
    /// looked at only if `MARKED`: otherwise the line must be [whole](Self::settle).
    #[inline]
    fn tap_in<const MARKED: bool>(&self, k: usize) -> F {
        let len = self.buffer.len();
        debug_assert!(k < len, "{k} frames back in a line of {len}");
        // `write < len` and `k < len`, so the sum is below `2 len`: one subtraction wraps it.
        debug_assert!(MARKED || self.cursor_offset >= len, "the line is whole");
        if MARKED && k >= self.since_forget() {
            return F::ZERO;
        }
        let i = self.write + len - 1 - k;
        self.buffer[if i >= len { i - len } else { i }]
    }

    /// Returns the signal `delay` frames back from the last push.
    ///
    /// `mode` says how to estimate a value between two frames. A `delay` past
    /// [`capacity`](Self::capacity) reads the capacity.
    ///
    /// A cubic read between delay 0 and 1 has no newer value on one side, so it uses the newest
    /// twice.
    ///
    /// # Examples
    ///
    /// Halfway between the two newest values:
    ///
    /// ```
    /// use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
    /// use tutti_units::{ReadPosition, Samples};
    ///
    /// let mut line = DelayLine::<f32>::new(Samples::new(8));
    /// for x in [1.0, 2.0, 3.0] {
    ///     line.push(x);
    /// }
    /// // A `ReadPosition` counts 2^-32 frames, so this is half a frame.
    /// let half = ReadPosition::new(1 << 31);
    /// assert_eq!(line.read(half, InterpolationMode::Linear), 2.5);
    /// // The nearest read rounds a half to the older value.
    /// assert_eq!(line.read(half, InterpolationMode::Nearest), 2.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn read(&self, delay: ReadPosition, mode: InterpolationMode) -> F {
        self.read_in::<true>(delay, mode)
    }

    /// [`read`](Self::read) through [`tap_in`](Self::tap_in).
    #[inline]
    pub(crate) fn read_in<const MARKED: bool>(
        &self,
        delay: ReadPosition,
        mode: InterpolationMode,
    ) -> F {
        let delay = delay.min(self.end);
        match mode {
            InterpolationMode::Nearest => {
                self.tap_in::<MARKED>(delay.saturating_add(HALF, Samples::new(1)).frames().get())
            }
            InterpolationMode::Linear => {
                let whole = delay.frames().get();
                let a = self.tap_in::<MARKED>(whole);
                let fraction = F::from_fraction_bits(delay.fraction_bits());
                if fraction == F::ZERO {
                    return a;
                }
                lerp(a, self.tap_in::<MARKED>(whole + 1), fraction)
            }
            InterpolationMode::CubicHermite => {
                let whole = delay.frames().get();
                let y1 = self.tap_in::<MARKED>(whole);
                let fraction = F::from_fraction_bits(delay.fraction_bits());
                if fraction == F::ZERO {
                    return y1;
                }
                let y0 = self.tap_in::<MARKED>(whole.saturating_sub(1));
                cubic_hermite(
                    y0,
                    y1,
                    self.tap_in::<MARKED>(whole + 1),
                    self.tap_in::<MARKED>(whole + 2),
                    fraction,
                )
            }
            InterpolationMode::Lagrange(order) => {
                let whole = delay.frames().get();
                let fraction = F::from_fraction_bits(delay.fraction_bits());
                if fraction == F::ZERO {
                    return self.tap_in::<MARKED>(whole);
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
                    1 => self.lagrange_read::<2, MARKED>(first, x),
                    2 => self.lagrange_read::<3, MARKED>(first, x),
                    3 => self.lagrange_read::<4, MARKED>(first, x),
                    4 => self.lagrange_read::<5, MARKED>(first, x),
                    5 => self.lagrange_read::<6, MARKED>(first, x),
                    6 => self.lagrange_read::<7, MARKED>(first, x),
                    _ => self.lagrange_read::<8, MARKED>(first, x),
                }
            }
        }
    }

    /// The Lagrange polynomial through the `M` frames from `first` back, read at `x` frames from
    /// the first.
    #[inline]
    fn lagrange_read<const M: usize, const MARKED: bool>(&self, first: usize, x: F) -> F {
        let weights = lagrange::<F, M>(x);
        let mut sum = F::ZERO;
        for (k, weight) in weights.into_iter().enumerate() {
            sum += weight * self.tap_in::<MARKED>(first + k);
        }
        sum
    }

    /// The frame a read of the whole capacity gives, with no look at the mark: for a line that
    /// holds nothing forgotten.
    #[inline]
    pub(crate) fn oldest_unmarked(&self) -> F {
        debug_assert!(self.cursor_offset >= self.buffer.len(), "the line is whole");
        let len = self.buffer.len();
        let i = self.write + len - 1 - self.capacity.get();
        self.buffer[if i >= len { i - len } else { i }]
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
        self.read_whole_in::<true>(delay)
    }

    /// [`read_whole`](Self::read_whole) through [`tap_in`](Self::tap_in).
    #[inline]
    pub(crate) fn read_whole_in<const MARKED: bool>(&self, delay: Samples) -> F {
        self.tap_in::<MARKED>(delay.get().min(self.capacity.get()))
    }

    /// Returns `N` consecutive values, oldest first, the newest of them `back` frames back.
    ///
    /// Element `k` is [`read_whole(back + N - 1 - k)`](Self::read_whole).
    ///
    /// It is faster than `N` separate reads: within the capacity it is one or two memory copies,
    /// and the compiler can vectorize what you do with the result.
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
        if oldest > self.capacity.get() || oldest >= self.since_forget() {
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
    /// Use it to build your own loop, for example with a filter inside. Call it before this frame's
    /// [`push`](Self::push). [`tick`](Self::tick) does the whole step for a plain loop.
    ///
    /// It reads at `delay - 1`, because the push that follows moves everything one frame back. A
    /// `delay` under one frame reads the value pushed last, and one past the capacity is the
    /// capacity.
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
        self.loop_tap_in::<true>(delay, mode)
    }

    /// [`loop_tap`](Self::loop_tap) through [`tap_in`](Self::tap_in).
    #[inline]
    pub(crate) fn loop_tap_in<const MARKED: bool>(
        &self,
        delay: ReadPosition,
        mode: InterpolationMode,
    ) -> F {
        self.read_in::<MARKED>(delay.min(self.end).saturating_sub(Samples::new(1)), mode)
    }

    /// Runs one frame of a feedback echo and returns the output.
    ///
    /// It pushes `x` plus `feedback` times the value from one loop ago, then reads `delay` frames
    /// back. The output does not contain `x` itself, unless `delay` is under one frame.
    ///
    /// With a whole delay `D`, one click comes out as `feedback^k` at frame `(k + 1) * D`. A line
    /// of capacity `D` is enough for this, and a longer `delay` is treated as the capacity.
    ///
    /// With a cubic read or a Lagrange order of 2 or more, a fast-moving `delay` at high `feedback`
    /// can grow without limit. Use [`FeedbackLine`](crate::FeedbackLine) for a swept delay.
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
    /// It stays `false` after the bad value has moved out of reach. A feedback loop would repeat
    /// such a value for ever, so check after each block and [`reset`](Self::reset). A line that
    /// does not feed back need not be reset.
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
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::DelayLine;
    /// use tutti_units::Samples;
    ///
    /// let mut line = DelayLine::<f32>::new(Samples::new(2));
    /// line.push(1.0);
    /// line.reset();
    /// assert_eq!(line.read_whole(Samples::new(0)), 0.0);
    /// assert!(line.is_at_rest());
    /// ```
    pub fn reset(&mut self) {
        self.buffer.fill(F::ZERO);
        self.write = 0;
        self.pushed = F::ZERO;
        self.silent = self.buffer.len();
        self.set_since_forget(self.buffer.len());
    }

    /// Forgets everything in the line, in a few steps whatever its length.
    ///
    /// Every read then gives 0 until something else goes in, as after [`reset`](Self::reset), and
    /// the line [is at rest](Self::is_at_rest). No part of the buffer is written, so the audio
    /// thread can call it for a line of seconds. It forgets any NaN or infinity seen too. An
    /// [`add`](Self::add) afterwards may write the zeros that this leaves out.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::DelayLine;
    /// use tutti_units::Samples;
    ///
    /// let mut line = DelayLine::<f32>::new(Samples::new(96_000));
    /// line.push(1.0);
    /// line.forget();
    /// assert!(line.is_at_rest());
    /// line.push(0.5);
    /// assert_eq!(line.read_whole(Samples::new(0)), 0.5);
    /// assert_eq!(line.read_whole(Samples::new(1)), 0.0);
    /// ```
    pub fn forget(&mut self) {
        self.pushed = F::ZERO;
        self.silent = self.buffer.len();
        self.set_since_forget(0);
    }

    /// Returns `true` once every frame a read reaches was pushed after the last
    /// [`forget`](Self::forget). The mark is then put where [`push_whole`](Self::push_whole) may
    /// leave it: a line that was never forgotten is there already.
    pub(crate) fn settle(&mut self) -> bool {
        let whole = self.since_forget() >= self.buffer.len();
        if whole {
            // Added to the cursor, wherever it is, this is more than any read reaches.
            self.cursor_offset = self.buffer.len();
        }
        whole
    }

    /// The frames pushed since the last [`forget`](Self::forget), or more than any read reaches.
    /// A read of anything older gives 0: its value is left in the buffer.
    #[inline]
    fn since_forget(&self) -> usize {
        self.write.wrapping_add(self.cursor_offset)
    }

    #[inline]
    fn set_since_forget(&mut self, frames: usize) {
        self.cursor_offset = frames.min(self.buffer.len()).wrapping_sub(self.write);
    }

    /// Returns `true` if every value in the line is exactly 0.
    ///
    /// Reads then give exactly 0 until something else goes in, so you can skip silent input. The
    /// check is one comparison, not a search.
    ///
    /// A new, [reset](Self::reset) or [forgotten](Self::forget) line is at rest. So is one that was
    /// pushed zeros over its whole buffer. Values quieter than [`negligible`] are pushed as 0, so a
    /// fading loop gets there.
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
