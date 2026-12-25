use alloc::boxed::Box;
use alloc::vec;
use core::array::from_fn;
use core::cell::Cell;
use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_interpolation::Ramp;
use tutti_units::{Db, Latency, Samples, Tail};

use crate::Section;
use crate::carried::Carried;
use crate::groups::{Group, in_groups};

/// Applies a [`Section`] to every channel of a block, with smooth changes of its coefficients.
///
/// One set of coefficients, one state per channel, and the [`Ramp`] that carries the coefficients
/// from one design to the next. The filter owns the ramp, so the caller must not smooth the same
/// coefficients a second time. [`retarget`] aims the coefficients at a new design; they reach it
/// in the `steps` the filter was built with and move the same way however the stream is cut into
/// blocks, because step `k` of `n` is read in closed form from the two ends.
///
/// Everything is allocated in [`new`](Self::new); [`process`](Self::process) allocates nothing.
/// A buffer that is both input and output goes through [`process_in_place`](Self::process_in_place);
/// a part of a block goes through `block.slice_mut(range)` into either.
/// A channel whose state is not finite after a block (a NaN or an infinity in its input reached
/// the recursion) is reset after that block: the block that wrote it is passed on, so every frame
/// from the first bad one to the end of that block can be not finite, and the next block starts
/// from the zero state.
///
/// [`retarget`]: Self::retarget
///
/// # Examples
///
/// A first-order lowpass over one channel:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_section::{FirstOrder, Filter};
/// use tutti_units::{Hz, SampleRate, Samples};
///
/// let rate = SampleRate::HZ_48000;
/// let lowpass = FirstOrder::<f32>::lowpass(Hz::new(1_000.0), rate).unwrap();
/// let mut filter = Filter::new(ChannelCount::MONO, lowpass, Samples::new(16));
///
/// let input = [1.0f32; 64];
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// filter.process(&mut block).unwrap();
/// // A step through a lowpass converges to its DC gain, 1.
/// assert!((output[63] - 1.0).abs() < 1e-3);
/// ```
///
/// # Numerical behaviour
///
/// A coefficient set that moves every few frames is not stable because each frozen set is: a
/// direct-form section ([`FirstOrder`](crate::FirstOrder), [`SecondOrder`](crate::SecondOrder))
/// can diverge under a fast retarget, so a modulated or high-`Q` filter runs
/// [`SvfCoefficients`](crate::SvfCoefficients).
///
/// An `f32` section left without flush-to-zero ends in a subnormal limit cycle, and subnormal
/// arithmetic is slow on many CPUs. The filter relies on the caller's flush-to-zero (the
/// `flush_denormals` crate's `with_no_denormals`, in a real-time audio callback) to keep it fast,
/// and under it the ring of every section ends at exactly 0 (see the crate documentation).
/// A low cutoff at a high rate wants `f64` or an SVF, as the crate documentation says.
#[derive(Clone, Debug)]
pub struct Filter<S: Section> {
    width: ChannelCount,
    coefficients: Ramp<S>,
    states: Box<[S::State]>,
    /// The floor and the answer of the last [`tail`](Self::tail), for the target it is still aimed at.
    tail: Cell<Option<(Db, Tail)>>,
    carried: Carried,
}

impl<S: Section> Filter<S> {
    /// Creates a filter for `width` channels with the coefficients of `initial` and a zero state:
    /// the filter has seen only zeros. A later [`retarget`](Self::retarget) takes `steps` frames
    /// to reach its design.
    ///
    /// # Real-time
    ///
    /// Allocates the states. Call it during setup, not from a real-time audio callback.
    #[must_use]
    pub fn new(width: ChannelCount, initial: S, steps: Samples) -> Self {
        Self {
            width,
            coefficients: Ramp::new(initial).with_steps(steps),
            states: vec![S::State::default(); width.count()].into_boxed_slice(),
            tail: Cell::new(None),
            carried: Carried::default(),
        }
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Moves the filter smoothly to the design `to`: the coefficients change in a straight line
    /// over the filter's `steps` frames, and the state is kept. A `to` that is already the target
    /// leaves the ramp as it is, so a design sent again every block does not stretch it, and a
    /// `to` whose coefficients are not finite is ignored. Allocates nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_section::{Filter, FirstOrder};
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let low = FirstOrder::<f64>::lowpass(Hz::new(100.0), rate).unwrap();
    /// let high = FirstOrder::<f64>::lowpass(Hz::new(5_000.0), rate).unwrap();
    /// let mut filter = Filter::new(ChannelCount::MONO, low, Samples::new(16));
    /// filter.retarget(high);
    /// assert_eq!(filter.target(), high);
    /// // A coefficient that is not a number leaves the target as it was.
    /// filter.retarget(FirstOrder { b0: f64::NAN, ..high });
    /// assert_eq!(filter.target(), high);
    /// ```
    pub fn retarget(&mut self, to: S) {
        if to != self.coefficients.target() {
            self.tail.set(None);
            self.carried.change();
        }
        self.coefficients.retarget(to);
    }

    /// Moves the coefficients to the target design at once, skipping the ramp. Call it after
    /// building a filter whose first design should apply from the first frame.
    pub fn jump_to_target(&mut self) {
        self.coefficients.jump_to_target();
    }

    /// Returns every channel to the zero state, as if the input had always been silent. The
    /// coefficients keep their target.
    pub fn reset(&mut self) {
        self.states.fill(S::State::default());
        self.carried.forget();
    }

    /// Moves the ramp on by `frames` frames, as processing that many does, without touching the
    /// states, in constant time. Where every state is the zero state, silence leaves it so, and
    /// this is a run of `frames` frames of silence, bit for bit: a node that skips a filter it has
    /// [reset](Self::reset) calls it with the frames it skipped, and a ramp in flight is where the
    /// run leaves it. A filter still ringing is not moved on by this.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_section::{Filter, FirstOrder};
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let low = FirstOrder::<f64>::lowpass(Hz::new(100.0), rate).unwrap();
    /// let high = FirstOrder::<f64>::lowpass(Hz::new(5_000.0), rate).unwrap();
    /// let mut filter = Filter::new(ChannelCount::MONO, low, Samples::new(16));
    /// filter.retarget(high);
    /// filter.advance(Samples::new(15));
    /// assert!(filter.is_ramping());
    /// filter.advance(Samples::new(1));
    /// assert!(!filter.is_ramping());
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        self.coefficients.advance(frames);
    }

    /// Whether the coefficients are still moving to the [`target`](Self::target).
    #[must_use]
    pub fn is_ramping(&self) -> bool {
        self.coefficients.is_moving()
    }

    /// Whether the filter has come to rest: no ramp is in flight and every state is the zero
    /// state, so silent input gives silence out and leaves the filter as it is.
    #[must_use]
    pub fn is_at_rest(&self) -> bool
    where
        S::State: PartialEq,
    {
        !self.is_ramping()
            && self
                .states
                .iter()
                .all(|state| *state == S::State::default())
    }

    /// The state of each channel.
    pub(crate) fn states(&self) -> &[S::State] {
        &self.states
    }

    /// The design the coefficients are moving to.
    #[must_use]
    pub fn target(&self) -> S {
        self.coefficients.target()
    }

    /// The processing latency: none, a section answers from its first frame.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the filter rings after its input stops: the frame past which the output stays under
    /// `floor` of the input's peak for every input of that peak, for the design it is aimed at: the
    /// [`Section::tail`] of [`target`](Self::target). A deeper `floor` (`Db::new(-120.0)`) rings longer.
    ///
    /// While the coefficients are moving to the target the answer is [`Tail::Unknown`]: a section
    /// whose coefficients change from frame to frame is a different system at each frame, and the
    /// bound of a frozen design does not cover the response between two of them. Once the ramp
    /// has arrived it is the target's figure.
    ///
    /// States made by other coefficients, a resonance left in them when the design is made milder,
    /// can ring past the target's figure. After the coefficients have changed, by a
    /// [`retarget`](Self::retarget) or by [`process_choosing`](Self::process_choosing), and until
    /// every state is 0 or [`reset`](Self::reset), the figure is the longer of the target's and of
    /// what is left of [`Section::state_tail`] of the states, both at half the floor, so that what
    /// the states give and what later input adds stay under the floor together. It is for output
    /// under `floor` of the largest input since the states were last 0. The figure from the states is
    /// worked out at the first ask after a change and counted down as frames run.
    ///
    /// To learn the tail a design would have, without retargeting, ask the design:
    /// `design.tail(floor)`. Allocates nothing. A section's tail costs 100 to 300 nanoseconds in
    /// release and a [`Cascade`](crate::Cascade) of them about 1.3 microseconds a section, so the filter
    /// keeps the last answer until the target or the floor changes: asking once a block is a comparison.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_section::{Filter, FirstOrder, Section};
    /// use tutti_units::{Db, Hz, SampleRate, Samples, Tail};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let low = FirstOrder::<f64>::lowpass(Hz::new(50.0), rate).unwrap();
    /// let high = FirstOrder::<f64>::lowpass(Hz::new(5_000.0), rate).unwrap();
    /// let mut filter = Filter::new(ChannelCount::MONO, high, Samples::new(16));
    /// let floor = Db::new(-60.0);
    /// let asked = low.tail(floor);
    /// filter.retarget(low);
    /// // The coefficients are moving: the answer is not known yet.
    /// assert_eq!(filter.tail(floor), Tail::Unknown);
    /// filter.jump_to_target();
    /// assert_eq!(filter.tail(floor), asked);
    /// // A deeper floor rings longer.
    /// assert_ne!(filter.tail(Db::new(-120.0)), asked);
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.coefficients.is_moving() {
            return Tail::Unknown;
        }
        self.tail_at_target(floor)
    }

    /// Returns the tail [`tail`](Self::tail) reports once the filter has taken `design` and the
    /// coefficients have arrived, without changing the filter: `design`'s own figure, or, over
    /// states that are not 0 and were made by other coefficients, the longer of that and of what
    /// the states give through `design`, as [`tail`](Self::tail) counts them.
    ///
    /// Allocates nothing. For the design the filter is aimed at it costs what [`tail`](Self::tail)
    /// does; any other design is worked out on every call, the states and all.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_section::{Filter, FirstOrder};
    /// use tutti_units::{Db, Hz, SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let low = FirstOrder::<f64>::lowpass(Hz::new(50.0), rate).unwrap();
    /// let high = FirstOrder::<f64>::lowpass(Hz::new(5_000.0), rate).unwrap();
    /// let mut filter = Filter::new(ChannelCount::MONO, high, Samples::new(16));
    /// let floor = Db::new(-60.0);
    /// let asked = filter.tail_at(&low, floor);
    /// filter.retarget(low);
    /// filter.jump_to_target();
    /// assert_eq!(filter.tail(floor), asked);
    /// ```
    #[must_use]
    pub fn tail_at(&self, design: &S, floor: Db) -> Tail {
        if *design == self.target() {
            return self.tail_at_target(floor);
        }
        let mut carried = self.carried.clone();
        if !all_at_rest::<S>(&self.states) {
            carried.change();
        }
        carried.tail(
            floor,
            |floor| design.tail(floor),
            |level| self.states_tail(design, level),
        )
    }

    /// The figure for the design aimed at, as if it had arrived.
    fn tail_at_target(&self, floor: Db) -> Tail {
        let design = |floor| match self.tail.get() {
            Some((asked, tail)) if asked == floor => tail,
            _ => {
                let tail = self.target().tail(floor);
                self.tail.set(Some((floor, tail)));
                tail
            }
        };
        self.carried.tail(floor, design, |level| {
            self.states_tail(&self.target(), level)
        })
    }

    /// The frames the states as they are take to come under `level` through `design` with no
    /// further input.
    fn states_tail(&self, design: &S, level: f64) -> Tail {
        self.states.iter().fold(Tail::None, |tail, state| {
            tail.max(design.state_tail(state, level))
        })
    }
}

impl<S: Section> Filter<S> {
    /// Filters one block: channel `c` of the input goes through the section into channel `c` of the
    /// output. While a retarget is in progress the coefficients advance one step per frame, so the
    /// output does not depend on how the stream is cut into blocks. Allocates nothing.
    ///
    /// Part of a block is filtered by narrowing it first: a filter retargeted every 16 frames runs
    /// `process` over `block.slice_mut(start..end)` for each 16-frame range, and the frames outside
    /// the range are left alone. A buffer that is both input and output goes through
    /// [`process_in_place`](Self::process_in_place), which takes no second buffer.
    ///
    /// See the example on [`Filter`].
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the filter's width. Nothing is
    /// processed then.
    pub fn process<A: Float>(&mut self, block: &mut Block<'_, A>) -> Result<(), BlockMismatch>
    where
        S::Sample: From<A>,
    {
        let width = self.width();
        block.check_channels(width, width)?;
        let (input, mut output) = block.split();
        copy(input, &mut output);
        self.process_in_place(&mut output)
    }

    /// [`process`](Self::process) with the coefficients of each frame chosen by `choose`, which is
    /// called once for every frame, in order, with the frame and the ramped coefficients of it.
    /// Returning the ramped set at every frame is `process`, bit for bit. A runner that designs
    /// some of its frames itself, as [`ModulatedSvf`](crate::ModulatedSvf) does, returns its own
    /// design for those. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] as [`process`](Self::process). `choose` is not called then.
    pub fn process_choosing<A: Float>(
        &mut self,
        block: &mut Block<'_, A>,
        mut choose: impl FnMut(usize, S) -> S,
    ) -> Result<(), BlockMismatch>
    where
        S::Sample: From<A>,
    {
        let width = self.width();
        block.check_channels(width, width)?;
        let frames = block.frames();
        let n = frames.get();
        let (input, mut output) = block.split();
        self.carried.block(all_at_rest::<S>(&self.states), frames);
        for c in 0..self.states.len() {
            self.carried.input(input.plane(c));
        }
        copy(input, &mut output);
        let ramp = self.coefficients.block(frames);
        let target = ramp.target();
        let mut departed = false;
        let mut chunk = [target; CHUNK];
        for start in (0..n).step_by(CHUNK) {
            let end = n.min(start + CHUNK);
            let chunk = &mut chunk[..end - start];
            for (i, coefficients) in (start..).zip(chunk.iter_mut()) {
                *coefficients = choose(i, ramp.value_at(i));
                departed |= *coefficients != target;
            }
            let mut chosen = Chosen::<S> {
                coefficients: chunk,
                states: &mut self.states,
            };
            in_groups(&mut output.slice_mut(start..end), &mut chosen);
        }
        if departed {
            self.carried.change();
        }
        // After the whole block, as `process` resets.
        for state in &mut self.states {
            reset_non_finite::<S>(state);
        }
        Ok(())
    }

    /// Filters a buffer in place: channel `c` goes through the section and back into channel `c`.
    /// It is [`process`](Self::process) for a port that is both input and output, with the same
    /// ramp, the same reset of a channel a NaN or an infinity reached and the same values, bit for
    /// bit, without a copy. Allocates nothing.
    ///
    /// A part of a buffer is filtered by narrowing it first: `filter.process_in_place(&mut
    /// planes.slice_mut(start..end))` leaves the frames outside the range alone, and a filter
    /// retargeted every 16 frames runs it over each 16-frame range in turn.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Output`] when the buffer is not the filter's width. Nothing is processed
    /// then.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, PlanesMut};
    /// use tutti_dsp_section::{Filter, FirstOrder};
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let lowpass = FirstOrder::<f32>::lowpass(Hz::new(1_000.0), SampleRate::HZ_48000).unwrap();
    /// let mut filter = Filter::new(ChannelCount::MONO, lowpass, Samples::new(16));
    /// let mut buffer = [1.0f32; 64];
    /// let mut planes = PlanesMut::new(&mut buffer, ChannelCount::MONO).unwrap();
    /// filter.process_in_place(&mut planes).unwrap();
    /// // A step through a lowpass converges to its DC gain, 1.
    /// assert!((buffer[63] - 1.0).abs() < 1e-3);
    /// ```
    pub fn process_in_place<A: Float>(
        &mut self,
        signal: &mut PlanesMut<'_, A>,
    ) -> Result<(), BlockMismatch>
    where
        S::Sample: From<A>,
    {
        let width = self.width();
        if signal.channels() != width {
            return Err(BlockMismatch::Output {
                expected: width,
                found: signal.channels(),
            });
        }
        self.carried
            .block(all_at_rest::<S>(&self.states), signal.frames());
        for c in 0..self.states.len() {
            self.carried.input(signal.plane_mut(c));
        }
        let ramp = self.coefficients.block(signal.frames());
        let mut ramped = Ramped {
            blended: ramp.blended().get(),
            target: ramp.target(),
            at: |i| ramp.value_at(i),
            states: &mut self.states,
        };
        in_groups(signal, &mut ramped);
        Ok(())
    }
}

/// A block of the ramp over the channels' states: the coefficients `at` each of the first
/// `blended` frames, then `target`, and the reset of a channel that is no longer finite.
struct Ramped<'a, S: Section, F> {
    blended: usize,
    target: S,
    at: F,
    states: &'a mut [S::State],
}

impl<A: Float, S: Section, F: Fn(usize) -> S> Group<A> for Ramped<'_, S, F>
where
    S::Sample: From<A>,
{
    #[inline]
    fn group<const N: usize>(&mut self, first: usize, mut planes: [&mut [A]; N]) {
        let mut states: [S::State; N] = from_fn(|l| self.states[first + l]);
        let frames = planes[0].len();
        let blended = self.blended.min(frames);
        for i in 0..blended {
            let coefficients = (self.at)(i);
            for (plane, state) in planes.iter_mut().zip(&mut states) {
                plane[i] = tick_in_place(&coefficients, state, plane[i]);
            }
        }
        let target = self.target;
        for i in blended..frames {
            for (plane, state) in planes.iter_mut().zip(&mut states) {
                plane[i] = tick_in_place(&target, state, plane[i]);
            }
        }
        for state in &mut states {
            reset_non_finite::<S>(state);
        }
        self.states[first..first + N].copy_from_slice(&states);
    }
}

/// Frames with the coefficients chosen for each, over the channels' states.
struct Chosen<'a, S: Section> {
    coefficients: &'a [S],
    states: &'a mut [S::State],
}

impl<A: Float, S: Section> Group<A> for Chosen<'_, S>
where
    S::Sample: From<A>,
{
    #[inline]
    fn group<const N: usize>(&mut self, first: usize, mut planes: [&mut [A]; N]) {
        let mut states: [S::State; N] = from_fn(|l| self.states[first + l]);
        for (i, coefficients) in self.coefficients.iter().enumerate() {
            for (plane, state) in planes.iter_mut().zip(&mut states) {
                plane[i] = tick_in_place(coefficients, state, plane[i]);
            }
        }
        self.states[first..first + N].copy_from_slice(&states);
    }
}

/// One sample of audio of `A` through `section`.
#[inline]
fn tick_in_place<A: Float, S: Section>(section: &S, state: &mut S::State, x: A) -> A
where
    S::Sample: From<A>,
{
    A::from_f64(section.tick_for::<A>(state, S::Sample::from(x)).into())
}

/// Each plane of `input` into the plane of `output` of the same channel.
pub(crate) fn copy<A: Float>(input: Planes<'_, A>, output: &mut PlanesMut<'_, A>) {
    for (from, to) in input.iter().zip(output.iter_mut()) {
        to.copy_from_slice(from);
    }
}

/// The frames whose coefficients [`Filter::process_choosing`] asks for before the channels take
/// them.
const CHUNK: usize = 64;

/// Whether every state is all 0, so it carries nothing.
pub(crate) fn all_at_rest<S: Section>(states: &[S::State]) -> bool {
    states.iter().all(|state| *state == S::State::default())
}

/// The zero state in place of one a NaN or an infinity has reached.
#[inline]
fn reset_non_finite<S: Section>(state: &mut S::State) {
    if !S::is_finite(state) {
        *state = S::State::default();
    }
}

#[cfg(test)]
mod tests;
