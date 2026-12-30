use alloc::boxed::Box;
use alloc::vec;
use core::array::from_fn;
use core::cell::Cell;
use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_processor::StatefulProcessor;
use tutti_units::{Db, Latency, Samples, Tail};

use crate::Section;
use crate::carried::Carried;
use crate::groups::{Group, in_groups};

/// Runs a filter over blocks of audio, and glides smoothly when you change its design.
///
/// You give it a design (a [`Section`], such as a [`SecondOrder`](crate::SecondOrder)) and a number
/// of channels. It keeps the state of each channel for you.
///
/// # Examples
///
/// A low-pass over one channel:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_section::{FirstOrder, Filter};
/// use tutti_units::{Hz, SampleRate, Samples};
///
/// let lowpass = FirstOrder::<f32>::lowpass(Hz::new(1_000.0), SampleRate::HZ_48000)?;
/// let mut filter = Filter::new(ChannelCount::MONO, lowpass, Samples::new(16));
///
/// let input = [1.0f32; 64];
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO)?,
///     PlanesMut::new(&mut output, ChannelCount::MONO)?,
/// )?;
/// filter.process(&mut block)?;
/// // A constant passes a low-pass.
/// assert!((output[63] - 1.0).abs() < 1e-3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Changing the design while playing
///
/// [`retarget`](Self::retarget) moves the coefficients to a new design over `steps` samples, the
/// number given to [`new`](Self::new). Do not smooth them a second time yourself.
///
/// The output does not depend on how the audio is cut into blocks.
///
/// # Moving coefficients
///
/// A design that holds still is stable. Coefficients that move every few samples need not be, even
/// if each set alone is.
///
/// A [`FirstOrder`](crate::FirstOrder) or [`SecondOrder`](crate::SecondOrder) retargeted quickly
/// can grow without limit. For a moving or high-`Q` filter, use
/// [`SvfCoefficients`](crate::SvfCoefficients), or [`TptFirstOrder`](crate::TptFirstOrder) for a
/// gentle slope.
///
/// A sudden jump can also be far louder than either design. The new coefficients read a state the
/// old ones built. Jumps repeated against the signal can raise the peak hundreds of times over.
///
/// While the coefficients hold still, the output is at most the input's peak times the sum of
/// `|h|`, the response to a click. For a sharp resonance that sum is about `4 Q / pi`.
///
/// # Bad input
///
/// A NaN or an infinity in the input gets into the state. Such a channel is reset after the block,
/// and the next block starts from silence. The rest of the bad block may not be finite.
///
/// # Memory
///
/// [`new`](Self::new) allocates. Processing does not.
///
/// # Tiny numbers
///
/// Run it with flush-to-zero on, for instance inside `flush_denormals::with_no_denormals`. Without
/// it an `f32` filter fed silence may never reach zero, and tiny numbers are slow on many
/// processors.
#[derive(Clone, Debug)]
pub struct Filter<S: Section> {
    width: ChannelCount,
    coefficients: Ramp<S>,
    states: Box<[S::State]>,
    /// The floor and the answer of the last [`tail`](Self::tail), for the target it is still aimed
    /// at.
    tail: Cell<Option<(Db, Tail)>>,
    carried: Carried,
}

impl<S: Section> Filter<S> {
    /// Creates a filter for `width` channels with the design `initial`, starting from silence.
    ///
    /// A later [`retarget`](Self::retarget) takes `steps` samples to arrive.
    ///
    /// This allocates, so call it during setup and not in an audio callback.
    ///
    /// See [`Filter`] for an example.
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

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Glides to the design `to`, keeping the state.
    ///
    /// Each coefficient moves in a straight line over `steps` samples. The design already aimed at
    /// changes nothing, so you can send it every block. A design with a coefficient that is not
    /// finite is ignored. It does not allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_section::{Filter, FirstOrder};
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let low = FirstOrder::<f64>::lowpass(Hz::new(100.0), rate)?;
    /// let high = FirstOrder::<f64>::lowpass(Hz::new(5_000.0), rate)?;
    /// let mut filter = Filter::new(ChannelCount::MONO, low, Samples::new(16));
    /// filter.retarget(high);
    /// assert_eq!(filter.target(), high);
    /// // A coefficient that is not a number is ignored.
    /// filter.retarget(FirstOrder { b0: f64::NAN, ..high });
    /// assert_eq!(filter.target(), high);
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    pub fn retarget(&mut self, to: S) {
        if to != self.coefficients.target() {
            self.tail.set(None);
            self.carried.change();
        }
        self.coefficients.retarget(to);
    }

    /// Skips any glide and takes the target design at once.
    ///
    /// A new filter already starts at its initial design.
    ///
    /// See [`tail`](Self::tail) for an example.
    pub fn jump_to_target(&mut self) {
        self.coefficients.jump_to_target();
    }

    /// Returns every channel to silence. The design is kept, and a glide ends at it.
    pub fn reset(&mut self) {
        self.states.fill(S::State::default());
        self.carried.forget();
        self.coefficients.jump_to_target();
    }

    /// Moves any glide on by `frames` samples without processing audio.
    ///
    /// A node that skips a silent filter calls this for the samples it skipped, once the ringing
    /// has died away. It empties the states, so that nothing heard before sounds again, and after
    /// a [`reset`](Self::reset) it matches processing that much silence. On a filter that is still
    /// ringing, what is left is lost.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_section::{Filter, FirstOrder};
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let low = FirstOrder::<f64>::lowpass(Hz::new(100.0), rate)?;
    /// let high = FirstOrder::<f64>::lowpass(Hz::new(5_000.0), rate)?;
    /// let mut filter = Filter::new(ChannelCount::MONO, low, Samples::new(16));
    /// filter.retarget(high);
    /// filter.advance(Samples::new(15));
    /// assert!(filter.is_ramping());
    /// filter.advance(Samples::new(1));
    /// assert!(!filter.is_ramping());
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        self.coefficients.advance(frames);
        self.states.fill(S::State::default());
        self.carried.forget();
    }

    /// Returns `true` while a glide is under way.
    ///
    /// See [`advance`](Self::advance) for an example.
    #[must_use]
    pub fn is_ramping(&self) -> bool {
        self.coefficients.is_moving()
    }

    /// Returns `true` if silent input would give silent output and change nothing.
    ///
    /// That is: no glide is under way and every channel's state is zero. You can skip such a filter
    /// while its input is silent.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, PlanesMut};
    /// use tutti_dsp_section::{Filter, FirstOrder};
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let lowpass = FirstOrder::<f32>::lowpass(Hz::new(1_000.0), SampleRate::HZ_48000)?;
    /// let mut filter = Filter::new(ChannelCount::MONO, lowpass, Samples::new(16));
    /// assert!(filter.is_at_rest());
    /// filter.process_in_place(&mut PlanesMut::mono(&mut [1.0]))?;
    /// // The filter now remembers that sample.
    /// assert!(!filter.is_at_rest());
    /// filter.reset();
    /// assert!(filter.is_at_rest());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Returns the design the filter is moving to.
    #[must_use]
    pub fn target(&self) -> S {
        self.coefficients.target()
    }

    /// Returns the delay the filter adds: none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    // A section's tail costs 100 to 300 ns in release and a `Cascade` about 1.3 us a section, so
    // the last answer is kept until the target or the floor changes.
    /// Returns how long the filter keeps sounding after its input stops.
    ///
    /// The result is the number of samples after which the output stays under `floor` of the
    /// input's peak. A deeper `floor`, such as -120 dB, gives a longer one.
    ///
    /// While a glide is under way it is [`Tail::Unknown`], because no bound is known for moving
    /// coefficients. After the glide it is that of the new design.
    ///
    /// To ask about a design without changing the filter, use [`tail_at`](Self::tail_at). It does
    /// not allocate, and the last answer is kept, so you can ask every block.
    ///
    /// # Ringing left from an earlier design
    ///
    /// A state built by a sharper design can ring on after a change to a milder one. So after a
    /// [`retarget`](Self::retarget) or [`process_choosing`](Self::process_choosing), the result
    /// also covers that leftover ring.
    ///
    /// This lasts until every state is zero or [`reset`](Self::reset). It refers to `floor` of the
    /// largest input since the states were last zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_section::{Filter, FirstOrder, Section};
    /// use tutti_units::{Db, Hz, SampleRate, Samples, Tail};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let low = FirstOrder::<f64>::lowpass(Hz::new(50.0), rate)?;
    /// let high = FirstOrder::<f64>::lowpass(Hz::new(5_000.0), rate)?;
    /// let mut filter = Filter::new(ChannelCount::MONO, high, Samples::new(16));
    /// let floor = Db::new(-60.0);
    ///
    /// filter.retarget(low);
    /// // Gliding: not known yet.
    /// assert_eq!(filter.tail(floor), Tail::Unknown);
    /// filter.jump_to_target();
    /// assert_eq!(filter.tail(floor), low.tail(floor));
    /// // A deeper floor takes longer to reach.
    /// assert_ne!(filter.tail(Db::new(-120.0)), low.tail(floor));
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.coefficients.is_moving() {
            return Tail::Unknown;
        }
        self.tail_at_target(floor)
    }

    /// Returns the tail the filter would have once it had taken `design`, without changing it.
    ///
    /// It counts what the present states would still give through `design`, as [`tail`](Self::tail)
    /// does. For any design but the current target it is worked out anew on every call. It does not
    /// allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_section::{Filter, FirstOrder};
    /// use tutti_units::{Db, Hz, SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let low = FirstOrder::<f64>::lowpass(Hz::new(50.0), rate)?;
    /// let high = FirstOrder::<f64>::lowpass(Hz::new(5_000.0), rate)?;
    /// let mut filter = Filter::new(ChannelCount::MONO, high, Samples::new(16));
    /// let floor = Db::new(-60.0);
    /// let asked = filter.tail_at(&low, floor);
    /// filter.retarget(low);
    /// filter.jump_to_target();
    /// assert_eq!(filter.tail(floor), asked);
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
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
    /// Filters one block: each input channel into the same output channel.
    ///
    /// To filter part of a block, pass `block.slice_mut(start..end)`. It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the input or output is not the filter's width. Nothing is
    /// processed then.
    ///
    /// See [`Filter`] for an example.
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

    /// As [`process`](Self::process), with the coefficients of each sample chosen by `choose`.
    ///
    /// `choose` is called once per sample, in order, with the sample's index and the coefficients
    /// the glide would use. Returning those unchanged is `process`.
    /// [`ModulatedSvf`](crate::ModulatedSvf) is built on this. It does not allocate.
    ///
    /// # Errors
    ///
    /// As for [`process`](Self::process). `choose` is not called then.
    ///
    /// # Examples
    ///
    /// Muting every other sample by choosing a design of gain 0:
    ///
    /// ```
    /// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_section::{Filter, FirstOrder};
    /// use tutti_units::Samples;
    ///
    /// let mute = FirstOrder { b0: 0.0, b1: 0.0, a1: 0.0 };
    /// let mut filter = Filter::new(ChannelCount::MONO, FirstOrder::<f32>::IDENTITY, Samples::new(16));
    /// let (input, mut output) = ([1.0f32; 4], [0.0f32; 4]);
    /// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output))?;
    /// filter.process_choosing(&mut block, |i, ramped| if i % 2 == 0 { ramped } else { mute })?;
    /// assert_eq!(output, [1.0, 0.0, 1.0, 0.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Filters a buffer in place, with the same result as [`process`](Self::process).
    ///
    /// To filter part of a buffer, pass `planes.slice_mut(start..end)`. It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Output`] if the buffer is not the filter's width. Nothing is
    /// processed then.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, PlanesMut};
    /// use tutti_dsp_section::{Filter, FirstOrder};
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let lowpass = FirstOrder::<f32>::lowpass(Hz::new(1_000.0), SampleRate::HZ_48000)?;
    /// let mut filter = Filter::new(ChannelCount::MONO, lowpass, Samples::new(16));
    /// let mut buffer = [1.0f32; 64];
    /// filter.process_in_place(&mut PlanesMut::new(&mut buffer, ChannelCount::MONO)?)?;
    /// assert!((buffer[63] - 1.0).abs() < 1e-3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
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

impl<S> StatefulProcessor for Filter<S>
where
    S: Section + Send,
    S::Sample: Send,
    S::State: Send,
{
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        Self::is_ramping(self)
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        Self::is_at_rest(self)
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
