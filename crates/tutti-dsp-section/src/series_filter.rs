use alloc::boxed::Box;
use alloc::vec;
use core::cell::Cell;
use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, PlanesMut};
use tutti_units::{Db, Latency, Real, Samples, Tail};

use crate::carried::Carried;
use crate::cascade::cascade_state_tail;
use crate::filter::all_at_rest;
use crate::series::tick_through;
use crate::{DesignError, Section, Series};

/// Applies a [`Series`] to every channel of a block, with smooth changes of its sections: the
/// [`Filter`](crate::Filter) of a cascade whose count is chosen at run time.
///
/// The filter has room for the sections its first series has room for
/// ([`Series::capacity`]), and allocates it in [`new`](Self::new) with a state per section and
/// channel; nothing after that allocates. A [`retarget`](Self::retarget) reaches its design in the
/// `steps` the filter was built with, step `k` of `n` blending each section with its counterpart,
/// and a section one of the two series lacks is [`Section::IDENTITY`], so a design of more or fewer
/// sections comes in without a click. It moves the same way however the stream is cut into blocks,
/// and behaves as a `Filter` over sections of one count, bit for bit. A section past the series'
/// count keeps no state.
///
/// A channel whose state is not finite after a block is reset after that block, as a `Filter`'s is.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_section::{FirstOrder, Series, SeriesFilter};
/// use tutti_units::{Hz, SampleRate, Samples};
///
/// let lowpass = FirstOrder::<f32>::lowpass(Hz::new(1_000.0), SampleRate::HZ_48000).unwrap();
/// let mut design = Series::with_capacity(4);
/// design.push(lowpass).unwrap();
/// let mut filter = SeriesFilter::new(ChannelCount::MONO, &design, Samples::new(16));
/// // Two sections take the place of one; the room is for four.
/// design.push(lowpass).unwrap();
/// filter.retarget(&design).unwrap();
///
/// let input = [1.0f32; 64];
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// filter.process(&mut block).unwrap();
/// assert!(output[63] > 0.9);
/// ```
#[derive(Clone, Debug)]
pub struct SeriesFilter<S: Section> {
    width: ChannelCount,
    from: Series<S>,
    target: Series<S>,
    /// The steps taken of the ramp in flight, of `n`.
    k: u32,
    n: u32,
    /// The steps a [`retarget`](Self::retarget) takes.
    steps: u32,
    /// `stride` states for each channel, one per place of the room.
    states: Box<[S::State]>,
    stride: usize,
    /// The floor and the answer of the last [`tail`](Self::tail), for the target it is still aimed at.
    tail: Cell<Option<(Db, Tail)>>,
    carried: Carried,
}

impl<S: Section> SeriesFilter<S> {
    /// Creates a filter for `width` channels with the sections of `initial`, room for as many as
    /// `initial` has room for, and a zero state. A later [`retarget`](Self::retarget) takes `steps`
    /// frames to reach its design.
    ///
    /// # Real-time
    ///
    /// Allocates the sections and the states. Call it during setup, not from a real-time audio
    /// callback.
    #[must_use]
    pub fn new(width: ChannelCount, initial: &Series<S>, steps: Samples) -> Self {
        // A series of no room still has a place in the states, so that they split by channel.
        let stride = initial.capacity().max(1);
        Self {
            width,
            from: initial.clone(),
            target: initial.clone(),
            k: 0,
            n: 0,
            steps: u32::try_from(steps.get()).unwrap_or(u32::MAX),
            states: vec![S::State::default(); width.count() * stride].into_boxed_slice(),
            stride,
            tail: Cell::new(None),
            carried: Carried::default(),
        }
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// The number of sections the filter has room for.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.target.capacity()
    }

    /// Moves the filter smoothly to the design `to`, keeping the state. A `to` that is already the
    /// target leaves the ramp as it is, and a `to` whose coefficients are not finite is ignored.
    /// Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`DesignError::Sections`] when `to` has more sections than the filter has room for. The
    /// filter is left as it was.
    pub fn retarget(&mut self, to: &Series<S>) -> Result<(), DesignError> {
        if to.len() > self.capacity() {
            return Err(DesignError::Sections {
                needed: to.len(),
                room: self.capacity(),
            });
        }
        if *to == self.target {
            return Ok(());
        }
        let arrived = self.k >= self.n || self.from == self.target;
        let between = !arrived && self.k > 0;
        // The sections the current value has.
        let now_len = if arrived {
            self.target.len()
        } else if between {
            self.from.len().max(self.target.len())
        } else {
            self.from.len()
        };
        let now = |place: usize| {
            if arrived {
                self.target.place(place)
            } else if between {
                self.from
                    .place(place)
                    .lerp(&self.target.place(place), self.k, self.n)
            } else {
                self.from.place(place)
            }
        };
        let distance: f64 = (0..now_len.max(to.len()))
            .map(|place| now(place).distance(&to.place(place)))
            .sum();
        if !distance.is_finite() {
            return Ok(());
        }
        if arrived {
            self.from.assign(&self.target);
        } else if between {
            let (k, n) = (self.k, self.n);
            for (place, section) in self.from.places_mut().iter_mut().take(now_len).enumerate() {
                *section = section.lerp(&self.target.place(place), k, n);
            }
            self.from.set_len(now_len);
        }
        self.target.assign(to);
        self.k = 0;
        self.n = self.steps;
        self.tail.set(None);
        self.carried.change();
        Ok(())
    }

    /// Moves the sections to the target design at once, skipping the ramp.
    pub fn jump_to_target(&mut self) {
        self.from.assign(&self.target);
        self.k = self.n;
    }

    /// Returns every channel to the zero state. The design keeps its target.
    pub fn reset(&mut self) {
        self.states.fill(S::State::default());
        self.carried.forget();
    }

    /// Moves the ramp on by `frames` frames without touching the states, as
    /// [`Filter::advance`](crate::Filter::advance) does.
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        self.k = if self.from == self.target {
            self.n
        } else {
            let frames = u32::try_from(frames.get()).unwrap_or(u32::MAX);
            self.k.saturating_add(frames).min(self.n)
        };
    }

    /// Whether the sections are still moving to the [`target`](Self::target).
    #[must_use]
    pub fn is_ramping(&self) -> bool {
        self.k < self.n
    }

    /// Whether the filter has come to rest: no ramp is in flight and every state is zero.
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

    /// The design the sections are moving to.
    #[must_use]
    pub fn target(&self) -> &Series<S> {
        &self.target
    }

    /// The processing latency: none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the filter rings after its input stops, for the design it is aimed at
    /// ([`Series::tail`]), and [`Tail::Unknown`] while the sections are moving. The answer is kept
    /// until the target or the floor changes. Allocates nothing.
    ///
    /// After the sections have changed, the states made by the earlier ones are counted as
    /// [`Filter::tail`](crate::Filter::tail) says, through the sections after each, until every
    /// state is 0 or [`reset`](Self::reset).
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.is_ramping() {
            return Tail::Unknown;
        }
        let design = |floor| match self.tail.get() {
            Some((asked, tail)) if asked == floor => tail,
            _ => {
                let tail = self.target.tail(floor);
                self.tail.set(Some((floor, tail)));
                tail
            }
        };
        self.carried.tail(floor, design, |level| {
            let sections = self.target.as_slice();
            self.states
                .chunks_exact(self.stride)
                .fold(Tail::None, |tail, states| {
                    tail.max(match sections {
                        [only] => only.state_tail(&states[0], level),
                        _ => cascade_state_tail(sections, states, level),
                    })
                })
        })
    }

    /// Takes the next `frames` frames of the ramp: the step before them and how many of them are
    /// still blending.
    fn take(&mut self, frames: Samples) -> (u32, usize) {
        let k = self.k;
        let blended = if self.from == self.target {
            0
        } else {
            let left = self.n.saturating_sub(k).saturating_sub(1);
            usize::try_from(left).map_or(frames.get(), |left| left.min(frames.get()))
        };
        self.advance(frames);
        (k, blended)
    }
}

/// One channel's part of a block: `blending` frames of the ramp from step `k`, then the target.
struct Channel<'a, S: Section> {
    from: &'a Series<S>,
    target: &'a Series<S>,
    k: u32,
    n: u32,
    states: &'a mut [S::State],
}

impl<S: Section> Channel<'_, S> {
    /// Frame `frame` of the blending part.
    #[inline]
    fn blend<A: Real>(&mut self, frame: usize, x: S::Sample) -> S::Sample {
        let step = self.k.saturating_add(1).saturating_add(frame as u32);
        let len = self.from.len().max(self.target.len());
        let mut y = x;
        for (place, state) in self.states.iter_mut().enumerate().take(len) {
            let section = self
                .from
                .place(place)
                .lerp(&self.target.place(place), step, self.n);
            y = section.tick_for::<A>(state, y);
        }
        y
    }

    /// Zeroes the states of the places from `len` on, which do not run.
    #[inline]
    fn clear_from(&mut self, len: usize) {
        for state in self.states.iter_mut().skip(len) {
            *state = S::State::default();
        }
    }

    #[inline]
    fn arrived<A: Real>(&mut self, x: S::Sample) -> S::Sample {
        tick_through::<S, A>(self.target.as_slice(), self.states, x)
    }

    /// The zero state in place of one a NaN or an infinity has reached.
    fn reset_non_finite(&mut self) {
        if !self.states.iter().all(S::is_finite) {
            self.states.fill(S::State::default());
        }
    }
}

impl<S: Section> SeriesFilter<S> {
    /// Filters one block: channel `c` of the input goes through the series into channel `c` of the
    /// output. The output does not depend on how the stream is cut into blocks. Allocates nothing.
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
        let frames = block.frames();
        let (input, mut output) = block.split();
        self.carried.block(all_at_rest::<S>(&self.states), frames);
        for c in 0..self.width.count() {
            self.carried.input(input.plane(c));
        }
        let (k, blended) = self.take(frames);
        let (from, target, n) = (&self.from, &self.target, self.n);
        for (c, states) in self.states.chunks_exact_mut(self.stride).enumerate() {
            let mut channel = Channel {
                from,
                target,
                k,
                n,
                states,
            };
            let (x_blended, x_rest) = input.plane(c).split_at(blended);
            let (y_blended, y_rest) = output.plane_mut(c).split_at_mut(blended);
            if blended > 0 {
                channel.clear_from(from.len().max(target.len()));
            }
            for (i, (y, &x)) in y_blended.iter_mut().zip(x_blended).enumerate() {
                *y = A::from_f64(channel.blend::<A>(i, S::Sample::from(x)).into());
            }
            if !x_rest.is_empty() {
                channel.clear_from(target.len());
            }
            for (y, &x) in y_rest.iter_mut().zip(x_rest) {
                *y = A::from_f64(channel.arrived::<A>(S::Sample::from(x)).into());
            }
            channel.reset_non_finite();
        }
        Ok(())
    }

    /// [`process`](Self::process) over a buffer that is both input and output, bit for bit.
    /// Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Output`] when the buffer is not the filter's width. Nothing is processed
    /// then.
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
        for c in 0..self.width.count() {
            self.carried.input(signal.plane_mut(c));
        }
        let (k, blended) = self.take(signal.frames());
        let (from, target, n) = (&self.from, &self.target, self.n);
        for (c, states) in self.states.chunks_exact_mut(self.stride).enumerate() {
            let mut channel = Channel {
                from,
                target,
                k,
                n,
                states,
            };
            let (y_blended, y_rest) = signal.plane_mut(c).split_at_mut(blended);
            if blended > 0 {
                channel.clear_from(from.len().max(target.len()));
            }
            for (i, y) in y_blended.iter_mut().enumerate() {
                *y = A::from_f64(channel.blend::<A>(i, S::Sample::from(*y)).into());
            }
            if !y_rest.is_empty() {
                channel.clear_from(target.len());
            }
            for y in y_rest {
                *y = A::from_f64(channel.arrived::<A>(S::Sample::from(*y)).into());
            }
            channel.reset_non_finite();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
