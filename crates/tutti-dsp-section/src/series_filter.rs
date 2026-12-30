use alloc::boxed::Box;
use alloc::vec;
use core::array::from_fn;
use core::cell::Cell;
use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, PlanesMut};
use tutti_dsp_processor::StatefulProcessor;
use tutti_units::{Db, Latency, Samples, Tail};

use crate::carried::Carried;
use crate::cascade::cascade_state_tail;
use crate::filter::{all_at_rest, copy};
use crate::groups::{Group, in_groups};
use crate::{DesignError, Section, Series};

/// Runs several filters in a row over blocks of audio, with their number chosen at run time.
///
/// It is the [`Filter`](crate::Filter) of a [`Series`]. Use it for a steep slope, where the count
/// of sections depends on a setting.
///
/// It has room for as many sections as the first series has ([`Series::capacity`]). A design with
/// more or fewer sections glides in without a click.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{ChannelCount, PlanesMut};
/// use tutti_dsp_section::{FirstOrder, Series, SeriesFilter};
/// use tutti_units::{Hz, SampleRate, Samples};
///
/// let lowpass = FirstOrder::<f32>::lowpass(Hz::new(1_000.0), SampleRate::HZ_48000)?;
/// let mut design = Series::with_capacity(4);
/// assert!(design.push(lowpass).is_ok());
/// let mut filter = SeriesFilter::new(ChannelCount::MONO, &design, Samples::new(16));
///
/// // Make it steeper: two sections in place of one.
/// assert!(design.push(lowpass).is_ok());
/// filter.retarget(&design)?;
///
/// let mut audio = [1.0f32; 64];
/// filter.process_in_place(&mut PlanesMut::mono(&mut audio))?;
/// assert!(audio[63] > 0.9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Changing the design while playing
///
/// Over `steps` samples, each section is blended with its counterpart. A section that one of the
/// two series lacks counts as [`Section::IDENTITY`].
///
/// The output does not depend on how the audio is cut into blocks. With a fixed count it is that of
/// a [`Filter`](crate::Filter) over the same sections.
///
/// A channel whose state is not finite after a block is reset after that block.
///
/// A section past the design's count keeps no state.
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
    /// The floor and the answer of the last [`tail`](Self::tail), for the target it is still aimed
    /// at.
    tail: Cell<Option<(Db, Tail)>>,
    carried: Carried,
}

impl<S: Section> SeriesFilter<S> {
    /// Creates a filter for `width` channels with the sections of `initial`, starting from silence.
    ///
    /// It has room for [`initial.capacity()`](Series::capacity) sections. A later
    /// [`retarget`](Self::retarget) takes `steps` samples.
    ///
    /// This allocates, so call it during setup and not in an audio callback.
    ///
    /// See [`SeriesFilter`] for an example.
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

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Returns the number of sections there is room for.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.target.capacity()
    }

    /// Glides to the design `to`, keeping the state.
    ///
    /// The design already aimed at changes nothing. A design with a coefficient that is not finite
    /// is ignored. It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Sections`] if `to` has more sections than there is room for. The
    /// filter is left as it was.
    ///
    /// See [`SeriesFilter`] for an example.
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

    /// Skips any glide and takes the target design at once.
    pub fn jump_to_target(&mut self) {
        self.from.assign(&self.target);
        self.k = self.n;
    }

    /// Returns every channel to silence. The design is kept, and a glide ends at it.
    pub fn reset(&mut self) {
        self.states.fill(S::State::default());
        self.carried.forget();
        self.jump_to_target();
    }

    /// Moves any glide on by `frames` samples without processing audio, and empties the states.
    ///
    /// See [`Filter::advance`](crate::Filter::advance) for an example.
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        self.advance_ramp(frames);
        self.states.fill(S::State::default());
        self.carried.forget();
    }

    /// Returns `true` while a glide is under way.
    #[must_use]
    pub fn is_ramping(&self) -> bool {
        self.k < self.n
    }

    /// Returns `true` if no glide is under way and every state is zero.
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

    /// Returns the design the filter is moving to.
    #[must_use]
    pub fn target(&self) -> &Series<S> {
        &self.target
    }

    /// Returns the delay the filter adds: none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the filter keeps sounding after its input stops, as
    /// [`Filter::tail`](crate::Filter::tail).
    ///
    /// It is [`Tail::Unknown`] while a glide is under way.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_section::{FirstOrder, Series, SeriesFilter};
    /// use tutti_units::{Db, Samples, Tail};
    ///
    /// let empty = Series::<FirstOrder<f64>>::with_capacity(2);
    /// let filter = SeriesFilter::new(ChannelCount::MONO, &empty, Samples::new(16));
    /// // No sections, no tail.
    /// assert_eq!(filter.tail(Db::new(-60.0)), Tail::None);
    /// ```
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

    /// Moves the ramp on by `frames` frames.
    fn advance_ramp(&mut self, frames: Samples) {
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
        self.advance_ramp(frames);
        (k, blended)
    }
}

/// A block over the channels' states, `stride` of them a channel: `blended` frames of the ramp
/// from step `k`, then the target.
struct Ramped<'a, S: Section> {
    from: &'a Series<S>,
    target: &'a Series<S>,
    k: u32,
    n: u32,
    blended: usize,
    states: &'a mut [S::State],
    stride: usize,
}

impl<A: Float, S: Section> Group<A> for Ramped<'_, S>
where
    S::Sample: From<A>,
{
    #[inline]
    fn group<const N: usize>(&mut self, first: usize, mut planes: [&mut [A]; N]) {
        let mut rows = self
            .states
            .chunks_exact_mut(self.stride)
            .skip(first)
            .map(|row| &mut row[..]);
        // There is a row for every channel.
        let mut states: [&mut [S::State]; N] = from_fn(|_| rows.next().unwrap_or_default());
        let frames = planes[0].len();
        let blended = self.blended.min(frames);
        if blended > 0 {
            clear_from::<S, N>(&mut states, self.from.len().max(self.target.len()));
        }
        let len = self.from.len().max(self.target.len());
        for i in 0..blended {
            let step = self.k.saturating_add(1).saturating_add(i as u32);
            let mut y: [S::Sample; N] = from_fn(|l| S::Sample::from(planes[l][i]));
            for place in 0..len {
                let section = self
                    .from
                    .place(place)
                    .lerp(&self.target.place(place), step, self.n);
                for (y, states) in y.iter_mut().zip(&mut states) {
                    *y = section.tick_for::<A>(&mut states[place], *y);
                }
            }
            for (plane, y) in planes.iter_mut().zip(y) {
                plane[i] = A::from_f64(y.into());
            }
        }
        if blended < frames {
            clear_from::<S, N>(&mut states, self.target.len());
        }
        let sections = self.target.as_slice();
        for i in blended..frames {
            let mut y: [S::Sample; N] = from_fn(|l| S::Sample::from(planes[l][i]));
            for (place, section) in sections.iter().enumerate() {
                for (y, states) in y.iter_mut().zip(&mut states) {
                    *y = section.tick_for::<A>(&mut states[place], *y);
                }
            }
            for (plane, y) in planes.iter_mut().zip(y) {
                plane[i] = A::from_f64(y.into());
            }
        }
        // The zero state in place of one a NaN or an infinity has reached.
        for states in states {
            if !states.iter().all(S::is_finite) {
                states.fill(S::State::default());
            }
        }
    }
}

/// Zeroes the states of the places from `len` on, which do not run.
fn clear_from<S: Section, const N: usize>(states: &mut [&mut [S::State]; N], len: usize) {
    for states in states {
        for state in states.iter_mut().skip(len) {
            *state = S::State::default();
        }
    }
}

impl<S: Section> SeriesFilter<S> {
    /// Filters one block: each input channel into the same output channel. It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the input or output is not the filter's width. Nothing is
    /// processed then.
    ///
    /// See [`SeriesFilter`] for an example.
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

    /// Filters a buffer in place, with the same result as [`process`](Self::process).
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Output`] if the buffer is not the filter's width. Nothing is
    /// processed then.
    ///
    /// See [`SeriesFilter`] for an example.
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
        let mut ramped = Ramped {
            from: &self.from,
            target: &self.target,
            k,
            n: self.n,
            blended,
            states: &mut self.states,
            stride: self.stride,
        };
        in_groups(signal, &mut ramped);
        Ok(())
    }
}

impl<S> StatefulProcessor for SeriesFilter<S>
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
