//! A reader as plain data, to hand it from one thread to another, and back.

use core::num::{NonZeroU32, NonZeroUsize};

use bytemuck::{Pod, Zeroable};
use tutti_dsp_interpolation::FadeLaw;
use tutti_units::Samples;

use super::{Key, SampleReader};
use crate::{Crossfade, Direction, Loop, LoopMode, LoopType, SampleLayout};

// The fields of `ReaderState::flags`, each a small number.
const MODE: u32 = 0; // 2 bits: none, continuous, until release.
const LOOP_TYPE: u32 = 2; // 2 bits.
const LAW: u32 = 4; // 2 bits.
const KEY: u32 = 6; // 2 bits.
const REVERSE: u32 = 8;
const WRAPPED: u32 = 9;
const LEFT: u32 = 10;
const BITS: u32 = 11;

/// A [`SampleReader`] as plain data, to copy to another thread.
///
/// The audio thread can state where each voice is, and another thread can rebuild the reader and
/// ask [`upcoming`](SampleReader::upcoming) what to load. It is [`Pod`] (plain bytes), so a queue
/// or a shared cell for plain data can carry it. It is a value of this build of the crate, not a
/// format to save.
///
/// See [`SampleReader::from_state`] for an example.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct ReaderState {
    position: u64,
    wraps: u64,
    frames: u32,
    start: u32,
    end: u32,
    loop_start: u32,
    loop_end: u32,
    /// 0 for a loop without end.
    repeats: u32,
    /// The crossfade's frames, 0 for none.
    fade: u32,
    flags: u32,
}

impl SampleReader {
    /// Returns this reader as plain data.
    ///
    /// See [`from_state`](Self::from_state) for an example.
    #[must_use]
    pub fn state(&self) -> ReaderState {
        let layout = self.layout;
        // A layout's frames fit a `u32`, so everything inside it does.
        let narrow = |frames: Samples| frames.get() as u32;
        let (mode, looped) = match layout.loop_mode() {
            LoopMode::NoLoop => (0, None),
            LoopMode::Continuous(looped) => (1, Some(looped)),
            LoopMode::UntilRelease(looped) => (2, Some(looped)),
        };
        let mut state = ReaderState {
            position: self.position,
            wraps: self.wraps,
            frames: narrow(layout.frames()),
            start: narrow(layout.region().start),
            end: narrow(layout.region().end),
            loop_start: 0,
            loop_end: 0,
            repeats: 0,
            fade: 0,
            flags: mode << MODE,
        };
        if let Some(looped) = looped {
            state.loop_start = narrow(looped.span().start);
            state.loop_end = narrow(looped.span().end);
            state.repeats = looped.repeats().map_or(0, NonZeroU32::get);
            let loop_type = match looped.loop_type() {
                LoopType::Forward => 0,
                LoopType::Alternating => 1,
                LoopType::Backward => 2,
            };
            state.flags |= loop_type << LOOP_TYPE;
            if let Some(fade) = looped.crossfade() {
                state.fade = fade.frames.get() as u32;
                let law = match fade.law {
                    FadeLaw::EqualAmplitude => 0,
                    FadeLaw::EqualPower => 1,
                    FadeLaw::RaisedCosine => 2,
                };
                state.flags |= law << LAW;
            }
        }
        let key = match self.key {
            Key::Down => 0,
            Key::LastPass => 1,
            Key::Released => 2,
        };
        state.flags |= key << KEY
            | u32::from(layout.direction() == Direction::Reverse) << REVERSE
            | u32::from(self.wrapped) << WRAPPED
            | u32::from(self.left) << LEFT;
        state
    }

    /// Returns the reader [`state`](Self::state) was taken from: it reads, releases and turns as
    /// that one does.
    ///
    /// Returns `None` for a value no reader gave, such as a zeroed one.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_sample::{SampleLayout, SampleReader};
    /// use tutti_units::Samples;
    ///
    /// let reader = SampleReader::new(SampleLayout::new(Samples::new(100))?);
    /// let copy = SampleReader::from_state(reader.state()).unwrap();
    /// assert_eq!(copy.position(), reader.position());
    /// assert_eq!(copy.layout(), reader.layout());
    /// # Ok::<(), tutti_dsp_sample::LayoutError>(())
    /// ```
    #[must_use]
    pub fn from_state(state: ReaderState) -> Option<Self> {
        let field = |at: u32| (state.flags >> at) & 3;
        let flag = |at: u32| (state.flags >> at) & 1 == 1;
        if state.flags >> BITS != 0 {
            return None;
        }
        let samples = |frames: u32| Samples::new(frames as usize);
        let loop_mode = match field(MODE) {
            0 => LoopMode::NoLoop,
            mode => {
                let mut looped =
                    Loop::new(samples(state.loop_start)..samples(state.loop_end)).ok()?;
                looped = looped
                    .with_type(match field(LOOP_TYPE) {
                        0 => LoopType::Forward,
                        1 => LoopType::Alternating,
                        2 => LoopType::Backward,
                        _ => return None,
                    })
                    .ok()?;
                if let Some(frames) = NonZeroUsize::new(state.fade as usize) {
                    let law = match field(LAW) {
                        0 => FadeLaw::EqualAmplitude,
                        1 => FadeLaw::EqualPower,
                        2 => FadeLaw::RaisedCosine,
                        _ => return None,
                    };
                    looped = looped.with_crossfade(Crossfade { frames, law }).ok()?;
                }
                if let Some(repeats) = NonZeroU32::new(state.repeats) {
                    looped = looped.with_repeats(repeats);
                }
                match mode {
                    1 => LoopMode::Continuous(looped),
                    2 => LoopMode::UntilRelease(looped),
                    _ => return None,
                }
            }
        };
        let direction = if flag(REVERSE) {
            Direction::Reverse
        } else {
            Direction::Forward
        };
        let layout = SampleLayout::new(samples(state.frames))
            .and_then(|l| l.with_region(samples(state.start)..samples(state.end)))
            .and_then(|l| l.with_direction(direction))
            .and_then(|l| l.with_loop(loop_mode))
            .ok()?;
        let mut reader = Self::new(layout);
        reader.position = state.position;
        reader.wraps = state.wraps;
        reader.wrapped = flag(WRAPPED);
        reader.left = flag(LEFT);
        reader.key = match field(KEY) {
            0 => Key::Down,
            1 => Key::LastPass,
            2 => Key::Released,
            _ => return None,
        };
        // A reader takes no more wraps than its loop repeats.
        let most = reader
            .course()
            .map_or(u64::MAX, |course| course.cycle.wraps);
        (reader.wraps <= most).then_some(reader)
    }
}

#[cfg(test)]
mod tests;
