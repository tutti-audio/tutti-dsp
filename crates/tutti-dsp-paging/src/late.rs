//! [`LateFade`]: what a voice gives while the frames it reads are not in memory.

use tutti_buffers::Float;

/// The frames of a slide to silence, and of the fade back.
const FADE: u8 = 64;

/// Where the voice is between its sample and silence.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum State {
    #[default]
    Sounding,
    /// `done` frames of the slide from [`LateFade::last`] are given.
    Sliding(u8),
    Silent,
    /// `done` frames of the fade in are given.
    FadingIn(u8),
}

/// What a voice plays when the frames it needs are not in memory yet, without a click.
///
/// When a page is late, the last value slides to silence over 64 frames. When the sound returns it
/// fades back in over 64 frames. So a late page neither clicks nor ends the voice. It keeps one
/// value per channel, for a sample of `CHANNELS` channels.
///
/// # Examples
///
/// A sound at a steady 1.0, then two absent frames:
///
/// ```
/// use tutti_dsp_paging::LateFade;
///
/// let mut late = LateFade::<1>::default();
/// let mut audio = [1.0f32, 0.0, 0.0];
/// let replaced = late.apply([&mut audio], &[false, true, true]);
/// // The first absent frames are a slide down from the last value.
/// assert_eq!(audio, [1.0, 63.0 / 64.0, 62.0 / 64.0]);
/// assert_eq!(replaced, 2);
/// assert!(late.is_sliding());
/// ```
///
/// # Details
///
/// It steps frame by frame, so the result does not depend on how the audio is cut into blocks.
/// Nothing here allocates, frees, locks or waits.
#[derive(Debug, Clone, Copy)]
pub struct LateFade<const CHANNELS: usize> {
    state: State,
    /// The last value the sample gave, or a slide starts from. Every [`Float`] fits in it exactly.
    last: [f64; CHANNELS],
}

impl<const CHANNELS: usize> Default for LateFade<CHANNELS> {
    fn default() -> Self {
        Self {
            state: State::Sounding,
            last: [0.0; CHANNELS],
        }
    }
}

impl<const CHANNELS: usize> LateFade<CHANNELS> {
    /// The frames of a slide to silence, and of the fade back.
    pub const FRAMES: usize = FADE as usize;

    /// Returns `true` while a slide to silence is unfinished.
    ///
    /// A voice whose sample has ended should keep giving its blocks to [`apply`](Self::apply) until
    /// this is `false`.
    ///
    /// See [`LateFade`] for an example.
    #[must_use]
    pub fn is_sliding(&self) -> bool {
        matches!(self.state, State::Sliding(_))
    }

    /// Changes a block, read with the frames marked in `missing` absent, into what the voice plays.
    ///
    /// `planes` is one slice for each channel, and as many frames are taken as `missing` and every
    /// plane have. Returns how many frames were replaced by the slide or by silence.
    ///
    /// See [`LateFade`] for an example.
    #[inline]
    pub fn apply<F: Float>(&mut self, mut planes: [&mut [F]; CHANNELS], missing: &[bool]) -> usize {
        let frames = planes
            .iter()
            .fold(missing.len(), |n, plane| n.min(plane.len()));
        let missing = &missing[..frames];
        if self.state == State::Sounding && !missing.contains(&true) {
            if let Some(at) = frames.checked_sub(1) {
                self.last = core::array::from_fn(|c| planes[c][at].into());
            }
            return 0;
        }
        let mut replaced = 0;
        for (at, &absent) in missing.iter().enumerate() {
            let given: [F; CHANNELS] = core::array::from_fn(|c| planes[c][at]);
            let (next, out) = match self.state {
                State::Sounding if !absent => {
                    self.last = given.map(Into::into);
                    (State::Sounding, given)
                }
                State::Sounding => self.slide(0, &mut replaced),
                State::Sliding(done) => self.slide(done, &mut replaced),
                State::Silent if absent => {
                    replaced += 1;
                    (State::Silent, [F::ZERO; CHANNELS])
                }
                State::Silent => self.fade(given, 0),
                State::FadingIn(done) if !absent => self.fade(given, done),
                State::FadingIn(_) => self.slide(0, &mut replaced),
            };
            self.state = next;
            for (plane, value) in planes.iter_mut().zip(out) {
                plane[at] = value;
            }
        }
        replaced
    }

    /// Frame `done` of the slide from the last value.
    fn slide<F: Float>(&mut self, done: u8, replaced: &mut usize) -> (State, [F; CHANNELS]) {
        let gain = F::from_design(f64::from(FADE - 1 - done) / f64::from(FADE));
        let out = self.last.map(|last| F::from_design(last) * gain);
        *replaced += 1;
        if done + 1 == FADE {
            self.last = [0.0; CHANNELS];
            (State::Silent, out)
        } else {
            (State::Sliding(done + 1), out)
        }
    }

    /// Frame `done` of the fade in of `given`. A slide that starts from here starts from what
    /// this gave.
    fn fade<F: Float>(&mut self, given: [F; CHANNELS], done: u8) -> (State, [F; CHANNELS]) {
        let gain = F::from_design(f64::from(done + 1) / f64::from(FADE));
        let out = given.map(|value| value * gain);
        self.last = out.map(Into::into);
        if done + 1 == FADE {
            (State::Sounding, out)
        } else {
            (State::FadingIn(done + 1), out)
        }
    }
}
