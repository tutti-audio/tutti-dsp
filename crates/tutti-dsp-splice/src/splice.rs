use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_units::Samples;

/// How long the old sound takes to fade out after a jump: 64 frames.
///
/// It is also the number of frames of the old sound that [`jump`](Splice::jump) takes. At 48 kHz
/// (48,000 frames a second) it is 1.3 ms.
pub const FADE_LENGTH: Samples = Samples::new(FRAMES);

const FRAMES: usize = 64;

/// How the new sound comes in after a jump.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry {
    /// The new sound fades in as the old one fades out.
    ///
    /// Use it when the new sound starts in the middle of something, as after a seek.
    Faded,
    /// The new sound plays at full level at once, with the old one fading out on top of it.
    ///
    /// Use it when the new sound starts at its own beginning, such as a drum hit, whose sharp start
    /// a fade would soften.
    Full,
}

/// Hides the jumps in a stream of audio with a short fade from the old sound to the new.
///
/// At each jump the old sound carries on as a *tail*: it fades evenly to silence over
/// [`FADE_LENGTH`] frames. The new sound gets what the tail leaves, so the two *gains* (the factors
/// their samples are multiplied by) add up to 1 at every frame.
///
/// # Examples
///
/// A player cuts from one recording to another in the middle. Halfway through the fade each is at
/// half level:
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_splice::{Entry, Splice};
///
/// let mut splice = Splice::<f32>::new(ChannelCount::MONO);
/// splice.jump(Planes::mono(&[0.8; 64]), Entry::Faded)?;
///
/// let mut out = [0.0f32; 96];
/// splice.compose(Planes::mono(&[0.4; 96]), &mut PlanesMut::mono(&mut out))?;
/// assert_eq!(out[0], 0.8); // still the old sound
/// assert!((out[32] - 0.6).abs() < 1e-6); // half of each
/// assert_eq!(out[64], 0.4); // only the new one
/// # Ok::<(), tutti_buffers::BlockMismatch>(())
/// ```
///
/// With [`Entry::Full`] the new sound is at full level from the first frame, and the old one is
/// added on top:
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_splice::{Entry, Splice};
///
/// let mut splice = Splice::<f32>::new(ChannelCount::MONO);
/// splice.jump(Planes::mono(&[0.5; 64]), Entry::Full)?;
///
/// let mut out = [0.0f32; 96];
/// splice.compose(Planes::mono(&[0.25; 96]), &mut PlanesMut::mono(&mut out))?;
/// assert_eq!((out[0], out[64]), (0.75, 0.25));
/// # Ok::<(), tutti_buffers::BlockMismatch>(())
/// ```
///
/// # Jumps close together
///
/// A jump may come while an earlier one is still fading. The new tail starts from the level the
/// current sound has reached, and earlier tails run to their end. There is no limit on how often
/// you jump.
///
/// With [`Entry::Faded`] the level of every sound then changes without a step. The new sound's gain
/// moves from one frame to the next by the sum of the running tails' starting gains over 64. That
/// stays small: a search over jump spacings found at most 2.66/64 a frame (with a jump on every
/// frame). The tests allow no more than 4/64.
///
/// After [`Entry::Full`] the new sound's gain is 1 whatever was fading before, and the next jump
/// starts its tail from 1.
///
/// # One jump for each frame
///
/// If several things move playback at the same frame, report them as one jump, with one old sound
/// and one new one. A second [`jump`](Self::jump) before any frame is composed takes as its old
/// sound one that was never heard. After a faded entry it adds nothing. After a full one it adds a
/// whole tail.
///
/// # Level during a fade
///
/// The fade is linear. When both sides are the same or closely related sound, as they usually are,
/// they join exactly. Unrelated sounds dip by up to 3 dB in the middle of the fade (dB, decibels,
/// measure a ratio of levels).
///
/// # Memory and real-time use
///
/// Only [`new`](Self::new) and cloning allocate.
#[derive(Clone, Debug)]
pub struct Splice<F> {
    channels: ChannelCount,
    /// The tails' summed audio: a ring of 64 frames a channel, one channel after another.
    tails: Box<[F]>,
    /// What of 1 the new side gives up at each frame of the ring: the sum of the tails' gains,
    /// bar those a full entry set aside.
    taken: [f64; FRAMES],
    /// The ring's index of the next frame to compose.
    next: usize,
    /// The frames from `next` on that a tail reaches.
    live: usize,
}

impl<F: Float> Splice<F> {
    /// Creates a splice for `channels` channels, with nothing fading.
    ///
    /// This allocates, so call it while setting up.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_splice::Splice;
    ///
    /// let splice = Splice::<f32>::new(ChannelCount::STEREO);
    /// assert_eq!(splice.channels(), ChannelCount::STEREO);
    /// ```
    #[must_use]
    pub fn new(channels: ChannelCount) -> Self {
        Self {
            channels,
            tails: vec![F::ZERO; channels.count() * FRAMES].into_boxed_slice(),
            taken: [0.0; FRAMES],
            next: 0,
            live: 0,
        }
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn channels(&self) -> ChannelCount {
        self.channels
    }

    /// Records a jump: the next frame composed is the first of the new sound.
    ///
    /// `old` is the old sound as it would have continued: exactly [`FADE_LENGTH`] frames, the first
    /// of them belonging to the next frame composed. Where the old sound has ended, fill with
    /// zeros. `entry` says how the new sound comes in.
    ///
    /// # Errors
    ///
    /// - [`BlockMismatch::Input`] if `old` does not have the splice's number of channels.
    /// - [`BlockMismatch::Frames`] if `old` is not [`FADE_LENGTH`] frames long.
    ///
    /// A refused jump changes nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{BlockMismatch, ChannelCount, Planes};
    /// use tutti_dsp_splice::{Entry, Splice};
    ///
    /// let mut splice = Splice::<f32>::new(ChannelCount::MONO);
    /// assert!(splice.jump(Planes::mono(&[1.0; 64]), Entry::Faded).is_ok());
    ///
    /// // Too short.
    /// let refused = splice.jump(Planes::mono(&[1.0; 32]), Entry::Faded);
    /// assert!(matches!(refused, Err(BlockMismatch::Frames { .. })));
    /// ```
    pub fn jump(&mut self, old: Planes<'_, F>, entry: Entry) -> Result<(), BlockMismatch> {
        self.check_input(old)?;
        if old.frames() != FADE_LENGTH {
            return Err(BlockMismatch::Frames {
                expected: FADE_LENGTH,
                found: old.frames(),
            });
        }
        let current = 1.0 - self.taken[self.next];
        for k in 0..FRAMES {
            let gain = current * ((FRAMES - k) as f64 / FRAMES as f64);
            let at = (self.next + k) % FRAMES;
            for c in 0..self.channels.count() {
                self.tails[c * FRAMES + at] += F::from_design(gain) * old.plane(c)[k];
            }
            self.taken[at] += gain;
        }
        if entry == Entry::Full {
            self.taken = [0.0; FRAMES];
        }
        self.live = FRAMES;
        Ok(())
    }

    /// Writes the next frames of output: the current sound `new`, mixed with whatever is still
    /// fading.
    ///
    /// With nothing fading, `out` is a copy of `new`. The output does not depend on how you cut the
    /// stream into blocks.
    ///
    /// # Errors
    ///
    /// - [`BlockMismatch::Input`] if `new` does not have the splice's number of channels.
    /// - [`BlockMismatch::Output`] if `out` does not.
    /// - [`BlockMismatch::Frames`] if `new` and `out` differ in length.
    ///
    /// On an error nothing is written and the fade does not move.
    ///
    /// # Examples
    ///
    /// The fade carries on from one block to the next:
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_splice::{Entry, Splice};
    ///
    /// let mut splice = Splice::<f32>::new(ChannelCount::MONO);
    /// splice.jump(Planes::mono(&[1.0; 64]), Entry::Faded)?;
    ///
    /// let mut block = [0.0f32; 32];
    /// splice.compose(Planes::mono(&[0.0; 32]), &mut PlanesMut::mono(&mut block))?;
    /// assert_eq!(block[0], 1.0);
    /// splice.compose(Planes::mono(&[0.0; 32]), &mut PlanesMut::mono(&mut block))?;
    /// assert_eq!(block[0], 0.5);
    /// # Ok::<(), tutti_buffers::BlockMismatch>(())
    /// ```
    pub fn compose(
        &mut self,
        new: Planes<'_, F>,
        out: &mut PlanesMut<'_, F>,
    ) -> Result<(), BlockMismatch> {
        self.check_input(new)?;
        if out.channels() != self.channels {
            return Err(BlockMismatch::Output {
                expected: self.channels,
                found: out.channels(),
            });
        }
        let frames = new.frames().get();
        if out.frames() != new.frames() {
            return Err(BlockMismatch::Frames {
                expected: new.frames(),
                found: out.frames(),
            });
        }
        let faded = frames.min(self.live);
        for c in 0..self.channels.count() {
            let tails = &mut self.tails[c * FRAMES..][..FRAMES];
            let (new, out) = (new.plane(c), out.plane_mut(c));
            for k in 0..faded {
                let at = (self.next + k) % FRAMES;
                out[k] = tails[at] + F::from_design(1.0 - self.taken[at]) * new[k];
                tails[at] = F::ZERO;
            }
            out[faded..].copy_from_slice(&new[faded..]);
        }
        for k in 0..faded {
            self.taken[(self.next + k) % FRAMES] = 0.0;
        }
        self.next = (self.next + faded) % FRAMES;
        self.live -= faded;
        Ok(())
    }

    /// Stops all fades, so that the next [`compose`](Self::compose) gives the new sound as it is.
    ///
    /// It is also for a caller that composed frames ahead of time and must redo them. Call `clear`,
    /// give the first [`FADE_LENGTH`] of those frames (fades included) to [`jump`](Self::jump) as
    /// the old sound, and compose again from the first of them.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_splice::{Entry, Splice};
    ///
    /// let mut splice = Splice::<f32>::new(ChannelCount::MONO);
    /// splice.jump(Planes::mono(&[1.0; 64]), Entry::Faded)?;
    /// splice.clear();
    ///
    /// let mut out = [0.0f32; 8];
    /// splice.compose(Planes::mono(&[-1.0; 8]), &mut PlanesMut::mono(&mut out))?;
    /// assert_eq!(out, [-1.0; 8]);
    /// # Ok::<(), tutti_buffers::BlockMismatch>(())
    /// ```
    pub fn clear(&mut self) {
        self.tails.fill(F::ZERO);
        self.taken = [0.0; FRAMES];
        self.live = 0;
    }

    fn check_input(&self, view: Planes<'_, F>) -> Result<(), BlockMismatch> {
        if view.channels() == self.channels {
            Ok(())
        } else {
            Err(BlockMismatch::Input {
                expected: self.channels,
                found: view.channels(),
            })
        }
    }
}

#[cfg(test)]
mod tests;
