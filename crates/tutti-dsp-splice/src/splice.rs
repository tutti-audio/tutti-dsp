use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_units::Samples;

/// The frames a tail takes to fade out, and so the frames of the old side a
/// [`jump`](Splice::jump) takes.
pub const FADE_LENGTH: Samples = Samples::new(FRAMES);

const FRAMES: usize = 64;

/// How the new side of a jump comes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry {
    /// It takes what the tails leave of 1: at the jump's frame nothing, and all of it once they
    /// have faded out. For a new side that starts in the middle of its material.
    Faded,
    /// It sounds at full from the jump's frame, and the tails sit on top of it. For a new side
    /// that starts where its material starts, whose attack a fade would blunt.
    Full,
}

/// Joins the two sides of each jump in a signal of any width.
///
/// **The model.** At a jump, what was playing runs on for [`FADE_LENGTH`] frames as a fading
/// *tail*: from the gain it had at the jump, linearly to zero. With `c` that gain, the tail's
/// gain `k` frames after the jump is `c (1 - k/64)`. Tails fade independently. The new side's gain
/// is one minus the sum of the tails' gains, so it fades in as they fade out, and **the gains sum
/// to 1 at every frame**, except after a [full entry](Entry::Full).
///
/// The gains are linear (equal amplitude): the two sides of a jump are very often the same or
/// closely related material, which this joins exactly. Unrelated material dips up to 3 dB over
/// the fade.
///
/// **Jumps at any spacing.** A jump during a fade takes `c` from the current side as it stands,
/// and adds its tail to those already running. All tails add into one buffer of [`FADE_LENGTH`]
/// frames, so there is no count of them, and none is ever cut short.
///
/// **No step.** With faded entries every gain is continuous. The new side's gain moves from one
/// frame to the next by the sum of the starting gains of the running tails over 64. That sum stays
/// small: a search over spacings found no gain moving more than 2.66/64 a frame (at a jump on
/// every frame), and the tests pin 4/64.
///
/// **Full entry.** The new side's gain is 1 whatever was fading before: the running tails keep
/// their audio and sit on top of it, and the next jump takes `c` as 1.
///
/// **One jump a frame.** Every cause of a discontinuity that falls on one frame is one jump, with
/// one old side and one new side. A second [`jump`](Self::jump) before a frame is composed would
/// take as its old side a signal that has not sounded: after a faded entry its gain is 0 and it
/// adds nothing, and after a full one it adds a whole tail.
///
/// Nothing but [`new`](Self::new) allocates.
///
/// # Examples
///
/// A jump from a signal at 1 to one at -1, faded:
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_splice::{Entry, Splice};
///
/// let mut splice = Splice::<f32>::new(ChannelCount::MONO);
/// splice.jump(Planes::mono(&[1.0; 64]), Entry::Faded)?;
///
/// let mut out = [0.0f32; 96];
/// splice.compose(Planes::mono(&[-1.0; 96]), &mut PlanesMut::mono(&mut out))?;
/// assert_eq!(out[0], 1.0);
/// assert_eq!(out[32], 0.0);
/// assert_eq!(out[64], -1.0);
/// # Ok::<(), tutti_buffers::BlockMismatch>(())
/// ```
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
    /// A splice of `channels` channels with no tail.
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

    /// The channels this joins.
    #[must_use]
    pub fn channels(&self) -> ChannelCount {
        self.channels
    }

    /// Makes the next frame to compose the first of a new side.
    ///
    /// `old` is what was playing, run on: [`FADE_LENGTH`] frames whose first is the next frame to
    /// compose. It fades out as a tail from the gain the current side has there. Where there is
    /// no more audio, it is zeros.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Input`] when `old` has another width than the splice, and
    /// [`BlockMismatch::Frames`] when it is not [`FADE_LENGTH`] frames long. A refused jump
    /// changes nothing.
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

    /// Writes the next frames to `out`: the tails, and `new`, the current side, at what the tails
    /// leave of 1.
    ///
    /// With no tail left, `out` is `new`. The frames composed are the same however they are cut
    /// into blocks.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Input`] when `new` has another width than the splice,
    /// [`BlockMismatch::Output`] when `out` has, and [`BlockMismatch::Frames`] when the two have
    /// different lengths. A refused compose writes nothing and does not move.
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

    /// Drops every tail: the next [`compose`](Self::compose) gives the new side as it is.
    ///
    /// For a caller that has composed frames ahead and finds them wrong: it clears, hands the
    /// first [`FADE_LENGTH`] of those frames, tails and all, to [`jump`](Self::jump) as the old
    /// side, and composes again from the first of them.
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
