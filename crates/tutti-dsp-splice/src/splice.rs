use alloc::boxed::Box;
use alloc::vec;
use core::ops::Range;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_units::Samples;

/// How long the old sound takes to fade out after a jump, unless another length is chosen: 64
/// frames.
///
/// At 48 kHz (48,000 frames a second) it is 1.3 ms. [`Splice::with_fade_length`] chooses another
/// length.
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
/// At each jump the old sound carries on as a *tail*: it fades evenly to silence over the
/// [fade length](Self::fade_length), 64 frames unless another was chosen. The new sound gets what
/// the tail leaves, so the two *gains* (the factors their samples are multiplied by) add up to 1 at
/// every frame.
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
/// # Stopping a sound at once
///
/// A sound that has to stop in the middle, such as a note whose voice a new note takes, is a jump
/// with [`Entry::Full`] to silence. With [`Entry::Faded`] whatever else is in the buffer would be
/// faded in too. Give [`jump`](Self::jump) what the sound would have played next, and add the fade
/// onto whatever plays now with [`compose_in_place`](Self::compose_in_place):
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_splice::{Entry, Splice};
/// use tutti_units::Samples;
///
/// let mut splice = Splice::<f32>::with_fade_length(ChannelCount::MONO, Samples::new(4));
/// // The stopped note would have gone on at 1.0. Its volume is multiplied in here.
/// splice.jump(Planes::mono(&[1.0; 4]), Entry::Full)?;
///
/// // The other notes, at 0.25, with the stopped one falling on top of them.
/// let mut out = [0.25f32; 6];
/// splice.compose_in_place(&mut PlanesMut::mono(&mut out))?;
/// assert_eq!(out, [1.25, 1.0, 0.75, 0.5, 0.25, 0.25]);
/// assert!(!splice.is_fading());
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
/// moves from one frame to the next by the sum of the running tails' starting gains over the fade
/// length. That stays small: a search over jump spacings found at most 2.66/64 a frame at a length
/// of 64, and under 2.72 over the length for lengths up to 1024.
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
/// Only [`new`](Self::new), [`with_fade_length`](Self::with_fade_length) and cloning allocate. The
/// memory and the work of a jump grow with the fade length times the number of channels.
#[derive(Clone, Debug)]
pub struct Splice<F> {
    channels: ChannelCount,
    /// The tails' summed audio: a ring of the fade length for each channel, one channel after
    /// another.
    tails: Box<[F]>,
    /// What of 1 the new side gives up at each frame of the ring: the sum of the tails' gains,
    /// bar those a full entry set aside. As long as the fade.
    taken: Box<[f64]>,
    /// The gain of a tail that starts at 1, at each of its frames: `(length - k) / length`.
    falling_gains: Box<[f64]>,
    /// The ring's index of the next frame to compose.
    next: usize,
    /// The frames from `next` on that a tail reaches.
    live: usize,
}

impl<F: Float> Splice<F> {
    /// Creates a splice for `channels` channels that fades over [`FADE_LENGTH`] frames, with
    /// nothing fading.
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
        Self::with_fade_length(channels, FADE_LENGTH)
    }

    /// Creates a splice for `channels` channels that fades over `fade_length` frames, with nothing
    /// fading.
    ///
    /// A longer fade is softer and blurs more. With a length of 0 nothing fades:
    /// [`jump`](Self::jump) takes an old sound of no frames, and the new sound comes out as it is.
    ///
    /// This allocates, so call it while setting up.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_splice::{Entry, Splice};
    /// use tutti_units::Samples;
    ///
    /// let mut splice = Splice::<f32>::with_fade_length(ChannelCount::MONO, Samples::new(4));
    /// splice.jump(Planes::mono(&[1.0; 4]), Entry::Faded)?;
    ///
    /// let mut out = [0.0f32; 6];
    /// splice.compose(Planes::mono(&[0.0; 6]), &mut PlanesMut::mono(&mut out))?;
    /// assert_eq!(out, [1.0, 0.75, 0.5, 0.25, 0.0, 0.0]);
    ///
    /// // A length of 0 is a hard cut.
    /// let mut hard = Splice::<f32>::with_fade_length(ChannelCount::MONO, Samples::new(0));
    /// hard.jump(Planes::mono(&[]), Entry::Faded)?;
    /// assert!(!hard.is_fading());
    /// # Ok::<(), tutti_buffers::BlockMismatch>(())
    /// ```
    #[must_use]
    pub fn with_fade_length(channels: ChannelCount, fade_length: Samples) -> Self {
        let length = fade_length.get();
        Self {
            channels,
            tails: vec![F::ZERO; channels.count() * length].into_boxed_slice(),
            taken: vec![0.0; length].into_boxed_slice(),
            falling_gains: (0..length)
                .map(|k| (length - k) as f64 / length as f64)
                .collect(),
            next: 0,
            live: 0,
        }
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn channels(&self) -> ChannelCount {
        self.channels
    }

    /// Returns how many frames a tail takes to fade out. It is also the number of frames of the
    /// old sound that [`jump`](Self::jump) takes.
    #[must_use]
    pub fn fade_length(&self) -> Samples {
        Samples::new(self.taken.len())
    }

    /// Returns whether a tail is still fading: whether the next frame composed may be anything but
    /// the new sound.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_splice::{Entry, Splice};
    ///
    /// let mut splice = Splice::<f32>::new(ChannelCount::MONO);
    /// assert!(!splice.is_fading());
    /// splice.jump(Planes::mono(&[1.0; 64]), Entry::Full)?;
    ///
    /// splice.compose_in_place(&mut PlanesMut::mono(&mut [0.0; 63]))?;
    /// assert!(splice.is_fading()); // one frame is left
    /// splice.compose_in_place(&mut PlanesMut::mono(&mut [0.0; 1]))?;
    /// assert!(!splice.is_fading());
    /// # Ok::<(), tutti_buffers::BlockMismatch>(())
    /// ```
    #[must_use]
    pub fn is_fading(&self) -> bool {
        self.live > 0
    }

    /// Records a jump: the next frame composed is the first of the new sound.
    ///
    /// `old` is the old sound as it would have continued: exactly
    /// [`fade_length`](Self::fade_length) frames, the first of them belonging to the next frame
    /// composed. Where the old sound has ended, fill with
    /// zeros. `entry` says how the new sound comes in.
    ///
    /// # Errors
    ///
    /// - [`BlockMismatch::Input`] if `old` does not have the splice's number of channels.
    /// - [`BlockMismatch::Frames`] if `old` is not [`fade_length`](Self::fade_length) frames long.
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
        let length = self.taken.len();
        if old.frames().get() != length {
            return Err(BlockMismatch::Frames {
                expected: self.fade_length(),
                found: old.frames(),
            });
        }
        if length == 0 {
            return Ok(());
        }
        let current = 1.0 - self.taken[self.next];
        // The frames of the fade, in the two runs of the ring that they are written to.
        for (ring, fade) in split_at_ring_end(self.next, length, length) {
            let gains = &self.falling_gains[fade.clone()];
            for c in 0..self.channels.count() {
                let tails = &mut self.tails[c * length..][ring.clone()];
                let old = &old.plane(c)[fade.clone()];
                for ((tail, &sample), &gain) in tails.iter_mut().zip(old).zip(gains) {
                    *tail += F::from_design(current * gain) * sample;
                }
            }
            if entry == Entry::Faded {
                for (taken, &gain) in self.taken[ring].iter_mut().zip(gains) {
                    *taken += current * gain;
                }
            }
        }
        // A full entry takes nothing from the new sound, also not for the tails that run.
        if entry == Entry::Full {
            self.taken.fill(0.0);
        }
        self.live = length;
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
        if out.frames() != new.frames() {
            return Err(BlockMismatch::Frames {
                expected: new.frames(),
                found: out.frames(),
            });
        }
        if self.live == 0 {
            for c in 0..self.channels.count() {
                out.plane_mut(c).copy_from_slice(new.plane(c));
            }
            return Ok(());
        }
        let faded = new.frames().get().min(self.live);
        for c in 0..self.channels.count() {
            let (new, out) = (new.plane(c), out.plane_mut(c));
            self.mix_tail(c, faded, |k, tail, gain| {
                out[k] = tail + gain * new[k];
            });
            out[faded..].copy_from_slice(&new[faded..]);
        }
        self.advance_ring(faded);
        Ok(())
    }

    /// Writes the next frames of output over the current sound in `buffer`, mixing whatever is
    /// still fading into it.
    ///
    /// It is [`compose`](Self::compose) with one buffer for the new sound and the output. With
    /// nothing fading, `buffer` is left as it is.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Output`] if `buffer` does not have the splice's number of channels. Nothing
    /// is written then and the fade does not move.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_splice::{Entry, Splice};
    ///
    /// let mut splice = Splice::<f32>::new(ChannelCount::MONO);
    /// splice.jump(Planes::mono(&[1.0; 64]), Entry::Faded)?;
    ///
    /// let mut buffer = [-1.0f32; 96];
    /// splice.compose_in_place(&mut PlanesMut::mono(&mut buffer))?;
    /// assert_eq!((buffer[0], buffer[32], buffer[64]), (1.0, 0.0, -1.0));
    /// # Ok::<(), tutti_buffers::BlockMismatch>(())
    /// ```
    pub fn compose_in_place(&mut self, buffer: &mut PlanesMut<'_, F>) -> Result<(), BlockMismatch> {
        if buffer.channels() != self.channels {
            return Err(BlockMismatch::Output {
                expected: self.channels,
                found: buffer.channels(),
            });
        }
        if self.live == 0 {
            return Ok(());
        }
        let faded = buffer.frames().get().min(self.live);
        for c in 0..self.channels.count() {
            let out = buffer.plane_mut(c);
            self.mix_tail(c, faded, |k, tail, gain| {
                out[k] = tail + gain * out[k];
            });
        }
        self.advance_ring(faded);
        Ok(())
    }

    /// Stops all fades, so that the next [`compose`](Self::compose) gives the new sound as it is.
    ///
    /// It is also for a caller that composed frames ahead of time and must redo them. Call `clear`,
    /// give the first [`fade_length`](Self::fade_length) of those frames (fades included) to
    /// [`jump`](Self::jump) as the old sound, and compose again from the first of them.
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
        self.taken.fill(0.0);
        self.live = 0;
    }

    /// Takes the next `faded` frames of channel `c` off the ring. `mix` is given each frame's index
    /// in the block, the tails' sample there and the gain left for the new sound.
    fn mix_tail(&mut self, c: usize, faded: usize, mut mix: impl FnMut(usize, F, F)) {
        let length = self.taken.len();
        for (ring, block) in split_at_ring_end(self.next, faded, length) {
            let tails = &mut self.tails[c * length..][ring.clone()];
            for ((tail, &taken), k) in tails.iter_mut().zip(&self.taken[ring]).zip(block) {
                mix(k, *tail, F::from_design(1.0 - taken));
                *tail = F::ZERO;
            }
        }
    }

    /// Moves the ring past `faded` frames that every channel has mixed.
    fn advance_ring(&mut self, faded: usize) {
        if faded == 0 {
            return;
        }
        let length = self.taken.len();
        for (ring, _) in split_at_ring_end(self.next, faded, length) {
            self.taken[ring].fill(0.0);
        }
        self.next = (self.next + faded) % length;
        self.live -= faded;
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

/// Splits `frames` frames of a ring of `length`, from its index `start` on, into the run up to the
/// ring's end and the run from its beginning. Each is a range of the ring and the range of the
/// `frames` that lands there. `frames` is at most `length` and `start` below it, or both are 0.
fn split_at_ring_end(
    start: usize,
    frames: usize,
    length: usize,
) -> [(Range<usize>, Range<usize>); 2] {
    let first = frames.min(length - start);
    [
        (start..start + first, 0..first),
        (0..frames - first, first..frames),
    ]
}

#[cfg(test)]
mod tests;
