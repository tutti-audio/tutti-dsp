use alloc::boxed::Box;
use alloc::vec;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_section::ring_summed;
use tutti_units::{Db, Latency, Samples, Tail, Unit};

/// How loud the far ear hears a loudspeaker compared with the near ear, from 0 up to but not 1.
///
/// Below 1 is what keeps the canceller stable.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::ShadowGain;
///
/// assert_eq!(ShadowGain::new(0.7).unwrap().get(), 0.7);
/// assert_eq!(ShadowGain::new(1.0), None);
/// assert_eq!(ShadowGain::new(-0.1), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Unit)]
#[unit(range(
    what = "a finite gain of at least 0 and under 1",
    valid = |raw| raw.is_finite() && raw >= 0.0 && raw < 1.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct ShadowGain(f64);

/// The longest delay of a [`ShadowCanceller`], in frames: a quarter second at 192 kHz, far above
/// the 0.7 ms of a head.
const MAX_DELAY: usize = 48_000;

/// The error for building a [`ShadowCanceller`] with a delay it cannot use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("a delay of {delay} frames is not in 1..={max}", delay = delay.get(), max = ShadowCanceller::<f32>::MAX_DELAY.get())]
pub struct ShadowDelayError {
    /// The delay given.
    pub delay: Samples,
}

/// The head model a [`ShadowCanceller`] cancels: how late and how loud the far ear hears.
///
/// See [`ShadowCanceller`] for an example.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ShadowSetting {
    /// The extra path to the far ear, in frames: the path difference over the speed of sound, times
    /// the sample rate, rounded.
    pub delay: Samples,
    /// The level of the far path compared with the near one.
    pub gain: ShadowGain,
}

/// Plays a two-ear recording on two loudspeakers so that each ear hears only its own channel.
///
/// Each ear normally hears both speakers: its own, and the far one a little later and quieter. That
/// is *crosstalk*. The canceller adds to each speaker a small inverted copy of the other, so the
/// unwanted sound cancels at the ear. It assumes a simple head, with one delay and one level for
/// all frequencies.
///
/// # Examples
///
/// An impulse for the left ear. Through the head, only the left ear hears it:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_spatial::{ShadowCanceller, ShadowGain, ShadowSetting};
/// use tutti_units::Samples;
///
/// let (d, g) = (3, 0.6f64); // the far ear: 3 frames late, at 0.6
/// let mut canceller = ShadowCanceller::<f64>::new(ShadowSetting {
///     delay: Samples::new(d),
///     gain: ShadowGain::new(g).unwrap(),
/// })
/// .unwrap();
///
/// let mut input = [0.0f64; 128]; // 64 frames of left, then 64 of right
/// input[0] = 1.0;
/// let mut feeds = [0.0f64; 128];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut feeds, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// canceller.process(&mut block).unwrap();
///
/// // What each ear hears: its own speaker, plus the other one `d` frames late and `g` as loud.
/// let far = |from: usize, n: usize| if n >= d { g * feeds[from + n - d] } else { 0.0 };
/// let left_ear = |n: usize| feeds[n] + far(64, n);
/// let right_ear = |n: usize| feeds[64 + n] + far(0, n);
/// assert!((left_ear(0) - 1.0).abs() < 1e-12);
/// assert!((1..40).all(|n| left_ear(n).abs() < 1e-12 && right_ear(n).abs() < 1e-12));
/// ```
///
/// # How it rings
///
/// Each cancelling pulse reaches the other ear too, and must be cancelled in turn. So one input
/// pulse makes a train of pulses, each `g` times smaller, `d` frames apart, switching between the
/// speakers. The canceller has no delay of its own, and [`tail`](Self::tail) says how long it
/// rings. Cutting the stream into blocks differently gives the same output.
///
/// # Bad input
///
/// A NaN or an infinity would circle for ever. The delay lines are cleared at the end of the block
/// whose output was not finite; the frames of that block stay as computed.
///
/// # Algorithm
///
/// This is the recursive crosstalk canceller of Atal and Schroeder. The paths to the ears are the 2
/// by 2 *plant*
///
/// ```text
/// C = [ 1        g z^-d ]
///     [ g z^-d   1      ]
/// ```
///
/// and its exact inverse, `[1, -g z^-d; -g z^-d, 1] / (1 - g² z^-2d)`, runs as the loop
///
/// ```text
/// v_L[n] = w_L[n] - g v_R[n - d]
/// v_R[n] = w_R[n] - g v_L[n - d]
/// ```
///
/// So `C v = w` exactly at every frequency. The loop is stable exactly when `g < 1`: its poles are
/// the roots of `z^2d = g²`, of radius `g^(1/d)`. With the `fft` feature, `CrosstalkFilters`
/// inverts a measured plant instead.
///
/// # Background
///
/// Atal and Schroeder, US patent 3,236,949, 1966, describes a feedback network of this kind, with a
/// loop of twice the interaural delay. The model and loop above are written out from the equations,
/// read from the patent's Google Patents page, whose equations and figure labels are partly
/// illegible.
#[derive(Clone, Debug)]
pub struct ShadowCanceller<F: Float> {
    gain: ShadowGain,
    delay: usize,
    /// The last `delay` frames of the left and the right feed, as rings read and written at
    /// `cursor`.
    left: Box<[F]>,
    right: Box<[F]>,
    cursor: usize,
}

impl<F: Float> ShadowCanceller<F> {
    /// The longest delay a canceller takes: 48,000 frames, a quarter second at 192 kHz.
    pub const MAX_DELAY: Samples = Samples::new(MAX_DELAY);

    /// Creates a silent canceller of the head model `setting`.
    ///
    /// See [`ShadowCanceller`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`ShadowDelayError`] for a delay of 0 frames or more than
    /// [`MAX_DELAY`](Self::MAX_DELAY). A far path with no delay would be a loop with no delay in
    /// it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_spatial::{ShadowCanceller, ShadowDelayError, ShadowGain, ShadowSetting};
    /// use tutti_units::Samples;
    ///
    /// let setting = ShadowSetting { delay: Samples::new(0), gain: ShadowGain::new(0.5).unwrap() };
    /// assert_eq!(
    ///     ShadowCanceller::<f32>::new(setting).unwrap_err(),
    ///     ShadowDelayError { delay: Samples::new(0) }
    /// );
    /// ```
    pub fn new(setting: ShadowSetting) -> Result<Self, ShadowDelayError> {
        let delay = setting.delay.get();
        if delay == 0 || delay > MAX_DELAY {
            return Err(ShadowDelayError {
                delay: setting.delay,
            });
        }
        Ok(Self {
            gain: setting.gain,
            delay,
            left: vec![F::ZERO; delay].into_boxed_slice(),
            right: vec![F::ZERO; delay].into_boxed_slice(),
            cursor: 0,
        })
    }

    /// Returns the head model it cancels.
    #[must_use]
    pub fn setting(&self) -> ShadowSetting {
        ShadowSetting {
            delay: Samples::new(self.delay),
            gain: self.gain,
        }
    }

    /// Silences the delay lines.
    pub fn reset(&mut self) {
        self.left.fill(F::ZERO);
        self.right.fill(F::ZERO);
        self.cursor = 0;
    }

    /// Returns the processing delay, which is none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the output keeps sounding after the input stops.
    ///
    /// The pulses fall by `g` every `delay` frames. The tail ends when all that remain add up to
    /// less than `floor` of the input's peak, even for an input of one sign, which adds them
    /// together. [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR) is the usual floor.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        let hops = ring_summed(self.gain.get(), floor).to_samples_ceil().get();
        Tail::Finite(Samples::new(
            hops.saturating_add(1).saturating_mul(self.delay),
        ))
    }

    /// Cancels the crosstalk of the stereo input of `block` into its output.
    ///
    /// This does not allocate. See [`ShadowCanceller`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the input or output is not stereo. Nothing is processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(ChannelCount::STEREO, ChannelCount::STEREO)?;
        // A gain just under 1 can round to 1 in `F`, a loop that never decays: it stays under 1.
        let below_one = F::ONE - F::EPSILON / F::lit(2.0);
        let g = F::from_design(self.gain.get()).min(below_one);
        let (input, mut output) = block.split();
        let (wl, wr) = (input.plane(0), input.plane(1));
        let mut finite = true;
        for n in 0..wl.len() {
            let (far_l, far_r) = (self.left[self.cursor], self.right[self.cursor]);
            let vl = wl[n] - g * far_r;
            let vr = wr[n] - g * far_l;
            self.left[self.cursor] = vl;
            self.right[self.cursor] = vr;
            self.cursor += 1;
            if self.cursor == self.delay {
                self.cursor = 0;
            }
            output.plane_mut(0)[n] = vl;
            output.plane_mut(1)[n] = vr;
            finite &= vl.is_finite() && vr.is_finite();
        }
        if !finite {
            self.reset();
        }
        Ok(())
    }
}

impl<F: Float> StatefulProcessor for ShadowCanceller<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        false
    }

    fn jump_to_target(&mut self) {}

    fn is_at_rest(&self) -> bool {
        self.left.iter().chain(&self.right).all(|&x| x == F::ZERO)
    }

    fn advance(&mut self, _frames: Samples) {
        // Done with its input, what goes round the loop is under the floor.
        Self::reset(self);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
