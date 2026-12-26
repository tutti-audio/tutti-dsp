use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::ring_summed;
use tutti_units::{Latency, Samples, Tail, Unit};

/// The gain of the far path of a head's shadow, `0 <= g < 1`: the level at which the sound of one
/// speaker reaches the far ear relative to the near ear. `g < 1` is what makes the canceller
/// stable.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::ShadowGain;
///
/// assert_eq!(ShadowGain::new(1.0), None);
/// assert_eq!(ShadowGain::new(-0.1), None);
/// assert_eq!(ShadowGain::new(0.7).unwrap().get(), 0.7);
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

/// A [`ShadowCanceller`] built with a delay it cannot run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("a delay of {delay} frames is not in 1..={max}", delay = delay.get(), max = ShadowCanceller::<f32>::MAX_DELAY.get())]
pub struct ShadowDelayError {
    /// The delay given.
    pub delay: Samples,
}

/// The two parameters of the plant a [`ShadowCanceller`] inverts.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ShadowSetting {
    /// The extra path of the far ear, in frames: the path difference over the speed of sound, times
    /// the rate, rounded.
    pub delay: Samples,
    /// The level of the far path against the near one.
    pub gain: ShadowGain,
}

/// The recursive canceller of a symmetric head-shadow plant: loudspeaker feeds that make a binaural
/// pair arrive at the ears alone.
///
/// Two loudspeakers listened to by one listener reach each ear by two paths, the near one and the
/// far one across the head. A binaural signal played over them is smeared by the far paths. Writing
/// the ears' signals `w = C v` for the loudspeaker feeds `v` and the 2 by 2 plant `C` (the path of
/// speaker `j` to ear `i` in row `i`, column `j`), a canceller is a matrix `K` placed ahead of the
/// loudspeakers so that `C K` is a delay of the identity. This is the recursive form, the exact
/// inverse of the symmetric plant of a head's shadow: a delay and a gain on each side. With the
/// `fft` feature, `CrosstalkFilters` is the regularised inversion of a measured plant, as the
/// impulse responses a `MatrixConvolver` runs.
///
/// The recursive crosstalk canceller of Atal and Schroeder is the exact inverse of the plant
///
/// ```text
/// C = [ 1        g z^-d ]
///     [ g z^-d   1      ]
/// ```
///
/// in which each speaker reaches the far ear `d` frames later and `g` as loud. Its inverse is
/// `C⁻¹ = [1, -g z^-d; -g z^-d, 1] / (1 - g² z^-2d)`, which is run as the loop
///
/// ```text
/// v_L[n] = w_L[n] - g v_R[n - d]
/// v_R[n] = w_R[n] - g v_L[n - d]
/// ```
///
/// of one delay and one gain on each side: each speaker's feed also carries the cancelling pulse of
/// the other's, and that pulse is cancelled in its turn, so a pulse is followed by a train of
/// pulses `g` times smaller every `d` frames, alternating between the speakers. The patent of Atal
/// and Schroeder (US 3,236,949, 1966; read as the text of its Google Patents page, whose equations
/// and figure labels are partly illegible) describes a feedback network of this kind, with a loop
/// of twice the interaural delay; the model plant and the loop above are written out here from the
/// equations, not copied from the patent's figure. The loop is stable exactly when `g < 1`: its
/// poles are the roots of `z^2d = g²`, of radius `g^(1/d)`.
///
/// `C v` of the canceller's output `v` is its input `w` exactly, so `C K` is the identity at every
/// frequency, not at some design frequencies. The model is the symmetric shadow of a head with no
/// frequency dependence: a measured plant is `CrosstalkFilters` (with the `fft` feature).
///
/// A canceller allocates when it is built and nothing after that. Input is stereo, left then
/// right. It has no latency and rings for the loop's decay: [`tail`](Self::tail). A NaN or an
/// infinity in the input would circle the loop for ever; the delay lines are cleared at the end of
/// the block that produced a non-finite output, and the frames of that block are as they were
/// computed. Any cut of the stream into blocks renders the same bits.
///
/// # Examples
///
/// The canceller followed by the plant it inverts returns the input:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_spatial::{ShadowCanceller, ShadowGain, ShadowSetting};
/// use tutti_units::Samples;
///
/// let (d, g) = (3usize, 0.6f64);
/// let mut canceller = ShadowCanceller::<f64>::new(ShadowSetting {
///     delay: Samples::new(d),
///     gain: ShadowGain::new(g).unwrap(),
/// })
/// .unwrap();
/// let mut left = [0.0f64; 64];
/// left[0] = 1.0; // an impulse in the left ear's signal
/// let input: Vec<f64> = left.iter().copied().chain([0.0; 64]).collect();
/// let mut feeds = vec![0.0f64; 128];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut feeds, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// canceller.process(&mut block).unwrap();
/// // The plant: each ear hears its own speaker plus the other's, `g` as loud, `d` frames late.
/// let ear_left = |n: usize| feeds[n] + if n >= d { g * feeds[64 + n - d] } else { 0.0 };
/// let ear_right = |n: usize| feeds[64 + n] + if n >= d { g * feeds[n - d] } else { 0.0 };
/// assert!((ear_left(0) - 1.0).abs() < 1e-12);
/// assert!((1..40).all(|n| ear_left(n).abs() < 1e-12 && ear_right(n).abs() < 1e-12));
/// ```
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
    /// The longest delay a canceller takes.
    pub const MAX_DELAY: Samples = Samples::new(MAX_DELAY);

    /// A silent canceller of the plant `setting`.
    ///
    /// # Errors
    ///
    /// [`ShadowDelayError`] for a delay of no frames or more than [`MAX_DELAY`](Self::MAX_DELAY): a
    /// plant with no delay on the far path has a loop with no delay in it.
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

    /// The plant it inverts.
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

    /// The processing latency: none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the output rings after the input stops: the pulses fall by `g` every `delay`
    /// frames, until all that remain sum to [`TAIL_FLOOR`] of the input's peak (a feed holds a
    /// pulse of each delay, and the input of one sign to all of them adds them: the sum of the
    /// pulses past the `n`th is `g^n / (1 - g)`).
    #[must_use]
    pub fn tail(&self) -> Tail {
        let hops = ring_summed(self.gain.get(), TAIL_FLOOR)
            .to_samples_ceil()
            .get();
        Tail::Finite(Samples::new(
            hops.saturating_add(1).saturating_mul(self.delay),
        ))
    }

    /// Cancels the crosstalk of the stereo block's input into its output. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not stereo. Nothing is processed then.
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

#[cfg(test)]
mod tests;
