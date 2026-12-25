use alloc::boxed::Box;
use alloc::vec::Vec;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::DelayLine;
use tutti_units::{Latency, Real, SampleRate, Samples, Tail};

use crate::{VelvetDensity, VelvetLength, VelvetNoise, VelvetNoiseError};
use rand_core::{Rng, SeedableRng};
use rand_xoshiro::SplitMix64;

/// The outputs a channel computes together.
const SIDE_BY_SIDE: usize = 32;

/// One channel's sparse FIR: its line and the taps, `(frames back, gain)`.
#[derive(Clone, Debug)]
struct Channel<F> {
    line: DelayLine<F>,
    taps: Box<[(Samples, F)]>,
}

/// Makes the channels of a signal less alike, by filtering each channel with its own sparse random
/// filter. A mono signal fed through all the channels becomes a diffuse source.
///
/// After Alary, Politis and Valimaki, "Velvet-Noise Decorrelator" (2017): a sparse FIR on each
/// channel whose taps are a [`VelvetNoise`] sequence under a decaying envelope.
///
/// Tap `k` is `s_k e(m_k)` at the position `m_k`, with `e` falling 60 dB over the length, scaled by
/// `1 / sqrt(sum e(m_k)^2)` so that white noise keeps its power: the energy gain `sum h^2` of a
/// channel is exactly one, and the average of `|H|^2` over the spectrum with it. Each channel draws
/// its own sequence from the seed (channel `c`'s is the `c`-th word of the seed's stream), and the
/// zero-lag inner product `sum h_a[n] h_b[n]` of two channels' filters is the correlation of their
/// outputs to one white input, which two sparse sequences keep low. The convolution visits only the
/// nonzero taps.
///
/// A NaN or an infinity in the input leaves each line after its length: the filter has no loop to
/// latch it.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_reverb::{Decorrelator, VelvetDensity, VelvetLength};
/// use tutti_units::SampleRate;
///
/// let rate = SampleRate::HZ_48000;
/// let mut decorrelator = Decorrelator::<f32>::new(
///     ChannelCount::STEREO,
///     rate,
///     VelvetDensity::DEFAULT,
///     VelvetLength::DEFAULT,
///     1,
/// )
/// .unwrap();
/// let input = [1.0f32; 2 * 64];
/// let mut output = [0.0f32; 2 * 64];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// decorrelator.process(&mut block).unwrap();
/// // The two channels are filtered differently, so a mono input comes out different on each.
/// assert_ne!(output[..64], output[64..]);
/// assert!(decorrelator.tail().samples().is_some());
/// ```
#[derive(Clone, Debug)]
pub struct Decorrelator<F> {
    sequences: Vec<VelvetNoise>,
    channels: Box<[Channel<F>]>,
    width: ChannelCount,
    tail: Samples,
}

impl<F: Float> Decorrelator<F> {
    /// Creates a decorrelator of `width` channels at sample rate `rate`.
    ///
    /// Each channel gets its own velvet-noise filter of `length` at `density` impulses per second;
    /// `seed` selects the random sequences, and the same seed gives the same filters. Allocates, so call
    /// it when setting up and not from a real-time audio callback.
    ///
    /// **The density is at most the rate.** A velvet sequence has one impulse in each period of
    /// `rate / density` frames, so a density past the rate would put more than one impulse on a frame
    /// and the constructor refuses it; a density equal to the rate puts an impulse on every frame, which
    /// is a dense random-sign FIR and no longer sparse. [`VelvetDensity`] is at most 20 kHz, so the
    /// limit is met at a rate under 20 kHz: at 8 kHz the densest decorrelator is 8,000 impulses a
    /// second. A caller whose rate is not fixed keeps the density at or under the rate before it
    /// builds the [`VelvetDensity`].
    ///
    /// # Errors
    ///
    /// [`VelvetNoiseError::DensityPastRate`], as [`VelvetNoise::new`], when `density` is above `rate`.
    pub fn new(
        width: ChannelCount,
        rate: SampleRate,
        density: VelvetDensity,
        length: VelvetLength,
        seed: u64,
    ) -> Result<Self, VelvetNoiseError> {
        let mut seeds = SplitMix64::seed_from_u64(seed);
        let sequences = (0..width.count())
            .map(|_| VelvetNoise::new(density, length, rate, seeds.next_u64()))
            .collect::<Result<Vec<_>, _>>()?;
        let frames = length.get().get() * rate.get();
        let channels: Box<[Channel<F>]> = sequences
            .iter()
            .map(|s| {
                // The envelope falls 60 dB over the length: `10^(-3 m / frames)`.
                let envelope =
                    |m: Samples| <f64 as Real>::powf(10.0, -3.0 * m.get() as f64 / frames);
                let norm = 1.0
                    / <f64 as Real>::sqrt(
                        s.pulses()
                            .iter()
                            .map(|p| {
                                let e = envelope(p.position);
                                e * e
                            })
                            .sum::<f64>(),
                    );
                let last = s.pulses().last().map_or(Samples::ZERO, |p| p.position);
                Channel {
                    // A group's frames are pushed before its taps are read.
                    line: DelayLine::new(last + Samples::new(SIDE_BY_SIDE - 1)),
                    taps: s
                        .pulses()
                        .iter()
                        .map(|p| {
                            let gain = p.sign.get() * envelope(p.position) * norm;
                            (p.position, F::from_design(gain))
                        })
                        .collect(),
                }
            })
            .collect();
        let tail = sequences
            .iter()
            .filter_map(|s| s.pulses().last())
            .map(|p| p.position)
            .max()
            .unwrap_or(Samples::ZERO);
        Ok(Self {
            sequences,
            channels,
            width,
            tail,
        })
    }

    /// Channel `c`'s velvet sequence, before its envelope and scale.
    #[must_use]
    pub fn sequence(&self, c: usize) -> Option<&VelvetNoise> {
        self.sequences.get(c)
    }

    /// The processing latency: none, the first tap of a channel may sit at its first frame.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long it rings after its input stops: the latest impulse of any channel.
    #[must_use]
    pub fn tail(&self) -> Tail {
        if self.channels.is_empty() {
            Tail::None
        } else {
            Tail::Finite(self.tail + Samples::new(1))
        }
    }

    /// Back to silence.
    pub fn reset(&mut self) {
        for channel in &mut self.channels {
            channel.line.reset();
        }
    }

    /// Runs each input channel through its own filter into the same channel of the output. No
    /// allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the decorrelator's width.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        let (input, mut output) = block.split();
        for (c, channel) in self.channels.iter_mut().enumerate() {
            let (groups, rest) = output.plane_mut(c).as_chunks_mut::<SIDE_BY_SIDE>();
            let (inputs, last) = input.plane(c).as_chunks::<SIDE_BY_SIDE>();
            for (y, x) in groups.iter_mut().zip(inputs) {
                for &x in x {
                    channel.line.push(x);
                }
                // One tap at a time over every output of the group: each output adds its taps in
                // their order, as alone, and none waits on another's sum.
                let mut sums = [F::ZERO; SIDE_BY_SIDE];
                for &(back, gain) in &channel.taps {
                    let frames = channel.line.read_whole_chunk::<SIDE_BY_SIDE>(back);
                    for (sum, frame) in sums.iter_mut().zip(frames) {
                        *sum += gain * frame;
                    }
                }
                *y = sums;
            }
            for (y, &x) in rest.iter_mut().zip(last) {
                channel.line.push(x);
                *y = channel.taps.iter().fold(F::ZERO, |sum, &(back, gain)| {
                    sum + gain * channel.line.read_whole(back)
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
