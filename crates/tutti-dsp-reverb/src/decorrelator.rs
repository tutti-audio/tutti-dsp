use alloc::boxed::Box;
use alloc::vec::Vec;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::DelayLine;
use tutti_units::{Db, Latency, Real, SampleRate, Samples, Tail};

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

// After Alary, Politis and Valimaki, "Velvet-Noise Decorrelator" (2017): a sparse FIR on each
// channel whose taps are a [`VelvetNoise`] sequence under a decaying envelope.
//
// Tap `k` is `s_k e(m_k)` at the position `m_k`, with `e` falling 60 dB over the length, scaled by
// `1 / sqrt(sum e(m_k)^2)` so that white noise keeps its power: the energy gain `sum h^2` of a
// channel is exactly one, and the average of `|H|^2` over the spectrum with it. Each channel draws
// its own sequence from the seed (channel `c`'s is the `c`-th word of the seed's stream), and the
// zero-lag inner product `sum h_a[n] h_b[n]` of two channels' filters is the correlation of their
// outputs to one white input, which two sparse sequences keep low. The convolution visits only the
// nonzero taps.
/// Spreads a mono sound across the speakers, by filtering each channel a little differently.
///
/// Feed the same signal to every channel and the copies stop sounding like one point between the
/// speakers. Use it to widen a mono source. It adds no echoes you can pick out.
///
/// # Examples
///
/// One signal on both inputs comes out different on each:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_reverb::{Decorrelator, VelvetDensity, VelvetLength};
/// use tutti_units::SampleRate;
///
/// let mut wide = Decorrelator::<f32>::new(
///     ChannelCount::STEREO,
///     SampleRate::HZ_48000,
///     VelvetDensity::DEFAULT,
///     VelvetLength::DEFAULT,
///     1, // the seed: the same seed gives the same filters
/// )
/// .unwrap();
/// let input = [1.0f32; 2 * 64];
/// let mut output = [0.0f32; 2 * 64];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// wide.process(&mut block).unwrap();
/// assert_ne!(output[..64], output[64..]);
/// ```
///
/// # How it works
///
/// Each channel is filtered by its own [`VelvetNoise`], a sparse run of `+1` and `-1` impulses that
/// fades by 60 dB over its length. Each filter is scaled so that noise keeps its power.
///
/// It has no feedback, so a NaN or an infinity leaves after the length of the filter.
///
/// # Background
///
/// Alary, Politis and Valimaki, "Velvet-Noise Decorrelator" (2017).
#[derive(Clone, Debug)]
pub struct Decorrelator<F> {
    sequences: Vec<VelvetNoise>,
    channels: Box<[Channel<F>]>,
    width: ChannelCount,
    tail: Samples,
}

impl<F: Float> Decorrelator<F> {
    /// Creates a decorrelator of `width` channels at `rate`.
    ///
    /// Each channel gets a filter of `length` with `density` impulses a second. `seed` picks the
    /// random filters, and the same seed gives the same ones. It allocates, so call it while
    /// setting up.
    ///
    /// # Errors
    ///
    /// Returns [`VelvetNoiseError::DensityPastRate`] if `density` is above `rate`, which can happen
    /// only below 20 kHz. Keep the density at or under the rate if the rate is not fixed.
    ///
    /// See [`Decorrelator`](Self#examples) for an example.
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

    /// Returns channel `c`'s impulses, before fading and scaling, or `None` past the last channel.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_reverb::{Decorrelator, VelvetDensity, VelvetLength};
    /// use tutti_units::SampleRate;
    ///
    /// let wide = Decorrelator::<f32>::new(
    ///     ChannelCount::STEREO,
    ///     SampleRate::HZ_48000,
    ///     VelvetDensity::DEFAULT,
    ///     VelvetLength::DEFAULT,
    ///     1,
    /// )
    /// .unwrap();
    /// // 2,000 impulses a second for 50 ms.
    /// assert_eq!(wide.sequence(0).unwrap().pulses().len(), 100);
    /// assert!(wide.sequence(2).is_none());
    /// ```
    #[must_use]
    pub fn sequence(&self, c: usize) -> Option<&VelvetNoise> {
        self.sequences.get(c)
    }

    /// Returns zero.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long it rings after its input stops: just past the latest impulse.
    ///
    /// The sound ends in exact silence, so `floor` makes no difference.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        if self.channels.is_empty() {
            Tail::None
        } else {
            Tail::Finite(self.tail + Samples::new(1))
        }
    }

    /// Silences the filters.
    pub fn reset(&mut self) {
        for channel in &mut self.channels {
            channel.line.reset();
        }
    }

    /// Filters each input channel into the same channel of the output. It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's input or output is not the decorrelator's width.
    ///
    /// # Examples
    ///
    /// A mono block does not fit a stereo decorrelator:
    ///
    /// ```
    /// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_reverb::{Decorrelator, VelvetDensity, VelvetLength};
    /// use tutti_units::SampleRate;
    ///
    /// let mut wide = Decorrelator::<f32>::new(
    ///     ChannelCount::STEREO,
    ///     SampleRate::HZ_48000,
    ///     VelvetDensity::DEFAULT,
    ///     VelvetLength::DEFAULT,
    ///     1,
    /// )
    /// .unwrap();
    /// let input = [0.0f32; 64];
    /// let mut output = [0.0f32; 64];
    /// let mut block = Block::new(
    ///     Planes::mono(&input),
    ///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    /// )
    /// .unwrap();
    /// assert!(wide.process(&mut block).is_err());
    /// ```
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

impl<F: Float> StatefulProcessor for Decorrelator<F> {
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
        self.channels
            .iter()
            .all(|channel| channel.line.is_at_rest())
    }

    fn advance(&mut self, frames: Samples) {
        if frames != Samples::ZERO {
            for channel in &mut self.channels {
                channel.line.forget();
            }
        }
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
