//! The way down from the rate of a bowed string's loop to the sample rate: the half-bands of
//! `tutti-dsp-fir`, run a frame at a time.

use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::{ChannelCount, Float, MaxBlock, PlanesMut};
use tutti_dsp_fir::{Oversampler, Oversampling, OversamplingFactor};
use tutti_units::{Amplitude, Db, Latency, SampleRate, Samples, Tail};

/// The most frames of the loop in one of the sample rate.
const MOST: usize = OversamplingFactor::X8.get();

/// A down-sampler by a factor of 2, 4 or 8, fed the frames of the higher rate one output frame at a
/// time.
///
/// The half-bands alone delay by a whole number of higher-rate frames that is not a whole number of
/// output frames, so the input is delayed by the `pad` that makes it one.
#[derive(Clone, Debug)]
pub(crate) struct Decimator<F: Float> {
    oversampler: Oversampler<F>,
    factor: OversamplingFactor,
    /// The frames of the padding delay, under the factor, and its line.
    pad: usize,
    line: [F; MOST],
    at: usize,
    latency: Latency,
    /// The most the half-bands gain a peak: the sum of the magnitudes of their response.
    gain: Db,
    /// The output frames since one of a higher-rate frame that was not zero, up to `flush`.
    quiet: usize,
    /// The frames of silence that leave every delay line zero.
    flush: usize,
    /// The peak of the higher-rate frames of each of the last `flush` output frames, the oldest at
    /// `oldest`: no word in the half-bands or the padding comes from before them.
    peaks: Box<[f64]>,
    oldest: usize,
}

impl<F: Float> Decimator<F> {
    /// Designs and allocates the half-bands of `factor`.
    pub(crate) fn new(factor: OversamplingFactor) -> Self {
        // The half-bands are designed in proportion to the rate, so their taps and delays are the
        // same at every rate.
        let plan = Oversampling::new(factor)
            .plan(SampleRate::HZ_48000)
            .expect("the default half-bands can be designed at 48 kHz");
        let times = factor.get();
        // The half-bands' delay in higher-rate frames, a whole number.
        let delay =
            <f64 as tutti_units::Real>::round(plan.down_delay().get() * times as f64) as usize;
        let frames = delay.div_ceil(times);
        let one = MaxBlock::new(Samples::new(1)).expect("one frame is a block");
        let mut decimator = Self {
            oversampler: plan.oversampler(ChannelCount::MONO, one),
            factor,
            pad: frames * times - delay,
            line: [F::ZERO; MOST],
            at: 0,
            latency: Latency::new(Samples::new(frames)).expect("a half-band's delay is short"),
            gain: Db::new(0.0),
            quiet: 0,
            flush: 2 * frames + 2,
            peaks: vec![0.0; 2 * frames + 2].into_boxed_slice(),
            oldest: 0,
        };
        // An impulse at each phase of an output frame meets every tap of the response once.
        let mut sum = 0.0;
        for phase in 0..times {
            decimator.reset();
            for frame in 0..decimator.flush {
                let mut step = 0;
                let y = decimator.tick(|| {
                    let hit = frame == 0 && step == phase;
                    step += 1;
                    if hit { F::ONE } else { F::ZERO }
                });
                sum += Into::<f64>::into(y).abs();
            }
        }
        decimator.gain = Db::from_amplitude(
            Amplitude::new(sum).expect("a finite sum of magnitudes is an amplitude"),
        );
        decimator.reset();
        decimator
    }

    pub(crate) fn factor(&self) -> OversamplingFactor {
        self.factor
    }

    pub(crate) fn latency(&self) -> Latency {
        self.latency
    }

    pub(crate) fn gain(&self) -> Db {
        self.gain
    }

    /// The level the loop's output has to be under for the half-bands' to be under `level`.
    pub(crate) fn level_of_loop(&self, level: Amplitude) -> Amplitude {
        Amplitude::clamped(level.get() / self.gain.to_amplitude().get())
    }

    /// The tail of the output of a source whose own, in higher-rate frames, is `source`: its frames
    /// at the sample rate, and the second half of the half-bands' response.
    pub(crate) fn tail(&self, source: Tail) -> Tail {
        match source {
            Tail::None => Tail::Finite(self.latency.get()),
            Tail::Finite(frames) => Tail::Finite(Samples::new(
                frames
                    .get()
                    .div_ceil(self.factor.get())
                    .saturating_add(self.latency.get().get()),
            )),
            other => other,
        }
    }

    /// The tail of the output, from now, of a loop whose own, from now and to `level` (the floor
    /// less [`gain`](Self::gain), [`level_of_loop`](Self::level_of_loop)), is `source`.
    ///
    /// The output is a finite sum over the higher-rate frames the half-bands hold and those still
    /// to come, and `gain` is the sum of the magnitudes of its weights. So where the loop stays
    /// under `level` and every frame they hold is under it too, the output stays under the floor from
    /// now. Otherwise the half-bands run on, past the loop's figure, until every frame they hold is
    /// one from after it.
    pub(crate) fn drained_tail(&self, source: Tail, level: Amplitude) -> Tail {
        match source {
            Tail::None if self.holds_under(level) => Tail::None,
            Tail::None => Tail::Finite(Samples::new(self.flush)),
            Tail::Finite(frames) => Tail::Finite(Samples::new(
                frames
                    .get()
                    .div_ceil(self.factor.get())
                    .saturating_add(self.flush),
            )),
            other => other,
        }
    }

    /// The largest magnitude of the higher-rate frames the half-bands still read.
    pub(crate) fn peak(&self) -> f64 {
        self.peaks.iter().fold(0.0, |most, &peak| most.max(peak))
    }

    /// Whether no higher-rate frame the half-bands hold is above `level`. False for a NaN.
    fn holds_under(&self, level: Amplitude) -> bool {
        self.peaks.iter().all(|&peak| peak <= level.get())
    }

    /// One frame of the output from `factor` calls of `step`, each a frame at the higher rate.
    #[inline]
    pub(crate) fn tick(&mut self, mut step: impl FnMut() -> F) -> F {
        let one = Samples::new(1);
        let mut zero = true;
        let mut peak = 0.0_f64;
        {
            let mut high = self
                .oversampler
                .open(one)
                .expect("the oversampler is built for blocks of a frame");
            for y in high.plane_mut(0) {
                let mut x = step();
                zero &= x == F::ZERO;
                let magnitude = Into::<f64>::into(x).abs();
                // A NaN stays, so that no level is ever over it.
                if magnitude > peak || magnitude.is_nan() {
                    peak = magnitude;
                }
                if self.pad > 0 {
                    core::mem::swap(&mut x, &mut self.line[self.at]);
                    self.at = (self.at + 1) % self.pad;
                }
                *y = x;
            }
        }
        self.peaks[self.oldest] = peak;
        self.oldest = (self.oldest + 1) % self.flush;
        self.quiet = if zero {
            (self.quiet + 1).min(self.flush)
        } else {
            0
        };
        let mut out = [F::ZERO];
        self.oversampler
            .downsample(&mut PlanesMut::mono(&mut out))
            .expect("the output is the frame that was opened");
        out[0]
    }

    /// Whether every delay line holds zero, so that zeros in give zeros out.
    pub(crate) fn is_at_rest(&self) -> bool {
        self.quiet >= self.flush
    }

    pub(crate) fn reset(&mut self) {
        self.oversampler.reset();
        self.line = [F::ZERO; MOST];
        self.at = 0;
        self.quiet = self.flush;
        self.peaks.fill(0.0);
        self.oldest = 0;
    }
}

#[cfg(test)]
mod tests;
