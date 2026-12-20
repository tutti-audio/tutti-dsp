// `LfoDepth`: the LFO and the depth ramp that [`Tremolo`](crate::Tremolo) and
// [`AutoPan`](crate::AutoPan) swing a gain or a position with.

use tutti_dsp_interpolation::Ramp;
use tutti_dsp_oscillator::{Lfo, LfoWave};
use tutti_units::{Bipolar, Hz, SampleRate, Samples};

/// An [`Lfo`] and a depth on a [`Ramp`]; each effect reads `depth * lfo` a frame in its own way.
#[derive(Clone, Debug)]
pub(crate) struct LfoDepth {
    sample_rate: SampleRate,
    pub(crate) lfo: Lfo,
    pub(crate) depth: Ramp<f64>,
}

impl LfoDepth {
    /// The LFO of `wave` at `rate` (a rate that is not finite is none) and the depth `depth`, which
    /// a later [`retarget`](Self::retarget) moves to in `steps` frames.
    pub(crate) fn new(
        sample_rate: SampleRate,
        wave: LfoWave,
        rate: Hz,
        depth: Bipolar,
        steps: Samples,
    ) -> Self {
        let mut this = Self {
            sample_rate,
            lfo: Lfo::new(
                wave,
                Hz::finite(rate.get()).unwrap_or(Hz::ZERO),
                sample_rate,
            ),
            depth: Ramp::new(depth.get()).steps(steps),
        };
        this.retarget(rate, depth);
        this.jump_to_target();
        this
    }

    /// The LFO keeps its phase and runs at `rate` from here, unless `rate` is not finite, and the
    /// depth moves in a line to `depth`. A depth equal to the target leaves the ramp as it is.
    pub(crate) fn retarget(&mut self, rate: Hz, depth: Bipolar) {
        if rate.get().is_finite() {
            self.lfo.retarget(rate, self.sample_rate);
        }
        self.depth.retarget(depth.get());
    }

    /// Moves the depth to its target at once.
    pub(crate) fn jump_to_target(&mut self) {
        self.depth.jump_to_target();
    }

    /// Moves the LFO and the depth ramp on by `frames` frames, as `frames` frames of processing
    /// would, in constant time.
    pub(crate) fn advance(&mut self, frames: Samples) {
        self.lfo.advance(frames);
        self.depth.advance(frames);
    }

    /// Puts the LFO back at the start of its wave; the depth keeps its target.
    pub(crate) fn reset(&mut self) {
        self.lfo.reset();
    }
}
