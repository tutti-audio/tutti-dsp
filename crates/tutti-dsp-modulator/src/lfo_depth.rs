// `LfoDepth`: the LFO and the depth ramp that [`Tremolo`](crate::Tremolo) and
// [`AutoPan`](crate::AutoPan) swing a gain or a position with.

use tutti_buffers::Float;
use tutti_dsp_interpolation::{Modulation, Ramp};
use tutti_dsp_oscillator::{Lfo, LfoWave};
use tutti_units::{Bipolar, Hz, SampleRate, Samples};

use crate::per_frame::{CHUNK, LastOffset};

/// `rate` in the LFO's domain: at most half the sample rate either way.
fn domain(rate: Hz, sample_rate: SampleRate) -> Hz {
    let most = sample_rate.get() / 2.0;
    Hz::new(rate.get().clamp(-most, most))
}

/// An [`Lfo`] and a depth on a [`Ramp`]; each effect reads `depth * lfo` a frame in its own way.
#[derive(Clone, Debug)]
pub(crate) struct LfoDepth {
    sample_rate: SampleRate,
    /// The rate of the controls, which the LFO runs at between the calls that move it by offsets.
    rate: Hz,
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
        let start = domain(Hz::finite(rate.get()).unwrap_or(Hz::ZERO), sample_rate);
        let mut this = Self {
            sample_rate,
            rate: start,
            lfo: Lfo::new(wave, start, sample_rate),
            depth: Ramp::new(depth.get()).with_steps(steps),
        };
        this.retarget(rate, depth);
        this.jump_to_target();
        this
    }

    /// The LFO keeps its phase and runs at `rate` from here, unless `rate` is not finite, and the
    /// depth moves in a line to `depth`. A depth equal to the target leaves the ramp as it is.
    pub(crate) fn retarget(&mut self, rate: Hz, depth: Bipolar) {
        if rate.get().is_finite() {
            self.rate = domain(rate, self.sample_rate);
            self.lfo.retarget(self.rate, self.sample_rate);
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

    /// Runs `frames` frames with each frame's rate and depth moved by its offsets: `swing(d, u)` of
    /// the frame's depth `d` and wave `u`, computed once, in frame order, a chunk at a time, and
    /// given to `apply` with the chunk's first frame. The rate offset moves the LFO's step for
    /// that frame on, and the depth offset is added to the ramped depth, clamped into `-1..=1`.
    pub(crate) fn driven<F: Float, V: Copy + Default>(
        &mut self,
        rate: &Modulation<'_, F>,
        depth: &Modulation<'_, F>,
        frames: Samples,
        swing: impl Fn(f64, f64) -> V,
        mut apply: impl FnMut(usize, &[V]),
    ) {
        let n = frames.get();
        let ramp = self.depth.block(frames);
        let base = self.rate.get();
        let mut lfo = self.lfo;
        let mut last = LastOffset::new();
        let mut chunk = [V::default(); CHUNK];
        for start in (0..n).step_by(CHUNK) {
            let chunk = &mut chunk[..CHUNK.min(n - start)];
            for (i, out) in (start..).zip(chunk.iter_mut()) {
                if last.moved_to(rate.offset(i)) {
                    // The LFO keeps the step under half a cycle a frame, which is the clamp.
                    lfo.retarget(Hz::new(rate.apply(base, i)), self.sample_rate);
                }
                let d = Bipolar::clamped(depth.apply(ramp.value_at(i), i)).get();
                *out = swing(d, lfo.value().get());
                lfo.advance(Samples::new(1));
            }
            apply(start, chunk);
        }
        // Back to the control's step: `advance` and the loop with no signal run at it.
        lfo.retarget(self.rate, self.sample_rate);
        self.lfo = lfo;
    }

    /// Puts the LFO back at the start of its wave; the depth keeps its target.
    pub(crate) fn locate(&mut self, cycles: f64) {
        self.lfo.locate(cycles);
    }

    pub(crate) fn restart(&mut self) {
        self.lfo.restart();
    }
}
