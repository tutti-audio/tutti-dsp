use tutti_buffers::{Block, Float, Planes};
use tutti_units::{Hz, PhaseIncrement, PhaseStep, Real, RunningPhase, SampleRate};

// What the reverbs share in how they cut a block.

/// The frames between steps of the control ramps: a reverb works once at the start of each chunk
/// (it takes a step of each ramp and sets its coefficients from them) and then runs the chunk's
/// frames with them fixed. Chunks are counted from the first frame since the last reset and not
/// from a call's edge, so the output does not depend on how the input is cut into blocks.
pub(crate) const CHUNK: usize = 32;

/// The length of the 20 ms ramp of a control, in chunks at `rate`: at least one.
pub(crate) fn ramp_chunks(rate: SampleRate) -> usize {
    (<f64 as Real>::round(0.02 * rate.get() / CHUNK as f64) as usize).max(1)
}

/// The phase of a modulation at `sweep`, `chunks` chunks after `phase`: the step of one chunk, in
/// `2^-64` cycles, times the count, wrapping at a cycle. The sum is of integers, so one call for
/// `n` chunks gives the bits of `n` calls for one, in constant time, and a new `sweep` goes on from
/// where the phase is.
///
/// The step is the `f64` increment `sweep * CHUNK / rate` cut to a whole count, under `2^-64`
/// cycles a chunk short of it, and the increment is within a part in `2^52` of its value. For a
/// `sweep` of up to 5 Hz at 8 kHz or more (an increment of at most 0.02) the phase after `2^40`
/// chunks (277 hours at 48 kHz) is within `1e-5` cycles of the exact one.
pub(crate) fn sweep_phase(
    phase: RunningPhase,
    sweep: Hz,
    rate: SampleRate,
    chunks: usize,
) -> RunningPhase {
    let step = PhaseStep::from(PhaseIncrement::new(sweep.get() * CHUNK as f64 / rate.get()));
    phase.wrapping_add(PhaseStep::new(step.get().wrapping_mul(chunks as u64)))
}

/// Where a reverb is in its chunk: how many frames of the current chunk it has already run.
///
/// It cuts a block into runs that never cross a chunk's edge, so that the reverb can work at the
/// start of each chunk wherever a call begins.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Chunks {
    /// Frames of the current chunk already run: 0 at a chunk's start.
    into: usize,
}

impl Chunks {
    /// A reverb at the start of a chunk.
    pub(crate) const fn new() -> Self {
        Self { into: 0 }
    }

    /// The frames to run until `starts` more chunks have begun: 0 for none.
    pub(crate) fn frames_until_start(&self, starts: usize) -> usize {
        let Some(after_first) = starts.checked_sub(1) else {
            return 0;
        };
        // A chunk begins with the first frame run in it.
        let first = (CHUNK - self.into) % CHUNK + 1;
        first.saturating_add(after_first.saturating_mul(CHUNK))
    }

    /// The frames of the current chunk already run.
    #[cfg(feature = "fft")]
    pub(crate) fn frames_run_of_chunk(&self) -> usize {
        self.into
    }

    /// Moves the count on by `frames` frames as running them would and returns how many chunk
    /// starts they cross: the number of times [`each`](Self::each) would call with `starts` true.
    pub(crate) fn advance(&mut self, frames: usize) -> usize {
        let first = if self.into == 0 { 0 } else { CHUNK - self.into };
        if frames <= first {
            // `frames == first` ends on the next chunk's edge: `% CHUNK` takes it to 0.
            self.into = (self.into + frames) % CHUNK;
            return 0;
        }
        let rest = frames - first;
        self.into = rest % CHUNK;
        // The frames after the first chunk's edge begin one chunk each, the last of them part-run.
        rest.div_ceil(CHUNK)
    }

    /// Calls `each(starts, into, run)` for each part of `block` that lies inside one chunk:
    /// `starts` is true for the part that begins a chunk, `into` is the frames of the chunk before
    /// it, and `run` is that part's sub-block ([`Block::slice_mut`]).
    pub(crate) fn each<F: Float>(
        &mut self,
        block: &mut Block<'_, F>,
        mut each: impl FnMut(bool, usize, &mut Block<'_, F>),
    ) {
        let frames = block.frames().get();
        let mut at = 0;
        while at < frames {
            let n = (CHUNK - self.into).min(frames - at);
            each(self.into == 0, self.into, &mut block.slice_mut(at..at + n));
            self.into = (self.into + n) % CHUNK;
            at += n;
        }
    }
}

/// `scale` times the sum of the input's channels, written to `out` (one frame of `out` for each
/// frame of `input`): the mean of the channels when `scale` is one over their count.
#[inline]
pub(crate) fn mix_down<F: Float>(input: &Planes<'_, F>, scale: F, out: &mut [F]) {
    out.fill(F::ZERO);
    for plane in input.iter() {
        for (o, &x) in out.iter_mut().zip(plane) {
            *o += x;
        }
    }
    for o in out {
        *o *= scale;
    }
}
