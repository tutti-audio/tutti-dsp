use tutti_dsp_interpolation::{Ramp, lerp};
use tutti_units::Samples;

/// The frames of a block a glide is read over at once.
pub(super) const CHUNK: usize = 64;

/// `N` coefficients and the blend from the old ones to the new: coefficient `i` at step `k` of the
/// blend is `from[i] + (to[i] - from[i]) k / steps`. A new target starts from the blend where it
/// is.
#[derive(Clone, Debug)]
pub(super) struct Glide<const N: usize> {
    from: [f64; N],
    target: [f64; N],
    blend: Ramp<f64>,
    steps: Samples,
}

impl<const N: usize> Glide<N> {
    /// At rest on `values`.
    pub(super) fn new(values: [f64; N], steps: Samples) -> Self {
        Self {
            from: values,
            target: values,
            blend: Ramp::new(1.0).with_steps(steps),
            steps,
        }
    }

    /// Glides to `to` from where the blend is now. The target already set leaves it as it is.
    pub(super) fn retarget(&mut self, to: [f64; N]) {
        if to == self.target {
            return;
        }
        let t = self.blend.now();
        for (from, &old) in self.from.iter_mut().zip(&self.target) {
            *from = lerp(*from, old, t);
        }
        self.target = to;
        self.blend = Ramp::new(0.0).with_steps(self.steps);
        self.blend.retarget(1.0);
    }

    /// Moves the blend on by `frames` steps, as reading that many frames does.
    pub(super) fn advance(&mut self, frames: Samples) {
        self.blend.advance(frames);
    }

    /// Whether the blend has not yet reached the target.
    pub(super) fn is_moving(&self) -> bool {
        self.blend.is_moving()
    }

    /// Moves to the target now.
    pub(super) fn jump_to_target(&mut self) {
        self.from = self.target;
        self.blend = Ramp::new(1.0).with_steps(self.steps);
    }

    /// Takes `frames` steps of the blend and calls `each` with the chunks of them: the frame the
    /// chunk starts at, its blend per frame, and the two ends. Read in closed form, so any cut of a
    /// stream gives the same blend at the same frame.
    pub(super) fn chunks(
        &mut self,
        frames: Samples,
        mut each: impl FnMut(usize, &[f64], &[f64; N], &[f64; N]),
    ) {
        let blend = self.blend.block(frames);
        let total = frames.get();
        let mut t = [0.0; CHUNK];
        let mut start = 0;
        while start < total {
            let n = CHUNK.min(total - start);
            for (i, t) in t[..n].iter_mut().enumerate() {
                *t = blend.value_at(start + i);
            }
            each(start, &t[..n], &self.from, &self.target);
            start += n;
        }
    }
}
