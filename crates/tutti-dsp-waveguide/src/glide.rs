use tutti_dsp_interpolation::Ramp;
use tutti_units::Samples;

/// The frames between two redesigns of the loop on a glide.
const STEP: usize = 16;

/// The period of a string loop in frames, moving in a straight line to a target in a set number of
/// frames. The loop is redesigned for the period every [`STEP`] frames and on the last, so the
/// whole delay and the tuning all-pass follow a path of small steps; a period that holds still is
/// never redesigned.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Glide {
    ramp: Ramp<f64>,
    /// The frames before the ramp is at its target.
    left: usize,
    /// The frames until the next redesign, and the frames of the ramp it takes.
    until: usize,
    chunk: usize,
}

impl Glide {
    /// A period at rest at `period`.
    pub(crate) fn new(period: f64) -> Self {
        Self {
            ramp: Ramp::new(period),
            left: 0,
            until: 0,
            chunk: 0,
        }
    }

    /// Puts the period at `period` at once.
    pub(crate) fn jump(&mut self, period: f64) {
        *self = Self::new(period);
    }

    /// Starts moving from `from` to `to` in `frames`; none jumps to `to`.
    pub(crate) fn start(&mut self, from: f64, to: f64, frames: Samples) {
        if frames.get() == 0 || from == to {
            self.jump(to);
            return;
        }
        let mut ramp = Ramp::new(from);
        ramp.retarget_in(to, frames);
        let chunk = frames.get().min(STEP);
        *self = Self {
            ramp,
            left: frames.get(),
            until: chunk,
            chunk,
        };
    }

    /// Returns whether the period is on its way to a target.
    pub(crate) fn is_moving(&self) -> bool {
        self.left > 0
    }

    /// Steps one frame; when a redesign is due, returns the period to design for.
    #[inline]
    pub(crate) fn tick(&mut self) -> Option<f64> {
        if self.left == 0 {
            return None;
        }
        self.until -= 1;
        if self.until > 0 {
            return None;
        }
        self.ramp.advance(Samples::new(self.chunk));
        self.left -= self.chunk;
        self.chunk = self.left.min(STEP);
        self.until = self.chunk;
        Some(self.ramp.now())
    }

    /// Moves on by `frames` as that many [`tick`](Self::tick)s do, bit for bit, in constant time,
    /// and returns the period of the last redesign they reached, if any: the redesigns before it are
    /// not returned, and a caller that has nothing to keep between them designs for that one alone.
    pub(crate) fn advance(&mut self, frames: usize) -> Option<f64> {
        if self.left == 0 {
            return None;
        }
        if frames < self.until {
            self.until -= frames;
            return None;
        }
        // Past the redesign that is due, then over the whole steps that follow it, or over all that
        // is left. The ramp counts its steps, so one call takes them all.
        let past = frames - self.until;
        let after = self.left - self.chunk;
        let steps = if past >= after {
            after
        } else {
            past - past % STEP
        };
        self.ramp.advance(Samples::new(self.chunk + steps));
        self.left = after - steps;
        self.chunk = self.left.min(STEP);
        self.until = self.chunk.saturating_sub(past - steps);
        Some(self.ramp.now())
    }
}

#[cfg(test)]
mod tests;
