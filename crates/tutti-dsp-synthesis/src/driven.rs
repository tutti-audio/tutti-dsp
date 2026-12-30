use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Lerp, Ramp};
use tutti_dsp_section::{Filter, Section};
use tutti_units::{Db, Samples, Tail};

/// The frames between two designs of a bank that a signal drives.
pub(crate) const STRIDE: u64 = 8;

/// How the sections of a bank are made from its controls and the offset of a signal.
pub(crate) trait Body {
    type Sections: Section;
    type Controls: Lerp + Copy + PartialEq + core::fmt::Debug;
    type Offset: Copy + core::fmt::Debug;

    fn design(&self, controls: &Self::Controls, offset: Option<Self::Offset>) -> Self::Sections;
}

/// A [`Filter`] over the sections of a [`Body`] whose controls a signal may move.
///
/// Without a signal a retarget ramps the coefficients, as [`Filter`] does. With one, the offset is
/// read at the frames that are a multiple of [`STRIDE`], counted from the start over every frame
/// processed and skipped, and the sections of that frame are designed from the controls as they
/// ramp plus the offset, and run up to the next such frame. So the output does not depend on where
/// the stream is cut into blocks.
#[derive(Clone, Debug)]
pub(crate) struct Driven<B: Body> {
    pub(crate) body: B,
    filter: Filter<B::Sections>,
    controls: Ramp<B::Controls>,
    frame: u64,
    /// The offset of the stride in progress, where it moves anything.
    offset: Option<B::Offset>,
    /// Whether the sections are a design of the stride rather than the filter's own ramp.
    driven: bool,
}

impl<B: Body> Driven<B> {
    pub(crate) fn new(body: B, width: ChannelCount, controls: B::Controls, steps: Samples) -> Self {
        let mut filter = Filter::new(width, body.design(&controls, None), steps);
        filter.jump_to_target();
        Self {
            body,
            filter,
            controls: Ramp::new(controls).with_steps(steps),
            frame: 0,
            offset: None,
            driven: false,
        }
    }

    pub(crate) fn width(&self) -> ChannelCount {
        self.filter.width()
    }

    pub(crate) fn retarget(&mut self, to: B::Controls) {
        self.controls.retarget(to);
        if !self.driven {
            self.filter.retarget(self.body.design(&to, None));
        }
    }

    pub(crate) fn jump_to_target(&mut self) {
        self.controls.jump_to_target();
        self.run(self.controls.target());
        self.driven = self.offset.is_some();
    }

    /// Silences the filters and ends the ramps, at the settings last asked for.
    pub(crate) fn reset(&mut self) {
        self.offset = None;
        self.driven = false;
        self.controls.jump_to_target();
        self.run(self.controls.target());
        self.filter.reset();
    }

    pub(crate) fn is_ramping(&self) -> bool {
        self.controls.is_moving()
    }

    pub(crate) fn is_at_rest(&self) -> bool
    where
        <B::Sections as Section>::State: PartialEq,
    {
        self.filter.is_at_rest()
    }

    pub(crate) fn tail(&self, floor: Db) -> Tail {
        if self.driven {
            return Tail::Unknown;
        }
        self.filter.tail(floor)
    }

    /// Runs the design of `controls` and the stride's offset from the next frame.
    fn run(&mut self, controls: B::Controls) {
        self.filter
            .retarget(self.body.design(&controls, self.offset));
        self.filter.jump_to_target();
    }

    pub(crate) fn advance(&mut self, frames: Samples) {
        let n = frames.get() as u64;
        if n == 0 {
            return;
        }
        self.filter.advance(frames);
        let controls = self.controls.block(frames);
        let last = (self.frame + (n - 1)) / STRIDE * STRIDE;
        // The frames skipped had no offset; the design left is that of the last stride entered.
        if last >= self.frame {
            self.offset = None;
            if self.driven {
                let at = (last - self.frame) as usize;
                self.run(controls.value_at(at));
                self.driven = at < controls.blended().get();
            }
        }
        self.frame += n;
    }
}

impl<B: Body> Driven<B>
where
    B::Sections: Section,
    <B::Sections as Section>::Sample: Float,
{
    /// Filters one block. `read` gives the offset of a frame of the block, where it moves
    /// anything, and `still` says that no frame of the block has one. The caller has checked the
    /// signal's length.
    pub(crate) fn process(
        &mut self,
        still: bool,
        read: impl Fn(usize) -> Option<B::Offset>,
        block: &mut Block<'_, <B::Sections as Section>::Sample>,
    ) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let frames = block.frames();
        let n = frames.get();
        let controls = self.controls.block(frames);
        if still && !self.driven && self.offset.is_none() {
            self.filter.process(block)?;
        } else {
            let mut at = 0;
            while at < n {
                let phase = (self.frame.wrapping_add(at as u64) % STRIDE) as usize;
                if phase == 0 {
                    self.offset = read(at);
                    if self.offset.is_some() || self.driven {
                        self.run(controls.value_at(at));
                        self.driven = self.offset.is_some() || at < controls.blended().get();
                    }
                }
                let end = n.min(at + (STRIDE as usize - phase));
                self.filter.process(&mut block.slice_mut(at..end))?;
                at = end;
            }
        }
        self.frame = self.frame.wrapping_add(n as u64);
        Ok(())
    }
}
