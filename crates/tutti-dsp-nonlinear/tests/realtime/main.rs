//! The `tutti-dsp-nonlinear` integration tests: the per-sample and per-block paths run without
//! allocating. The binary installs `AllocDisabler`, so an allocation inside an `assert_no_alloc`
//! closure aborts.

use assert_no_alloc::AllocDisabler;

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

mod diode_clipper;
mod hysteresis;
mod solvers;
mod tube_stage;
mod waveshaper;

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};

/// A stereo block over `input` and `output`, `frames` each.
fn stereo<'a>(input: &'a [f32], output: &'a mut [f32]) -> Block<'a, f32> {
    Block::new(
        Planes::new(input, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(output, ChannelCount::STEREO).unwrap(),
    )
    .unwrap()
}
