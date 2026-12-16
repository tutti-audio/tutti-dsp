//! The `tutti-dsp-dynamics` integration tests: the per-block paths run without allocating. The binary
//! installs `AllocDisabler`, so an allocation inside an `assert_no_alloc` closure aborts.

use assert_no_alloc::AllocDisabler;

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

mod dynamics;
mod filters;
mod loudness;

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};

/// The frames of a call: more than a chunk, and not a multiple of one.
pub const FRAMES: usize = 100;

/// Planar stereo input whose second channel carries a NaN, an infinity and loud frames.
pub fn stereo_input() -> Vec<f32> {
    let mut input: Vec<f32> = (0..2 * FRAMES)
        .map(|i| 0.9 * ((i * 37 % 101) as f32 / 50.0 - 1.0))
        .collect();
    input[FRAMES + 3] = f32::NAN;
    input[FRAMES + 40] = f32::INFINITY;
    input
}

/// A block over `input` and `output`, both planar stereo of `FRAMES` frames.
///
/// # Panics
///
/// If either slice is not `2 * FRAMES` long.
pub fn block<'a>(input: &'a [f32], output: &'a mut [f32]) -> Block<'a, f32> {
    Block::new(
        Planes::new(input, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(output, ChannelCount::STEREO).unwrap(),
    )
    .unwrap()
}
