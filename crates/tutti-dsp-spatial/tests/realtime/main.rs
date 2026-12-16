//! The `tutti-dsp-spatial` integration tests: the per-block paths run without allocating. The binary
//! installs `AllocDisabler`, so an allocation inside an `assert_no_alloc` closure aborts.

use assert_no_alloc::AllocDisabler;

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

mod ambisonic;
mod distance;
#[cfg(feature = "fft")]
mod hrtf;
mod layout;
#[cfg(feature = "fft")]
mod matrix_convolver;
mod stereo;
