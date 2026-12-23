//! The reverbs process, retarget, reset and answer their tails without allocating. The binary
//! installs `AllocDisabler`, so an allocation inside an `assert_no_alloc` closure aborts.

use assert_no_alloc::AllocDisabler;

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

mod fdn_reverb;
mod freeverb;
mod plate_reverb;
#[cfg(feature = "fft")]
mod shimmer;
mod spring_reverb;
mod stages;
