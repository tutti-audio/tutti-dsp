//! The `tutti-dsp-stft` integration tests: the phase vocoder runs without allocating. The binary
//! installs `AllocDisabler`, so an allocation or a free inside an `assert_no_alloc` closure aborts.

use assert_no_alloc::AllocDisabler;

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

mod no_alloc;
