//! The `tutti-dsp-splice` integration tests: the per-block calls allocate nothing. The binary
//! installs `AllocDisabler`, so an allocation inside an `assert_no_alloc` closure aborts.

use assert_no_alloc::AllocDisabler;

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

mod splice;
