//! The `tutti-dsp-time-varying-delay` integration tests: the per-block paths run without allocating.
//! The binary installs `AllocDisabler`, so an allocation inside an `assert_no_alloc` closure aborts.

use assert_no_alloc::AllocDisabler;

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

mod modulated_delay;
mod phaser;
