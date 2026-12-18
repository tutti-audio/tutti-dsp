//! The `tutti-dsp-waveguide` integration tests: the per-sample and per-block paths run without
//! allocating. The binary installs `AllocDisabler`, so an allocation inside an `assert_no_alloc`
//! closure aborts.

use assert_no_alloc::AllocDisabler;

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

mod bowed_string;
mod clarinet;
mod karplus_strong;
mod pick;
mod waveguide_string;
