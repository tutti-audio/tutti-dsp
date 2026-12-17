//! The `tutti-dsp-analog-filter` integration tests: the per-block and per-sample paths run without
//! allocating. The binary installs `AllocDisabler`, so an allocation inside an `assert_no_alloc`
//! closure aborts.

use assert_no_alloc::AllocDisabler;

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

mod ladder;
mod sallen_key_and_saturated_svf;
