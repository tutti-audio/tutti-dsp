//! The `tutti-dsp-lti` integration tests: the provided methods of `Lti` run without allocating.
//! The binary installs `AllocDisabler`, so an allocation inside an `assert_no_alloc` closure
//! aborts.

use assert_no_alloc::AllocDisabler;

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

mod no_alloc;
