//! The `tutti-dsp-paging` integration tests: the calls made while playing allocate nothing. The
//! binary installs `AllocDisabler`, so an allocation inside an `assert_no_alloc` closure aborts.

use assert_no_alloc::AllocDisabler;

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

mod late;
mod paging;
mod window;
