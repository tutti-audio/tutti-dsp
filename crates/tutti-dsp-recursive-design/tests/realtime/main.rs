//! The `tutti-dsp-recursive-design` integration tests: the designs and the filters they make run
//! without allocating. The binary installs `AllocDisabler`, so an allocation inside an
//! `assert_no_alloc` closure aborts.

use assert_no_alloc::AllocDisabler;

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

mod cascade;
mod crossover;
mod oversampler;
