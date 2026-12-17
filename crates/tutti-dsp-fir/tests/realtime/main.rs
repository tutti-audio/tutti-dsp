//! The `tutti-dsp-fir` integration tests: the per-block paths run without allocating. The binary
//! installs `AllocDisabler`, so an allocation inside an `assert_no_alloc` closure aborts.

use assert_no_alloc::AllocDisabler;

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

#[cfg(feature = "fft")]
mod convolver;
mod fir_filter;
#[cfg(feature = "fft")]
mod matrix_convolver;
mod oversampler;
