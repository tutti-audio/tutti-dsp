//! The `tutti-dsp-synthesis` integration tests: the per-block paths (processing, retarget, restart, reset,
//! the envelope's stages) run without allocating. The binary installs `AllocDisabler`, so an
//! allocation inside an `assert_no_alloc` closure aborts.

use assert_no_alloc::AllocDisabler;

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

mod additive;
mod click;
mod envelope;
mod fm;
mod fof;
mod formant;
mod granular;
mod modal;
mod vosim;
#[cfg(feature = "fft")]
mod wavetable;
