# tutti-dsp-lti

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

The queries of a linear time-invariant (LTI) system (the frequency response after Julius O. Smith, *Introduction to Digital Filters*): the frequency response `H(e^jw)` of an output, a bound on the spectral radius (the largest pole magnitude), the l1 and H-infinity norms, stability, and the latency and tail a processor reports. A response exists only for a system that is linear and commutes with the unit delay; a nonlinear processor implements `Lti` for its small-signal model.

```rust
use num_complex::Complex64;
use tutti_buffers::ChannelIndex;
use tutti_dsp_lti::{Lti, ResponseError};
use tutti_units::{Db, Hz, Latency, Tail};

struct Half;

impl Lti for Half {
    fn latency(&self) -> Latency { Latency::ZERO }
    fn tail(&self, _floor: Db) -> Tail { Tail::None }
    fn frequency_response(&self, output: ChannelIndex, frequencies: &[Hz], gain: &mut [Complex64]) -> Result<(), ResponseError> {
        self.check_response(output, frequencies, gain)?;
        gain.fill(Complex64::new(0.5, 0.0));
        Ok(())
    }
    fn spectral_radius(&self) -> Option<f64> { Some(0.0) }
    fn l1_norm(&self) -> Option<f64> { Some(0.5) }
}

assert!(Half.is_stable());
```

The crate is `no_std`, has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers) (the channel types), `num-complex` and `thiserror`. Both tutti crates are git dependencies pinned by revision until they are on crates.io.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
