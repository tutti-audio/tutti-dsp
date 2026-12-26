# tutti-dsp-lti

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Ask a filter how much it boosts or cuts each frequency, its delay and how long it rings.

- One trait, `Lti`, that any linear filter can implement.
- The curve of an equalizer, the latency, the tail and bounds on the loudness.
- Small: it contains no filter and no processing.

## Example

```toml
[dependencies]
tutti-dsp-lti = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-buffers = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
num-complex = "0.4"
```

Each `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or the types do not match.

A low-pass that averages neighbouring samples, and what it reports:

```rust
use num_complex::Complex64;
use tutti_buffers::ChannelIndex;
use tutti_dsp_lti::{Lti, ResponseError};
use tutti_units::{Db, Hz, Latency, Samples, Tail};

struct Average {
    sample_rate: f64,
}

impl Lti for Average {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }
    fn tail(&self, _floor: Db) -> Tail {
        Tail::Finite(Samples::new(1)) // it remembers one sample
    }
    fn frequency_response(
        &self,
        output: ChannelIndex,
        frequencies: &[Hz],
        gain: &mut [Complex64],
    ) -> Result<(), ResponseError> {
        self.check_response(output, frequencies, gain)?;
        for (f, h) in frequencies.iter().zip(gain) {
            let w = std::f64::consts::TAU * f.get() / self.sample_rate;
            // (1 + e^(-jw)) / 2
            *h = Complex64::new(0.5 + 0.5 * w.cos(), -0.5 * w.sin());
        }
        Ok(())
    }
    fn spectral_radius(&self) -> Option<f64> {
        Some(0.0) // no feedback
    }
    fn l1_norm(&self) -> Option<f64> {
        Some(1.0) // never louder than its input
    }
}

fn main() -> Result<(), ResponseError> {
    let filter = Average { sample_rate: 48_000.0 };
    let output = ChannelIndex::new(0).unwrap();
    let mut gain = [Complex64::new(0.0, 0.0); 3];
    let frequencies = [Hz::new(0.0), Hz::new(12_000.0), Hz::new(24_000.0)];
    filter.frequency_response(output, &frequencies, &mut gain)?;
    // Bass passes, 12 kHz is 3 dB down, and the highest frequency is gone.
    assert!((gain[0].norm_sqr() - 1.0).abs() < 1e-12);
    assert!((gain[1].norm_sqr() - 0.5).abs() < 1e-12);
    assert!(gain[2].norm_sqr() < 1e-12);
    Ok(())
}
```

Filters that implement the trait are in [`tutti-dsp-fir`](https://github.com/tutti-audio/tutti-dsp/tree/main/crates/tutti-dsp-fir) and [`tutti-dsp-recursive-design`](https://github.com/tutti-audio/tutti-dsp/tree/main/crates/tutti-dsp-recursive-design).

The crate is `no_std` and builds for `wasm32-unknown-unknown`. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
