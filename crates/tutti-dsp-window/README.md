# tutti-dsp-window

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Window functions, which fade the edges of a block of samples before you analyse or filter it.

- Hann, Hamming, Blackman, Blackman-Harris, Nuttall and flat-top windows.
- Kaiser windows, with the leakage chosen in decibels.
- Tukey and Gaussian windows.
- Slepian (DPSS) tapers, for steadier spectrum estimates.

## Example

```toml
[dependencies]
tutti-dsp-window = { git = "https://github.com/tutti-audio/tutti-dsp" }
```

Fade a block before measuring its spectrum:

```rust
use tutti_dsp_window::{CosineWindow, Window};

fn main() {
    let mut block = [1.0f64; 8];
    for (sample, weight) in block.iter_mut().zip(CosineWindow::HANN.coefficients(8)) {
        *sample *= weight;
    }

    // The ends are silent, the middle is untouched, and the mean is half of what it was.
    assert!(block[0].abs() < 1e-15);
    assert!((block[4] - 1.0).abs() < 1e-15);
    assert!((block.iter().sum::<f64>() / 8.0 - 0.5).abs() < 1e-15);
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-window/src/lib.rs) says which window to use for what. Build it with `cargo doc --open -p tutti-dsp-window`.

The crate is `no_std` (with `alloc`). The optional `serde` feature saves and loads windows. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
