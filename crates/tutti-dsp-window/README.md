# tutti-dsp-window

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Spectrum analysis windows (Julius O. Smith, *Spectral Audio Signal Processing*, chapter 4): the generalized cosine family (rectangular, Hann, Hamming, Blackman, Blackman-Harris, Nuttall, flat-top) as one type at different coefficients, the Tukey window (a rectangle at a taper fraction of 0, Hann at 1), the Gaussian window with its range-checked width `GaussianSigma`, the Kaiser window with its range-checked shape `KaiserBeta` and the `kaiser_beta` design formula, and `Dpss`, a set of Slepian tapers with their concentrations (not a `Window`: a taper is a vector of samples). A `Window` is a function of a position in `[0, 1)`; its coefficients, its coherent gain (the mean of the window) and the overlap at which its squares add to a constant are derived from it. The cosine windows are the periodic forms, so a table of them tiles.

```rust
use tutti_dsp_window::{CosineWindow, Window};

let hann = CosineWindow::HANN.coefficients(8);
assert!(hann[0].abs() < 1e-15);
assert!((hann[4] - 1.0).abs() < 1e-15);
assert_eq!(CosineWindow::HANN.cola_overlap(), 4);
```

The crate is `no_std` (with `alloc` for the coefficients), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units) only. `tutti-units` is a git dependency pinned by revision until it is on crates.io.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of the Gaussian, Tukey and Kaiser windows and their range-checked values. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
