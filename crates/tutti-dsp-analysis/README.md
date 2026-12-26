# tutti-dsp-analysis

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Features of audio: the shape of a magnitude spectrum (centroid, bandwidth, flatness, crest, slope, rolloff), onset novelty between two spectra (flux, distance, high-frequency content), the vertex of a spectral peak (parabolic interpolation), the median and local maxima of a curve, a block's RMS level, log-frequency, Bark and ERB-rate band edges, the mel filterbank, the DCT-II and MFCC, linear prediction (Levinson-Durbin, reflection coefficients and the spectral envelope), the constant-Q transform (the sparse kernel of Brown and Puckette), Viterbi decoding of a state path, beat tracking over a novelty curve (a `Series` from `tutti-spectrum`, one value per frame, so a block of audio samples is not taken for it), onset peak picking and tempo estimation over the same curve, the stereo reading of a block and the mean products behind it (which a smoothing meter sums), silence regions, the outline of a waveform for drawing it at any zoom, and (with the `fft` feature) the circular cross-correlation, GCC-PHAT alignment of a take against a reference, and the real and complex cepstrum. Spectra are typed `Spectrum` frames from `tutti-spectrum`, so a pitch-class frame cannot be passed where bins are expected, and two spectra of different widths are an error, not a comparison of the shorter part.

```rust
use tutti_dsp_analysis::spectral_centroid;
use tutti_spectrum::Spectrum;
use tutti_units::Hz;

let mut magnitudes = [0.0f32; 64];
magnitudes[10] = 2.0;
assert_eq!(spectral_centroid(Spectrum::new(&magnitudes), Hz::new(100.0)), Hz::new(1000.0));
```

The crate is `no_std` (with `alloc`; the `fft` feature adds the correlator and makes it `std`), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-spectrum`](https://github.com/tutti-audio/tutti-buffers), `tutti-dsp-window`, `thiserror` and, behind `fft`, `realfft`. The tutti crates are git dependencies pinned by revision until they are on crates.io.

## Features

- `fft` (off by default): the cross-correlator (`Correlator`) and the cepstrum (`Cepstrum`). The real FFT needs `std`, so the feature makes the crate `std`.
- `serde` (off by default): `Serialize` and `Deserialize` of the settings: the configs of the tempo, silence, mel, constant-Q and alignment analyses, the mel scale and norm, and the range-checked orders and sizes; and of a `Waveform`, which an app keeps beside its file. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
