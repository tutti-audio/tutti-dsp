# tutti-dsp-spectral-mask

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Masks over a magnitude spectrogram. Harmonic/percussive separation by median filtering (FitzGerald, 2010): a median along time keeps what is steady, a median along frequency keeps what is broad, and a binary mask (with the separation factor of Driedger, Mueller and Disch, 2014, which leaves a residual) or a soft Wiener mask of a power turns the two into masks written to a `Grid`. The soft masks sum to 1. A spectral denoiser: a `NoiseProfile` (the mean magnitude of each bin over frames of noise, collected by a `NoiseAverager`) and a `GainRule` that gives each bin a gain from its magnitude and the profile's, either `SpectralSubtraction` (Boll, 1979), `Wiener` (the gain of the a-priori SNR, with the decision-directed estimate of Ephraim and Malah, 1984) or `LogSpectralAmplitude` (the log-spectral amplitude gain of Ephraim and Malah, 1985, over the same estimate). With the `stft` feature, `Hpss` runs the separation on audio inside an `Stft`, delayed by the median's lookahead, and writes the harmonic, percussive or residual part, or the harmonic and percussive parts side by side from one analysis, and `Denoiser` runs a gain rule against a noise source: a fixed `NoiseProfile`, or `MinimumStatistics` (Martin, 2001), which follows the noise from the noisy frames themselves. Also with `stft`, spectral cross-synthesis (Smith, *Spectral Audio Signal Processing*): `EnvelopeTransfer` gives a carrier frame the gain that divides out its own cepstrally smoothed spectral envelope and applies a modulator's (the quefrency cutoff is a `Lifter`, the smoothing is `tutti-dsp-analysis`'s `Cepstrum`), and `CrossSynthesizer` runs it on a carrier and a modulator inside an `Stft`. No frame of its output has more energy than the modulator's.

```rust
use tutti_dsp_spectral_mask::{HpssConfig, hpss_masks};
use tutti_spectrum::{Bin, ColumnCount, ColumnIndex, FrameCount, FrameIndex, Grid};

let mut magnitudes = Grid::<f64, Bin>::filled(0.0, FrameCount::new(33), ColumnCount::new(33));
for frame in 0..33 {
    *magnitudes.get_mut(FrameIndex::new(frame), ColumnIndex::new(8)).unwrap() = 1.0; // a partial
}
let masks = hpss_masks(magnitudes.as_view(), HpssConfig::default()).unwrap();
assert!(masks.harmonic[(FrameIndex::new(4), ColumnIndex::new(8))] > 0.99);
```

The masks are `no_std` (with `alloc`); the `stft` feature makes the crate `std`, because the transform is. The crate has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-spectrum`](https://github.com/tutti-audio/tutti-buffers), `tutti-dsp-analysis` (the median, and with `stft` the cepstrum), `thiserror` behind `param`, `tutti-param` and, behind `stft`, `tutti-dsp-stft`, `realfft` and [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers). The tutti crates are git dependencies pinned by revision until they are on crates.io.

## Features

- `stft` (off by default): `Hpss`, `Denoiser` and `CrossSynthesizer`, which run the masks, the gain rules and the cross-synthesis on audio inside an `Stft` of `tutti-dsp-stft`. It turns on the `fft` feature of `tutti-dsp-stft` and of `tutti-dsp-analysis`. The STFT needs `std`, so the feature makes the crate `std`.
- `serde` (off by default): `Serialize` and `Deserialize` of the mask and gain-rule settings, the noise profile, the search window, the range-checked values and, with `stft`, the `Part` an `Hpss` writes. It enables no `std` and no `stft`.
- `param` (off by default): `Margin`, `Power`, `OverSubtraction`, `SpectralFloor`, `Smoothing`, `KernelLength`, `MaskKind` and, with `stft`, `Lifter` are each a `tutti_param::ParamValue`, so each can be a `tutti_param::Param`. It enables no `std` and no `stft`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
