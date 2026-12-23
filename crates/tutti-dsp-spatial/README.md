# tutti-dsp-spatial

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Spatial audio: pan laws, mid/side and stereo width, polarity, channel fold, distance with Doppler and air absorption, vector base amplitude panning, ambisonics and binaural HRTF rendering.

- `balance_gains_in` is a mixer strip's balance (the far side falls to silence). `PanLaw` and `pan_gains` place a mono source between two speakers by a constant-amplitude law (the mixer's -6 dB law), a constant-power law or the -4.5 dB compromise between them. `MidSide` codes a left/right pair, `StereoWidening` scales its side, and `Polarity` inverts channels.
- `Distance` simulates a source at a changing distance: it delays the input by the travel time, attenuates it (6 dB a doubling) and, if asked, low-passes it for the air. Moving it is the Doppler effect: the pitch is `c / (c ± v)`, and the fastest the delay may move is a setting.
- `SpeakerLayout` cuts speakers into pairs or triplets and gives the `VbapGains` that pan a source to a direction (vector base amplitude panning, Pulkki 1997), at unit power; `mdap_gains` spreads a source over virtual sources round its direction by a `SpreadAngle` (multiple-direction amplitude panning, Pulkki 1999). A virtual source outside the speakers' bases is panned over imaginary speakers whose gains are dropped, as `AmbisonicDecoder::allrad` does, so the power is 1 where the whole spread is covered and below 1 near the edge.
- `Fold` converts a signal of one channel map into another's (`Fold::between`, before audio processing starts), and applies to a block without allocating: the ITU-R BS.775 downmix and its upmix, the fold of one speaker layout into another, the conversion of one ambisonic format into another; `Route`s place channels by index.
- `AmbisonicEncoder`, `AmbisonicRotator` and `AmbisonicDecoder` (sampling and all-round) code a source into the spherical harmonics of its direction, turn the sound field and decode it to a layout, in the AmbiX convention: ACN order, SN3D or N3D scaling. `AmbisonicMirror` reflects the field in a plane (a sign on each channel), and `AmbisonicZoom` is Gerzon's first-order dominance control, a Lorentz boost of `w y z x`. `NearFieldFilter` and `NearFieldCompensator` are Daniel's distance coding filters: the degree-`m` channels of a field encoded for a source at radius `r` are filtered by `F_m(c / (r s)) / F_m(c / (R s))` for loudspeakers at `R`, the roots of the reverse Bessel polynomial scaled by `c / r` and `c / R`, through the bilinear transform; degree 0 passes unchanged.
- `ShadowCanceller` is the recursive crosstalk canceller of Atal and Schroeder: the exact inverse of a symmetric head-shadow plant (a far path `d` frames late and `g` as loud), a delay and a gain on each side, stable for `g < 1`.
- With the `fft` feature (which makes the crate depend on `std`, because the FFT library does), `HrtfSet` and `HrtfBinaural` render a mono source at a direction through measured head-related impulse responses with the partitioned convolver of `tutti-dsp-fir`. `tutti-dsp-fir`'s `MatrixConvolver` is the matrix of such convolutions, true stereo or ambisonics to the ears. `CrosstalkFilters::design` inverts a measured loudspeaker-to-ear plant by regularised least squares at each bin of an FFT (`(CᴴC + βI)⁻¹Cᴴ`, after Kirkeby et al.) into the filters of a `MatrixConvolver`, whose `MatrixResponse` `response` builds.

```rust
use tutti_dsp_spatial::{PanLaw, SpeakerLayout, pan_gains};
use tutti_units::{Azimuth, Direction, Elevation, Pan};

// A constant-power pan: the centre is 3 dB down on each side.
let (left, right) = pan_gains::<f64>(Pan::default(), PanLaw::Sine);
assert!((left * left + right * right - 1.0).abs() < 1e-12);

// A source at 10 degrees between a stereo pair at plus and minus 30.
let at = |azimuth| Direction::new(Azimuth::new(azimuth), Elevation::default());
let stereo = SpeakerLayout::new(&[at(30.0), at(-30.0)]).unwrap();
let gains = stereo.gains(at(10.0));
assert!(gains.as_slice()[0] > gains.as_slice()[1]); // nearer the left speaker
```

Every processor allocates when it is built and nothing after that. Output does not depend on how the input is split into blocks. A direction, a gain or a rotation moves on a glide the processor owns, read in closed form from the frame, so any cut of the stream into blocks renders the same bits. A direction or an angle that is NaN or infinite is the front (0) when a processor is retargeted and is refused with a named error where a processor is built from it. A direction no speaker pair or triplet (or measurement base) contains is the nearest speaker (or measurement) by angle.

Without the `fft` feature the crate is `no_std` (with `alloc`), has no `unsafe`, and builds for `wasm32-unknown-unknown`; the feature adds `tutti-dsp-fir` and `realfft` and makes the crate `std`. It depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers), `tutti-dsp-delay-line`, `tutti-dsp-section`, `tutti-dsp-interpolation`, `tutti-dsp-window`, `tutti-dsp-recursive-design`, `tutti-dsp-lti`, `num-complex` and `thiserror`, and with `fft` on `tutti-dsp-fir` and `realfft`. The tutti crates outside this repository are git dependencies pinned by revision until they are on crates.io.

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## Features

- `fft` (off by default): `HrtfBinaural`, the binaural renderer. It runs on the partitioned convolver of `tutti-dsp-fir`, whose FFT needs `std`, so the feature makes the crate `std`.
- `param` (off by default): `SpreadAngle` is a `tutti_param::ParamValue`, so a spread can be a `tutti_param::Param`. It enables no `std`.
- `serde` (off by default): `Serialize` and `Deserialize` of the pan laws, the speaker and direction layouts, the folds and their routes, the distance, ambisonic and crosstalk settings, and the range-checked values. It enables no `std`.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
