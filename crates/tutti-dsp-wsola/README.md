# tutti-dsp-wsola

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Time-domain time-stretch by waveform-similarity overlap-add (WSOLA; Verhelst and Roelands, ICASSP 1993, as presented by Roelands and Verhelst, Eurospeech 1993).

`Wsola` stretches a stream by a `StretchFactor` and keeps its pitch. Hann-windowed grains are cut from the input and added to the output half a grain apart; each grain is cut within a tolerance of the place the stretch gives, at the offset whose waveform has the largest normalized cross-correlation with what the input did after the last grain, so the joins are in phase. The search's width is fixed when the stretcher is built, and nothing allocates after that. At a stretch of one the output is the input, `latency` frames late. The crate is `no_std` (with `alloc`), has no `unsafe`, needs no FFT, and builds for `wasm32-unknown-unknown`.

```rust
use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_wsola::{GrainLength, Wsola, WsolaLayout};
use tutti_units::{Samples, StretchFactor};

let layout = WsolaLayout::new(GrainLength::new(512).unwrap(), Samples::new(64)).unwrap();
let mut stretcher = Wsola::<f64>::new(ChannelCount::MONO, &layout);
stretcher.retarget(StretchFactor::new(2.0).unwrap());

let input: Vec<f64> = (0..4_800).map(|n| (n as f64 * 0.1).sin()).collect();
let mut output = vec![0.0; 12_000];
let counts = stretcher
    .process(Planes::mono(&input), PlanesMut::mono(&mut output))
    .unwrap();
assert_eq!(counts.consumed.get(), 4_800);
assert!(counts.produced.get() > 9_000 && counts.produced.get() < 10_500);
```

At a stretch other than one a transient is repeated once for each grain that covers it (at most `ceil(2 * stretch) + 1` copies, which a test pins); Driedger, Mueller and Ewert (IEEE Signal Processing Letters 2014, Sec. III) name the stuttering of transients as the mark of time-domain stretchers like WSOLA, and keep each transient once by separating the harmonic from the percussive part first; this crate does not.

The crate depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers) and `tutti-dsp-window` (the Hann grain) and `thiserror`. The tutti crates outside this repository are git dependencies pinned by revision until they are on crates.io.

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of the stretcher's layout and the range-checked `GrainLength`. It enables no `std`.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
