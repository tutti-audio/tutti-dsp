# tutti-dsp-sample

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Reading a stored sample at a fractional position that moves by a rate, and looping it: the read of a sampler or a wavetable voice (J. O. Smith, *Digital Audio Resampling*; the loop points and sample modes of SoundFont 2.04).

A `SampleLayout` says which part of a sample plays and how: a region, a `LoopMode` (none, continuous, or until the release) and a direction. A loop is forward, alternating or backward (the loop types of the RIFF `smpl` chunk), may repeat a set number of times and then go on to the end, and may crossfade. A layout that does not fit its sample is refused when it is built. A `SampleReader` is a position on a layout, and can be turned round while it sounds: it reads a view of the sample (float, `i16`, `I24` or `i32`) into a block, at a `ReadRate` and a per-frame offset of it, by linear, cubic or windowed-sinc interpolation (`BandLimit`). `read_along` reads at a list of signed positions instead, one for each output frame, from a `FrameAccess`: a sample that may answer that a frame is absent, which the read reports frame by frame. `read_from` reads as `read` does from such a `FrameAccess`, its position moving on through what is absent. `touched` says which stored frames a read of an interval of positions asks for, as at most eight spans (`TouchedSpans`), and `upcoming` which ones this reader reads next. `state` gives the reader as plain data (`ReaderState`, `Pod`) to hand to another thread, and `from_state` gives the reader back. It does not do voices, envelopes, gain, channel mapping, transport or streaming.

```rust
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_sample::{Interpolation, Loop, LoopMode, ReadRate, SampleLayout, SampleReader};
use tutti_units::Samples;

let sample = [0.0f32, 0.25, 0.5, 0.75];
let layout = SampleLayout::new(Samples::new(4))?
    .with_loop(LoopMode::Continuous(Loop::new(Samples::ZERO..Samples::new(4))?))?;
let mut reader = SampleReader::new(layout);

let still = [0.0f32; 4];
let mut out = [0.0f32; 4];
reader.read(
    Planes::mono(&sample),
    Interpolation::Linear,
    ReadRate::new(2.0).unwrap(),
    Modulation { law: Offset::Octaves, frames: &still },
    &mut PlanesMut::mono(&mut out),
)?;
assert_eq!(out, [0.0, 0.5, 0.0, 0.5]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Linear and cubic interpolation do not band-limit: above a rate of 1, content past the output's Nyquist frequency folds. A windowed sinc (`BandLimit`) removes it up to the highest rate it is built for, and aliases above that.

The crate is `no_std` (with `alloc`), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers), `tutti-dsp-interpolation` and `bytemuck`. The tutti crates outside this repository are git dependencies pinned by revision until they are on crates.io.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of the `SampleLayout` with its `Loop`, `LoopMode`, `LoopType`, `Crossfade` and `Direction`, and of `ReadRate`. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
