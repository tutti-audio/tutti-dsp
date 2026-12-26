# tutti-dsp-nonlinear

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)
[![CI](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml/badge.svg)](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml)

Warmth and distortion for audio: waveshapers, a diode pedal, a tube stage and tape-like saturation.

- Gentle saturation to hard clipping, with a choice of curves.
- Wavefolding, chosen harmonics and rectifying.
- Models of a guitar pedal's diodes, a vacuum tube and magnetic tape.
- Less of the false tones (aliasing) that distortion makes.
- Safe to run in a real-time audio callback: processing never allocates.

## Example

```toml
[dependencies]
tutti-dsp-nonlinear = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
tutti-buffers = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
```

Each `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or Cargo builds two copies of a crate whose types do not match.

A `tanh` waveshaper leaves a quiet sample nearly alone and squashes a loud one:

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_nonlinear::{Curve, Waveshape, Waveshaper};
use tutti_units::Samples;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let glide = Samples::new(240); // a new drive glides over 240 frames
    let mut shaper = Waveshaper::<f32>::new(ChannelCount::MONO, Waveshape::new(Curve::Tanh), glide);

    let input = [0.01f32, 2.0]; // quiet, then loud
    let mut output = [0.0f32; 2];
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output))?;
    shaper.process(None, &mut block)?; // `None`: no per-sample drive

    assert!((output[0] - 0.01).abs() < 1e-6); // quiet: unchanged
    assert!(output[1] > 0.96 && output[1] < 1.0); // loud: bent toward 1
    Ok(())
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-nonlinear/src/lib.rs) says which processor to use for what, and explains drive and aliasing. Build it with `cargo doc --open -p tutti-dsp-nonlinear`.

The crate is `no_std` (with `alloc`). The optional `serde` feature saves and loads settings, and `param` lets a drive be a `tutti_param::Param`. It needs Rust 1.100 or later.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
