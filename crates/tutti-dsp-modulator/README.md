# tutti-dsp-modulator

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![CI](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml/badge.svg)](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Wobble and reshape a sound: tremolo, auto-pan, ring modulation and frequency shifting.

- Tremolo: the volume rises and falls.
- Auto-pan: the sound travels between left and right.
- Ring modulation and frequency shifting, for metallic and unreal sounds.
- Move any setting sample by sample with your own signal.
- Safe to run in a real-time audio callback: processing never allocates.

## Example

```toml
[dependencies]
tutti-dsp-modulator = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-dsp-interpolation = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-dsp-oscillator = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-buffers = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

Each `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or Cargo builds two copies of a crate whose types do not match.

A tremolo on a stereo block of 0.5:

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_modulator::{Tremolo, TremoloControls, TremoloSignals};
use tutti_dsp_oscillator::LfoWave;
use tutti_units::{SampleRate, Samples};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut tremolo = Tremolo::new(
        ChannelCount::STEREO,
        SampleRate::HZ_48000,
        LfoWave::Sine,
        &TremoloControls::DEFAULT,
        Samples::new(240),
    );

    let input = [0.5f32; 2 * 64];
    let mut output = [0.0f32; 2 * 64];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::STEREO)?,
        PlanesMut::new(&mut output, ChannelCount::STEREO)?,
    )?;
    // Nothing drives the rate or the depth: both signals are zeros.
    let zeros = [0.0f32; 64];
    let rate = Modulation { law: Offset::Octaves, frames: &zeros };
    let depth = Modulation { law: Offset::Linear, frames: &zeros };
    tremolo.process(TremoloSignals { rate, depth }, &mut block)?;
    // The wave starts at zero, so the gain starts at `1 - depth / 2`: three quarters at half depth.
    assert!((output[0] - 0.375).abs() < 1e-6);
    Ok(())
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-modulator/src/lib.rs) starts from a wobbled 440 Hz note and says which effect to use for what. Build it with `cargo doc --open -p tutti-dsp-modulator`.

The crate is `no_std` (with `alloc`). The optional `serde` feature saves and loads controls. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
