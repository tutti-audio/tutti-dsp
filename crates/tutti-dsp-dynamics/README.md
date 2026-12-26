# tutti-dsp-dynamics

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)
[![CI](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml/badge.svg)](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml)

Compressors, limiters, gates and loudness meters for audio.

- Even out a voice that is sometimes too quiet and sometimes too loud.
- Stop peaks so nothing clips, including the peaks between samples.
- Silence the hiss and breaths between words.
- Make drum hits punchier, tame a harsh "s", or follow a wah filter to the playing.
- Measure loudness in LUFS, as broadcasters and streaming services do.
- Safe to run in a real-time audio callback: processing never allocates.

## Example

```toml
[dependencies]
tutti-dsp-dynamics = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-dsp-interpolation = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
tutti-buffers = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
```

Each `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or Cargo builds two copies of a crate whose types do not match.

A compressor turns down what is louder than a *threshold*. Here a loud part is turned down by 15 dB and a quiet part passes (decibels; every -6 dB halves the size):

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_dynamics::{CompressorCurve, Dynamics, DynamicsSignals, GAIN_RAMP};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_units::{CompressionRatio, Db, SampleRate};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rate = SampleRate::HZ_48000;
    // Above -20 dB, 4 dB more in gives 1 dB more out.
    let curve = CompressorCurve::new(Db::new(-20.0), CompressionRatio::new(4.0), Db::new(0.0))?;
    let ramp = GAIN_RAMP.to_samples_ceil(rate);
    let mut compressor = Dynamics::<f32, _>::new(ChannelCount::MONO, rate, ramp, curve);

    // 32 loud samples at 0 dB, then 32 quiet ones at -26 dB.
    let mut input = [1.0f32; 64];
    input[32..].fill(0.05);
    let mut output = [0.0f32; 64];
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output))?;
    // The settings can move sample by sample. Zeros leave them alone.
    let zeros = [0.0f32; 64];
    let still = Modulation { law: Offset::Linear, frames: &zeros };
    let signals = DynamicsSignals { threshold: still, makeup: still, attack: still, release: still };
    // The compressor listens to the sound it compresses.
    compressor.process(signals, block.input(), &mut block)?;

    // Loud is 20 dB over the threshold: 4:1 leaves 5 dB, a cut of 15 dB.
    let want = 10f32.powf(-15.0 / 20.0);
    assert!((output[0] - want).abs() < 1e-5);
    // Quiet is under the threshold: unchanged.
    assert_eq!(output[63], 0.05);
    Ok(())
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-dynamics/src/lib.rs) says which processor to use for what, and explains attack, release and look-ahead. Build it with `cargo doc --open -p tutti-dsp-dynamics`.

The crate is `no_std` (with `alloc`). The optional `serde` feature saves and loads settings. It needs Rust 1.100 or later.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
