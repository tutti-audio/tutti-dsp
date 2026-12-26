# tutti-dsp-time-varying-delay

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)
[![CI](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml/badge.svg)](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml)

Add chorus, flanger, vibrato and phaser effects to audio.

- Chorus: makes one voice sound like several.
- Flanger: the sweeping "jet" sound.
- Vibrato: a wavering pitch, set in cents.
- Phaser: a soft, swirling sweep.
- Safe to run in a real-time audio callback: processing never allocates.

## Example

```toml
[dependencies]
tutti-dsp-time-varying-delay = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-dsp-delay-line = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-dsp-interpolation = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-buffers = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

Each `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or Cargo builds two copies of a crate whose types do not match.

A chorus on a 440 Hz tone:

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_delay_line::DelayTime;
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_time_varying_delay::{
    ModulatedDelay, ModulatedDelayLayout, ModulatedDelaySignals, Sweep,
};
use tutti_units::{SampleRate, Samples, Seconds};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Mono at 48 kHz, delays of up to 50 ms. A new feedback takes 240 frames to arrive.
    let layout = ModulatedDelayLayout::new(
        ChannelCount::MONO,
        SampleRate::HZ_48000,
        DelayTime::new(Seconds::new(0.05)).unwrap(),
        Samples::new(240),
    );
    // A 10 ms delay, moving 5 ms either way once a second.
    let mut chorus = ModulatedDelay::<f32>::new(&layout, &Sweep::CHORUS);

    let dry: Vec<f32> = (0..960)
        .map(|n| (std::f32::consts::TAU * 440.0 * n as f32 / 48_000.0).sin())
        .collect();
    let mut wet = [0.0f32; 960];
    let mut block = Block::new(Planes::mono(&dry), PlanesMut::new(&mut wet, ChannelCount::MONO)?)?;
    // `process` also takes per-frame changes to the settings. Zeros change nothing.
    let zeros = [0.0f32; 960];
    let none = Modulation { law: Offset::Linear, frames: &zeros };
    let signals = ModulatedDelaySignals { centre: none, depth: none, rate: none, feedback: none };
    chorus.process(signals, &mut block)?;

    // The copy arrives 10 ms (480 frames) late, or later.
    assert!(wet[..480].iter().all(|&y| y == 0.0));

    // Add the original to hear the chorus.
    let mix: Vec<f32> = dry.iter().zip(&wet).map(|(d, w)| 0.5 * (d + w)).collect();
    assert_eq!(mix.len(), 960);
    Ok(())
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-time-varying-delay/src/lib.rs) says which effect to use for what. Build it with `cargo doc --open -p tutti-dsp-time-varying-delay`.

The crate is `no_std` (with `alloc`). The optional `serde` feature saves and loads settings. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
