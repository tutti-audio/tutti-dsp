# tutti-dsp-spatial

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)
[![CI](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml/badge.svg)](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml)

Place a sound to the left, to the right or around the listener.

- Pan a mono source between speakers, and balance a stereo one.
- Turn 5.1 or other surround mixes into stereo, or into another speaker layout.
- Pan over any ring or dome of speakers, or over speakers placed freely in a room.
- Make a source sound far away, with its delay, level and Doppler shift.
- Encode, turn and decode *ambisonics* (a whole sphere of sound in a few channels).
- Render 3D sound for headphones from measured ears, and cancel crosstalk for loudspeakers.

## Example

```toml
[dependencies]
tutti-dsp-spatial = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

The `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or Cargo builds two copies of `tutti-units` whose types do not match.

Place a mono 440 Hz tone half way to the right:

```rust
use tutti_dsp_spatial::{PanLaw, pan_gains};
use tutti_units::Pan;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tone: Vec<f32> = (0..480)
        .map(|n| (std::f32::consts::TAU * 440.0 * n as f32 / 48_000.0).sin())
        .collect();
    let (left, right) = pan_gains::<f32>(Pan::new(0.5).ok_or("pan")?, PanLaw::Sine);
    let speakers = [left, right].map(|gain| tone.iter().map(|x| x * gain).collect::<Vec<_>>());

    assert!(speakers[1][27] > speakers[0][27]); // the right speaker is louder
    // This pan law keeps the loudness: the squares of the gains sum to 1.
    assert!((left * left + right * right - 1.0).abs() < 1e-6);
    Ok(())
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-spatial/src/lib.rs) says which type to use for what, and starts with a 5.1 downmix. Build it with `cargo doc --open -p tutti-dsp-spatial --all-features`.

The optional features are `fft` (headphone rendering and measured crosstalk filters; needs the standard library), `param` and `serde`. Without `fft` the crate is `no_std` (with `alloc`). It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
