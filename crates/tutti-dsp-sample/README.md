# tutti-dsp-sample

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Play a recording at another speed or pitch, forward or backward, and loop part of it.

- Loop a stretch of a sound, with a crossfade so the seam does not click.
- Loop while a key is down, then play the end after release.
- Cheap or high-quality reading between samples, without false tones when playing faster.
- Play long recordings that are only partly in memory.
- Safe to run in a real-time audio callback: reading never allocates.

## Example

```toml
[dependencies]
tutti-dsp-sample = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-dsp-interpolation = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-buffers = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

Each `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or Cargo builds two copies of a crate whose types do not match.

A four-frame sample, looped and played at twice its speed:

```rust
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_sample::{Interpolation, Loop, LoopMode, ReadRate, SampleLayout, SampleReader};
use tutti_units::Samples;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sample = [0.0f32, 0.25, 0.5, 0.75];
    let looped = Loop::new(Samples::ZERO..Samples::new(4))?;
    let layout = SampleLayout::new(Samples::new(4))?.with_loop(LoopMode::Continuous(looped))?;
    let mut reader = SampleReader::new(layout);

    let still = [0.0f32; 4];
    let mut out = [0.0f32; 4];
    reader.read(
        Planes::mono(&sample),
        Interpolation::Linear,
        ReadRate::new(2.0).ok_or("rate out of range")?,
        Modulation { law: Offset::Octaves, frames: &still },
        &mut PlanesMut::mono(&mut out),
    )?;
    assert_eq!(out, [0.0, 0.5, 0.0, 0.5]);
    Ok(())
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-sample/src/lib.rs) says which type to use for what. Build it with `cargo doc --open -p tutti-dsp-sample`.

The crate is `no_std` (with `alloc`). The optional `serde` feature saves and loads sample layouts. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
