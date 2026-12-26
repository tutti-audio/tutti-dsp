# tutti-dsp-reverb

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)
[![CI](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml/badge.svg)](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml)

Put a room around a sound: reverb, early echoes and a wider stereo image.

- A simple room reverb with two settings, room size and damping.
- Rooms and halls whose reverberation time you set in seconds.
- The sound of a studio plate, or of a guitar amplifier's spring.
- The first echoes of a room you describe by its size.
- Safe to run in a real-time audio callback: processing never allocates.

## Example

```toml
[dependencies]
tutti-dsp-reverb = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-buffers = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

Each `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or Cargo builds two copies of a crate whose types do not match.

One click in, a room around it, and the click added back:

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_reverb::Freeverb;
use tutti_units::SampleRate;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut room = Freeverb::<f32>::new(SampleRate::HZ_44100);
    let mut dry = [0.0f32; 4_410]; // a tenth of a second
    dry[0] = 1.0;

    // Two output channels of 4,410 frames, the left one first.
    let mut wet = [0.0f32; 2 * 4_410];
    let mut block = Block::new(
        Planes::mono(&dry),
        PlanesMut::new(&mut wet, ChannelCount::STEREO)?,
    )?;
    room.process(&mut block)?;
    // Nothing comes back before the sound has crossed the room once, 1,116 frames.
    assert!(wet[..1_116].iter().all(|&y| y == 0.0));

    // The reverb gives only the echoes (the "wet" sound). Add the original (the "dry" sound).
    for channel in wet.chunks_mut(4_410) {
        for (out, &x) in channel.iter_mut().zip(&dry) {
            *out += x;
        }
    }
    assert_eq!(wet[0], 1.0);
    Ok(())
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-reverb/src/lib.rs) says which reverb to use for what. Build it with `cargo doc --open -p tutti-dsp-reverb`.

The crate is `no_std` (with `alloc`) unless the `fft` feature, which adds a pitch-climbing "shimmer" reverb, is on. The `serde` feature saves and loads settings. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
