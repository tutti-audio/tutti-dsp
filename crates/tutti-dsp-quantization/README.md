# tutti-dsp-quantization

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Save audio with fewer bits without ugly distortion, or crush it on purpose.

- Export to 16-bit or 24-bit integers with dither, and count the samples that clipped.
- Move the leftover noise to frequencies the ear hears less.
- A bit crusher effect: fewer bits and a lower sample rate.
- Safe to run in a real-time audio callback: processing never allocates.

## Example

```toml
[dependencies]
tutti-dsp-quantization = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-buffers = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

Each `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or Cargo builds two copies of a crate whose types do not match.

Exporting stereo audio to 16 bits, with dither and noise shaped to the ear:

```rust
use tutti_buffers::{ChannelCount, Interleaved, InterleavedMut};
use tutti_dsp_quantization::{DitherShape, NoiseShaping, Quantizer};
use tutti_units::SampleRate;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let shaping = NoiseShaping::psychoacoustic(SampleRate::HZ_44100);
    let mut quantizer = Quantizer::<f32>::new(ChannelCount::STEREO, Some(DitherShape::Triangular), 7)
        .with_noise_shaping(&shaping);
    let input = [0.25f32; 64];
    let mut out = [0i16; 64];
    let clipped = quantizer.process(
        Interleaved::new(&input, ChannelCount::STEREO)?,
        InterleavedMut::new(&mut out, ChannelCount::STEREO)?,
    )?;
    assert_eq!(clipped, 0);
    Ok(())
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-quantization/src/lib.rs) says which type to use for what. Build it with `cargo doc --open -p tutti-dsp-quantization`.

The crate is `no_std` (with `alloc`). The optional `serde` feature saves and loads settings. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
