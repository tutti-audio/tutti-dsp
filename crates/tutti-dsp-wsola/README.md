# tutti-dsp-wsola

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Make audio play faster or slower without changing its pitch.

- Slow a song down to practise it, or fit a loop to another tempo.
- From a quarter of the length to four times as long, changed while it plays.
- Streaming, on any number of channels, keeping the stereo image.
- Safe to run in a real-time audio callback: processing never allocates.

## Example

```toml
[dependencies]
tutti-dsp-wsola = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-buffers = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

Each `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or Cargo builds two copies of a crate whose types do not match.

A tone made twice as long:

```rust
use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_wsola::{GrainLength, Wsola, WsolaLayout};
use tutti_units::{Samples, StretchFactor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The stretcher works on pieces of 512 frames, and may shift each by 64 to make them fit.
    let grain = GrainLength::new(512).ok_or("not a grain length")?;
    let layout = WsolaLayout::new(grain, Samples::new(64))?;
    let mut stretcher = Wsola::<f64>::new(ChannelCount::MONO, &layout);
    stretcher.retarget(StretchFactor::new(2.0).ok_or("not a stretch factor")?);

    let input: Vec<f64> = (0..4_800).map(|n| (n as f64 * 0.1).sin()).collect();
    let mut output = vec![0.0; 12_000];
    let counts = stretcher.process(Planes::mono(&input), PlanesMut::mono(&mut output))?;
    assert_eq!(counts.consumed.get(), 4_800);
    assert!((9_000..10_500).contains(&counts.produced.get()));
    Ok(())
}
```

Drum hits and other sharp sounds can be heard more than once in a stretched sound. Read more with `cargo doc --open -p tutti-dsp-wsola`.

The crate is `no_std` (with `alloc`). The optional `serde` feature saves and loads settings. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
