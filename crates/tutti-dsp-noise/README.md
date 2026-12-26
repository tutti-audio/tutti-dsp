# tutti-dsp-noise

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![CI](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml/badge.svg)](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Make noise: the hiss of drums, wind and surf, in five colours.

- White, pink, brown, blue and violet noise.
- A seed makes it repeatable: the same seed gives the same sound.
- Safe to run in a real-time audio callback: it never allocates.

## Example

```toml
[dependencies]
tutti-dsp-noise = { git = "https://github.com/tutti-audio/tutti-dsp" }
```

A snare-like hit, 100 ms long at 48 000 samples a second:

```rust
use tutti_dsp_noise::{Noise, NoiseColour};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut noise = Noise::<f32>::new(NoiseColour::White, 7);
    let mut hit = vec![0.0f32; 4_800];
    noise.process(&mut hit);

    // Fade it to a thousandth of its height by the end.
    let step = 0.001f32.powf(1.0 / 4_800.0);
    let mut volume = 1.0f32;
    for sample in &mut hit {
        *sample *= volume;
        volume *= step;
    }
    assert!(hit[4_700..].iter().all(|y| y.abs() < 0.002));
    Ok(())
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-noise/src/lib.rs) says which colour sounds like what. Build it with `cargo doc --open -p tutti-dsp-noise`.

The crate is `no_std`. The optional `serde` feature saves and loads a colour. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
