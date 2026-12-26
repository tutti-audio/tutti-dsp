# tutti-dsp-tonal

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Find the key and the chords of a piece of music.

- How strongly each of the twelve notes sounds, from the spectrum of a recording.
- The key: major or minor, how sure the estimate is, and the next best.
- The chord at each moment, smoothed so that it does not flicker.
- Recordings tuned a little high or low.

## Example

```toml
[dependencies]
tutti-dsp-tonal = { git = "https://github.com/tutti-audio/tutti-dsp" }
```

The key of the notes of a C major scale, given as the strength of each note from C:

```rust
use tutti_dsp_tonal::tutti_music::{Key, Mode, PitchClass};
use tutti_dsp_tonal::tutti_spectrum::Spectrum;
use tutti_dsp_tonal::{KeyProfile, estimate_key};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    //           C    C#   D    D#   E    F    F#   G    G#   A    A#   B
    let scale = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0f64];
    let estimate = estimate_key(KeyProfile::Krumhansl, Spectrum::of_classes(&scale))?;
    assert_eq!(estimate.key, Key { tonic: PitchClass::C, mode: Mode::Major });
    Ok(())
}
```

Read more with `cargo doc --open -p tutti-dsp-tonal`.

The crate is `no_std` (with `alloc`). The optional `serde` feature saves and loads settings. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
