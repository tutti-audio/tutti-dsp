# tutti-dsp-synthesis

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![CI](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml/badge.svg)](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Make sounds from nothing: tones, envelopes that shape notes, drum heads, vowels and clicks.

- Build a tone from sine waves, a stored waveform or frequency modulation (FM).
- Shape a note with an envelope: how it starts, eases back and fades.
- Strike a bar or a drum head, or make a buzz sing vowels.
- Chop a recording into a cloud of grains, or tick a metronome.
- Safe to play in a real-time audio callback: playing never allocates.

## Example

```toml
[dependencies]
tutti-dsp-synthesis = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

The `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or Cargo builds two copies of `tutti-units` whose types do not match.

One second of A4 (440 Hz) at 48 000 samples a second:

```rust
use tutti_dsp_synthesis::{AdditiveBank, Partial, Partials};
use tutti_units::{Amplitude, FrequencyRatio, SampleRate, Samples};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // One sine wave. The bank plays at 440 Hz until you ask for something else.
    let sine = Partial::new(FrequencyRatio::UNISON, Amplitude::UNITY);
    let partials = Partials::try_from(&[sine][..])?;
    let mut tone = AdditiveBank::<f32>::new(partials, SampleRate::HZ_48000, Samples::new(0));
    let mut second = vec![0.0f32; 48_000];
    tone.process(&mut second);

    // Each cycle goes down through zero once.
    let cycles = second.windows(2).filter(|w| w[0] > 0.0 && w[1] <= 0.0).count();
    assert_eq!(cycles, 440);
    Ok(())
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-synthesis/src/lib.rs) goes on to shape this note with an envelope, and says which type to use for what. Build it with `cargo doc --open -p tutti-dsp-synthesis`.

Without the optional `fft` feature the crate is `no_std` (with `alloc`). The optional `serde` feature saves and loads settings. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
