# tutti-dsp-pitch

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Tell what note a voice or an instrument is playing.

- The pitch of a short stretch of audio, while it plays.
- The pitch of a whole recording, frame by frame, with fewer octave mistakes.
- A certainty with every reading, and "no pitch" for silence and noise.
- One note at a time: a singer or a flute, not a chord.

## Example

```toml
[dependencies]
tutti-dsp-pitch = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

The `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or Cargo builds two copies of `tutti-units` whose types do not match.

The frequency of a 440 Hz tone (the A above middle C):

```rust
use tutti_dsp_pitch::{Yin, YinConfig};
use tutti_units::SampleRate;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rate = SampleRate::new(48_000.0).ok_or("not a sample rate")?;
    let mut yin = Yin::new(YinConfig::new(rate))?;

    let tone: Vec<f32> = (0..yin.frame_len().get())
        .map(|n| (std::f64::consts::TAU * 440.0 * n as f64 / 48_000.0).sin() as f32)
        .collect();
    let hz = yin.process(&tone)?.frequency().ok_or("no pitch")?;
    assert!((hz.get() - 440.0).abs() < 0.5);
    Ok(())
}
```

Read more with `cargo doc --open -p tutti-dsp-pitch`.

The crate needs `std`. The optional `serde` feature saves and loads settings. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
