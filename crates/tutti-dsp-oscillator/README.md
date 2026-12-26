# tutti-dsp-oscillator

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![CI](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml/badge.svg)](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Make tones and wobbles: sine, saw, square and triangle oscillators, and slow ones to move a setting.

- Play a note at any pitch, and change the pitch at any sample without a click.
- Saw, square and triangle waves with their sharp edges rounded off, so few wrong pitches appear.
- Pulse width, hard sync and up to eight detuned copies of a note.
- Slow oscillators (LFOs) for vibrato and tremolo.
- Safe to play in a real-time audio callback: playing never allocates.

## Example

```toml
[dependencies]
tutti-dsp-oscillator = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

The `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or Cargo builds two copies of `tutti-units` whose types do not match.

One second of A4 (440 Hz) at 48 000 samples a second:

```rust
use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
use tutti_units::{Hz, SampleRate};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut tone = Oscillator::new(OscillatorWave::Sine);
    let step = OscillatorStep::<f32>::new(Hz::new(440.0), SampleRate::HZ_48000);
    let second: Vec<f32> = (0..48_000).map(|_| tone.tick(step)).collect();

    // Each cycle goes down through zero once.
    let cycles = second.windows(2).filter(|w| w[0] > 0.0 && w[1] <= 0.0).count();
    assert_eq!(cycles, 440);
    Ok(())
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-oscillator/src/lib.rs) goes on to wobble this note, and explains aliasing and phase. Build it with `cargo doc --open -p tutti-dsp-oscillator`.

The crate is `no_std` (with `alloc`). The optional `serde` feature saves and loads settings. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
