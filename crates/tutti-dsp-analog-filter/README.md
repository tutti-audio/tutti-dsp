# tutti-dsp-analog-filter

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Filters that sound like an analog synthesizer, such as the Moog ladder.

- The classic synth sweep: low-pass and high-pass with resonance and saturation.
- A Moog ladder, a diode ladder, a Sallen-Key filter and a state-variable filter.
- Controls that glide, so a turned knob does not click.
- No allocation while processing.

## Example

```toml
[dependencies]
tutti-dsp-analog-filter = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-buffers = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

Each `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or the types do not match.

A Moog ladder that darkens a bright tone:

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_analog_filter::{Ladder, LadderControls, LadderSaturation, LadderType};
use tutti_units::{Drive, Hz, Resonance, SampleRate, Samples};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let controls = LadderControls {
        ladder_type: LadderType::LP24, // low-pass, 24 dB per octave
        cutoff: Hz::new(1_000.0),
        resonance: Resonance::MIN, // no peak
        drive: Drive::UNITY,       // input level unchanged
        saturation: LadderSaturation::PerStage,
    };
    let rate = SampleRate::HZ_48000;
    let mut ladder = Ladder::<f32>::new(ChannelCount::MONO, rate, &controls, Samples::new(64))?;

    // A bright 12 kHz tone: four samples a cycle.
    let input: Vec<f32> = [0.0, 0.5, 0.0, -0.5].repeat(120);
    let mut output = vec![0.0f32; input.len()];
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output))?;
    ladder.process(&mut block)?;

    // Far above the cutoff, almost nothing is left.
    assert!(output[240..].iter().all(|y| y.abs() < 0.001));
    Ok(())
}
```

## Which filter?

| Looking for | Use |
|---|---|
| The sound of a synthesizer | `Ladder`, the Moog ladder |
| A diode-ladder low-pass | `DiodeLadderCoefficients` |
| A two-pole low-pass, band-pass or high-pass | `SallenKeyCoefficients` |
| A morph from low-pass through notch to high-pass | `SaturatedSvfCoefficients` |
| A plain tone control or a clean sweep | [`tutti-dsp-section`](https://github.com/tutti-audio/tutti-dsp/tree/main/crates/tutti-dsp-section) |

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-analog-filter/src/lib.rs) says more. Build it with `cargo doc --open -p tutti-dsp-analog-filter`.

The crate is `no_std` (with `alloc`) and builds for `wasm32-unknown-unknown`. The optional `serde` feature saves and loads the controls. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
