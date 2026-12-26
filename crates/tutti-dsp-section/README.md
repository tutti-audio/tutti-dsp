# tutti-dsp-section

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Make a sound darker, brighter or fuller with low-pass, high-pass and EQ filters.

- Low-pass, high-pass, band-pass, notch, bass and treble shelves and EQ bells.
- A filter whose cutoff an oscillator or an envelope can sweep.
- Changes that glide, so a turned knob does not click.
- Any number of channels, and no allocation while processing.

## Example

```toml
[dependencies]
tutti-dsp-section = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-buffers = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

Each `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or the types do not match.

A low-pass that dulls a bright tone:

```rust
use tutti_buffers::{ChannelCount, PlanesMut};
use tutti_dsp_section::{Filter, SecondOrder};
use tutti_units::{Hz, Q, SampleRate, Samples};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rate = SampleRate::HZ_48000;
    // `Q` says how sharp the corner is. `BUTTERWORTH` is the flattest one.
    let dull = SecondOrder::lowpass(Hz::new(1_000.0), Q::BUTTERWORTH, rate)?;
    let mut filter = Filter::new(ChannelCount::MONO, dull, Samples::new(64));

    // A bright 12 kHz tone: four samples a cycle.
    let mut audio: Vec<f32> = [0.0, 1.0, 0.0, -1.0].repeat(120);
    filter.process_in_place(&mut PlanesMut::mono(&mut audio))?;

    // Far above the cutoff, less than 1 % of the tone is left.
    assert!(audio[240..].iter().all(|y| y.abs() < 0.01));
    Ok(())
}
```

## Which filter?

| Looking for | Use |
|---|---|
| Bass, treble and EQ controls | `SecondOrder` in a `Filter` |
| A cutoff swept by an oscillator or envelope | `ModulatedSvf` |
| A cutoff turned by a knob | `Svf` in a `Filter` |
| The sound of an analog synthesizer | [`tutti-dsp-analog-filter`](https://github.com/tutti-audio/tutti-dsp/tree/main/crates/tutti-dsp-analog-filter) |

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-section/src/lib.rs) says more. Build it with `cargo doc --open -p tutti-dsp-section`.

The crate is `no_std` (with `alloc`). The optional `serde` feature saves and loads filter designs. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
