# tutti-dsp-section

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Filter sections (Julius O. Smith, *Introduction to Digital Filters*; Vadim Zavalishin, *The Art of VA Filter Design*).

A section is plain coefficient data, one small state per channel and a `tick`; a response is a constructor on the section it is a special case of. `FirstOrder` has the lowpass, highpass, allpass, DC blocker and shelves; `TptFirstOrder` the same but the DC blocker in topology-preserving form, bounded while its coefficients move every frame; `SecondOrder` the Audio EQ Cookbook's lowpass, highpass, bandpass, notch, allpass, peaking and shelving filters and the two-pole resonator, in `f64` for `f32` audio and `f64` audio alike; `Svf` the trapezoidal state-variable filter with the same responses, for a low cutoff and a fast sweep. `pinking` is a cascade of first-order sections that falls 3 dB an octave, and `q_from_bandwidth` and `q_from_cutoff_gain` give a design its `Q`. `OnePole` is the exponential smoother, with a state that carries the rounding of each step so that even a time constant of minutes reaches `1 - 1/e` of the way after one time constant in `f32`.

`Filter` applies a section to the channels of a `tutti-buffers` block, owns the `Ramp` that carries the coefficients from one design to the next (the render does not depend on where the blocks are cut), and resets a channel whose state a NaN or an infinity has reached. `ModulatedSvf` is such a filter over a state-variable response whose cutoff and `Q` also take a per-frame offset signal, read every 8 frames. `Cascade` (a fixed count) and `Parallel` are sections made of sections; a `Series` is a cascade whose room is chosen when it is built, and `SeriesFilter` runs it over a block. A design that cannot exist is a `DesignError`.

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_section::{Filter, SecondOrder};
use tutti_units::{Db, Hz, Q, SampleRate, Samples};

let rate = SampleRate::HZ_48000;
let design = |gain: f64| {
    SecondOrder::peaking(Hz::new(1_000.0), Q::BUTTERWORTH, Db::new(gain), rate).unwrap()
};
let mut eq = Filter::new(ChannelCount::STEREO, design(0.0), Samples::new(16));
eq.retarget(design(6.0));

let input = [0.5f32; 2 * 64];
let mut output = [0.0f32; 2 * 64];
let mut block = Block::new(
    Planes::new(&input, ChannelCount::STEREO).unwrap(),
    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
)
.unwrap();
eq.process(&mut block).unwrap();
```

The crate is `no_std`, has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers) (the block), `tutti-dsp-interpolation` (the ramp), `num-complex` and `thiserror`. Both tutti crates are git dependencies pinned by revision until they are on crates.io.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of the section designs, the integrator gain and the pole, and of a `Series` and a `Parallel` of them. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
