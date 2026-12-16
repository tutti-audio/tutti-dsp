# tutti-dsp-ladder

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

The Moog ladder filter (Vadim Zavalishin, *The Art of VA Filter Design*, chapter 5, "Ladder filter").

Four trapezoidal one-pole stages are closed in a feedback loop of gain `k = 4 resonance` with no unit delay, so the filter is the bilinear image, prewarped at the cutoff, of the analog ladder `1 / ((1 + s)^4 + k)`: its poles leave the unit circle exactly at a resonance of 1, where the analog ladder oscillates by itself at the cutoff. `LadderType` picks the tap (the 12 and 24 dB low-pass and high-pass); `LadderSaturation` picks the loop: `Linear` has no saturator, `Input` one `tanh` on the loop's input, and `PerStage` a `tanh` at every stage with the implicit loop solved by `tutti-dsp-nonlinear`'s capped Newton iteration. `Ladder` runs a design over a block with a ramp to the next one; `LadderCoefficients` and `LadderState` are public with a `tick` for a polyphonic synthesizer that runs one ladder per voice. Any cut of the stream into blocks renders the same bits.

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_ladder::{Ladder, LadderControls, LadderSaturation, LadderType};
use tutti_units::{Drive, Hz, Resonance, SampleRate, Samples};

let controls = LadderControls {
    ty: LadderType::LP24,
    cutoff: Hz::new(1_000.0),
    resonance: Resonance::new(0.5).unwrap(),
    drive: Drive::UNITY,
    saturation: LadderSaturation::PerStage,
};
let mut ladder =
    Ladder::<f32>::new(ChannelCount::STEREO, SampleRate::HZ_48000, &controls, Samples::new(64))
        .unwrap();

let input = [0.1f32; 2 * 512];
let mut output = [0.0f32; 2 * 512];
let mut block = Block::new(
    Planes::new(&input, ChannelCount::STEREO).unwrap(),
    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
)
.unwrap();
ladder.process(&mut block).unwrap();
// A constant input settles at the DC gain of the loop, 1 / (1 + k), through the saturators.
assert!((output[511] - 0.1 / 3.0).abs() < 1e-3);
```

The crate is `no_std` (with `alloc` for the per-channel states), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers), `tutti-dsp-interpolation` (the ramp), `tutti-dsp-section` (the `Filter`), `tutti-dsp-nonlinear` (the Newton solve and the saturator) and `num-complex`. The tutti crates outside this repository are git dependencies pinned by revision until they are on crates.io.

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
