# tutti-dsp-analog-filter

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Zero-delay-feedback models of analog filter circuits, after Vadim Zavalishin, *The Art of VA Filter Design*. Each is a loop of trapezoidal integrators with the cutoff prewarped and no unit delay in the feedback, so its small-signal response is the bilinear image of the analog transfer function and its cutoff and resonance can change every sample without clicks. The crate holds four models:

| Model | Book | Types |
| --- | --- | --- |
| Moog ladder | chapter 5, "Ladder filter"; the nonlinear loop of sections 6.4 and 6.5 | `Ladder`, `LadderCoefficients`, `LadderControls` |
| Diode ladder | section 5.10, "Diode ladder"; its `tanh` model of sections 6.9 and 6.10 | `DiodeLadderCoefficients`, `DiodeLadderControls` |
| Sallen-Key filter | section 5.8, "Sallen-Key filters"; the saturator of section 6.3 | `SallenKeyCoefficients`, `SallenKeyControls` |
| State-variable filter | chapter 4; the antisaturator of section 6.11 | `SaturatedSvfCoefficients`, `SaturatedSvfControls` |

The Moog ladder, in detail:

Four trapezoidal one-pole stages are closed in a feedback loop of gain `k = 4 resonance` with no unit delay, so the filter is the bilinear image, prewarped at the cutoff, of the analog ladder `1 / ((1 + s)^4 + k)`: its poles leave the unit circle exactly at a resonance of 1, where the analog ladder oscillates by itself at the cutoff. `LadderType` picks the tap (the 12 and 24 dB low-pass and high-pass); `LadderSaturation` picks the loop: `Linear` has no saturator, `Input` one `tanh` on the loop's input, and `PerStage` a `tanh` at every stage with the implicit loop solved by `tutti-dsp-nonlinear`'s capped Newton iteration. `Ladder` runs a design over a block with a ramp to the next one; `LadderCoefficients` and `LadderState` are public with a `tick` for a polyphonic synthesizer that runs one ladder per voice. Any cut of the stream into blocks renders the same bits.

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_analog_filter::{Ladder, LadderControls, LadderSaturation, LadderType};
use tutti_units::{Drive, Hz, Resonance, SampleRate, Samples};

let controls = LadderControls {
    ladder_type: LadderType::LP24,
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
// A constant input converges to the DC gain of the loop, 1 / (1 + k), through the saturators.
assert!((output[511] - 0.1 / 3.0).abs() < 1e-3);
```

The diode ladder, the Sallen-Key filter and the state-variable filter are `Section`s of `tutti-dsp-section`: a `Filter` applies one to a block, carrying its coefficients from one design to the next on a ramp and resetting a channel a NaN reached. The Sallen-Key filter (`k = 2`) and the state-variable filter (`R = 0`) oscillate by themselves at a resonance of 1, as the Moog ladder does. The Sallen-Key filter is that of Zavalishin, *The Art of VA Filter Design*; the crate makes no claim about the Korg 35 or the MS-20. `tutti_dsp_section::Svf` is the linear state-variable filter; `SaturatedSvfCoefficients` is the one with the antisaturator in its damping.

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_analog_filter::{SallenKeyCoefficients, SallenKeyControls, SallenKeyMode, SallenKeySaturation};
use tutti_dsp_section::Filter;
use tutti_units::{Drive, Hz, Normalized, Resonance, SampleRate, Samples};

let controls = SallenKeyControls {
    mode: SallenKeyMode::LowPass,
    cutoff: Hz::new(1_000.0),
    resonance: Resonance::new(0.5).unwrap(),
    drive: Drive::UNITY,
    saturation: SallenKeySaturation::Asinh { linear_part: Normalized::new(0.3).unwrap() },
};
let design = SallenKeyCoefficients::<f32>::new(&controls, SampleRate::HZ_48000).unwrap();
let mut filter = Filter::new(ChannelCount::STEREO, design, Samples::new(64));
filter.jump_to_target();

let input = [0.1f32; 2 * 512];
let mut output = [0.0f32; 2 * 512];
let mut block = Block::new(
    Planes::new(&input, ChannelCount::STEREO).unwrap(),
    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
)
.unwrap();
filter.process(&mut block).unwrap();
// A constant input converges to the DC gain, 1, through the saturator.
assert!((output[511] - 0.1).abs() < 1e-3);
```

The crate is `no_std` (with `alloc` for the per-channel states), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers), `tutti-dsp-interpolation` (the ramp), `tutti-dsp-section` (the `Section` and `Filter`), `tutti-dsp-nonlinear` (the Newton solve and the saturator) and `num-complex`. The tutti crates outside this repository are git dependencies pinned by revision until they are on crates.io.

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of the controls of the ladders, the Sallen-Key filter and the saturated state-variable filter, and the vocabularies they name. It enables no `std`.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
