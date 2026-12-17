# tutti-dsp-two-pole

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Nonlinear two-pole analog filter models after Vadim Zavalishin, *The Art of VA Filter Design*: the Sallen-Key filter (section 5.8) with the asymptotically linear saturator of section 6.3 in its feedback, and the state-variable filter (chapter 4) with the antisaturator of section 6.11 in its damping and a morph from low-pass through notch to high-pass.

Each is a `Section` of `tutti-dsp-section`: a `Filter` applies it to a block, carrying its coefficients from one design to the next on a ramp and resetting a channel a NaN reached. Each is a zero-delay feedback loop of trapezoidal integrators with the cutoff prewarped, so its small-signal response is the bilinear image of the analog transfer function; the nonlinear loop is the scalar equation of section 6.4, solved by a fixed number of Newton steps. At a resonance of 1 the Sallen-Key filter (`k = 2`) and the state-variable filter (`R = 0`) oscillate by themselves at the cutoff. The crate is `no_std`, has no `unsafe`, and builds for `wasm32-unknown-unknown`.

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_section::Filter;
use tutti_dsp_two_pole::{SallenKeyCoefficients, SallenKeyControls, SallenKeyMode, SallenKeySaturation};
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
// A constant input settles at the DC gain, 1, through the saturator.
assert!((output[511] - 0.1).abs() < 1e-3);
```

The crate depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), `tutti-dsp-interpolation` (the ramp), `tutti-dsp-section` (the `Section` and `Filter`), `tutti-dsp-nonlinear` (the Newton solve) and `num-complex`, and its tests on [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers). The tutti crates outside this repository are git dependencies pinned by revision until they are on crates.io.

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
