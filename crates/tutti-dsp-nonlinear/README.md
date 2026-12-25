# tutti-dsp-nonlinear

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Nonlinear processing (Vadim Zavalishin, *The Art of VA Filter Design*, chapter 6, "Nonlinearities").

`Curve` is a memoryless waveshaping curve (`tanh`, `atan`, softsign, the hard clip, the triangle fold, two staircases and `TanhClip`, an asymmetric saturator whose even harmonics and DC offset a DC blocker removes after it); `Waveshape` pairs a curve with the order of `Antialiasing` it is shaped with, the antiderivative form of Parker, Zavalishin and Le Bivic, to the second order where the curve has an elementary second antiderivative; `Waveshaper` runs it over a block at a drive it ramps. `ChebyshevShaper` (a weight for each harmonic over the Chebyshev polynomials: a full-scale sine comes out as exactly those harmonics) and `Wavefolder` (the Lockhart wavefolder in closed form on `wright_omega`, after Esqueda, Pöntynen, Parker and Bilbao 2017) run at the same drive and take the first-order antialiasing. `newton` and `newton_warm` find a root with a fixed number `CAP` of Newton steps, a count you pass as a const generic (`NEWTON_CAP`, 2, suffices from a close closed-form guess), and `wright_omega` is the closed form of `a u + b e^u = q`. `DiodeClipper` (Yeh, Abel and Smith) and `TubeStage` (Koren's 12AX7 with its coupling DC blocker) are circuits solved by one capped Newton solve a sample, from a closed-form seed. `Hysteresis` (Jiles and Atherton) is magnetic hysteresis, solved along the effective field in a bounded number of steps. `rectify` takes a sample from itself through the half wave to the full wave by an amount.

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_nonlinear::{Curve, Waveshape, Waveshaper, WaveshaperControls};
use tutti_units::{Drive, Samples};

let mut shaper = Waveshaper::<f32>::new(
    ChannelCount::MONO,
    Waveshape::new(Curve::Tanh),
    Samples::new(240),
);
shaper.retarget(&WaveshaperControls { drive: Drive::new(3.0) }).unwrap();
shaper.jump_to_target();

let input = [0.5f32; 8];
let mut output = [0.0f32; 8];
let mut block = Block::new(
    Planes::new(&input, ChannelCount::MONO).unwrap(),
    PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
)
.unwrap();
shaper.process(None, &mut block).unwrap();
assert!((output[0] - 1.5f32.tanh()).abs() < 1e-6);
```

A control that is not a finite number is refused when it is given (`NonFiniteControl`). The tube stage and the diode clipper run through the subnormals in `f32`; wrap the render in `flush_denormals::with_no_denormals` where that matters.

The crate is `no_std` (with `alloc`), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers), `tutti-dsp-interpolation` (the ramps), `tutti-dsp-section` (the coupling DC blocker and the decay of a pole), `tutti-dsp-fir` (the oversampling factor an antialiasing order is counted at) `tutti-dsp-lti` (the tail floor) and `libm` (`cbrt`), and behind `param` on `tutti-param`. `tutti-units` and `tutti-buffers` are git dependencies pinned by revision until they are on crates.io.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of the curves and shapes, the controls, the material and the range-checked values. It enables no `std`.
- `param` (off by default): `ClipperDrive`, `TubeDrive` and `HysteresisDrive` are each a `tutti_param::ParamValue` that holds the drive's decibels, so each can be a `tutti_param::Param`. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
