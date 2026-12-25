# tutti-dsp-dynamics

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Dynamics: processors that shape a signal by its level, and the loudness of ITU-R BS.1770.

A *key* (a side-chain) is the signal a processor measures to decide how much gain to apply; by default it is the processor's own input.

- The level: `Follower`, a one-pole with an attack and a release, and `Detector` over a `Peak` or a `MeanSquare` measure. `key_levels` and `expect_key` read the loudest channel of a side-chain.
- The curves: a `GainCurve` is a static gain computer, a level in dB mapped to a gain change in dB. `CompressorCurve` (a threshold, a ratio and a knee), its upward counterparts `UpwardCompressorCurve` (lifts the levels under the threshold) and `UpwardExpanderCurve` (lifts the levels over it), each lifting by at most its `range`, and `LimiterCurve`.
- The processors, each linked across its channels and each with a side-chain where it makes sense: `Dynamics` (a detector, then the curve, then the smoothing of the gain change with the attack as the processing deepens and the release as it eases; the curve's type is the kind, so `Dynamics<f32, CompressorCurve>` is a compressor), `Gate` (a gate and a downward expander), `Limiter` (a lookahead limiter: its gain ramps down over the lookahead and no output sample is over its ceiling; `Limiter::true_peak` limits the peaks between samples too, to within `TRUE_PEAK_MARGIN`, measured on a copy of the signal oversampled four times), `Brickwall`, `TransientShaper` (with the `TransientDetector`, which positions each attack to the sample), `Leveller`, `DynamicEq` (centre, `Q`, threshold, times and range offset by signals), `Multiband` (a compressor per band of a Linkwitz-Riley crossover, each band's threshold, makeup and times offset per frame and its splits every 8 frames) and `EnvelopeFilter` (base, depth, `Q` and times offset by signals).
- The loudness: `KWeighting`, `ChannelWeights`, the `LoudnessMeter` (the gated integrated loudness of BS.1770-5, the momentary and short-term windows of EBU Tech 3341, and the loudness range of EBU Tech 3342) and the `TruePeakMeter` of BS.1770-5 Annex 2.

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_dynamics::{CompressorCurve, Dynamics, DynamicsSignals, GAIN_RAMP};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_units::{CompressionRatio, Db, SampleRate};

let rate = SampleRate::HZ_48000;
let curve = CompressorCurve::new(Db::new(-20.0), Some(CompressionRatio::new(4.0).unwrap()), Db::new(0.0)).unwrap();
let mut compressor =
    Dynamics::<f32, _>::new(ChannelCount::MONO, rate, GAIN_RAMP.to_samples_ceil(rate), curve);

let input = [1.0f32; 64]; // 20 dB over the threshold
let mut output = [0.0f32; 64];
let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
// A compressor on its own signal listens to its input.
// Nothing drives the controls.
let zeros = [0.0f32; 64];
let still = Modulation { law: Offset::Linear, frames: &zeros };
let signals = DynamicsSignals { threshold: still, makeup: still, attack: still, release: still };
compressor.process(signals, block.input(), &mut block).unwrap();
// 4:1 over -20 dB takes 20 dB over to 5 dB over: a reduction of 15 dB.
assert!((output[0] - 10f32.powf(-15.0 / 20.0)).abs() < 1e-5);
```

Every processor takes a block of `tutti-buffers`, allocates when it is built and never after, and reports its `latency` and its `tail(floor)`, how long after the signal goes silent it keeps moving to `floor`. A control that is a number is checked when it is given (`retarget` returns a `ControlsError` that names it and changes nothing; `retarget_clamped` and the curves' `clamped` move every control into its range instead and refuse none), and a control that moves a gain ramps. A key sample that is not finite reads as quiet, so it cannot hold a detector; one in the signal resets the recursion of its channel after the block. A processor with a filter in it runs through the subnormals in `f32`; wrap the render in `flush_denormals::with_no_denormals` where that matters. The crate is `no_std` with `alloc`, has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers), `tutti-dsp-interpolation`, `tutti-dsp-section`, `tutti-dsp-delay-line` (the lookahead), `tutti-dsp-recursive-design` (the crossover), `tutti-dsp-fir` (the oversampler of the true-peak detector), `tutti-dsp-lti` (the tail floor), `num-complex` and `thiserror`. The tutti crates outside this repository are git dependencies pinned by revision until they are on crates.io.

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of the controls and curves of the compressor, gate, limiter, leveller and the other processors, the multiband and dynamic equalizer designs, the K-weighting and the channel weights. It enables no `std`.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
