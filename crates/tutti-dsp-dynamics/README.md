# tutti-dsp-dynamics

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](../../Cargo.toml)

Dynamics: processors that shape a signal by its level, and the loudness of ITU-R BS.1770.

- The level: `Follower`, a one-pole with an attack and a release, and `Detector` over a `Peak` or a `MeanSquare` measure. `key_levels` and `expect_key` read the loudest channel of a side-chain.
- The curves: `CompressorCurve` (after Giannoulis, Massberg and Reiss 2012) and `LimiterCurve`.
- The processors, each linked across its channels and each with a side-chain where it makes sense: `Compressor`, `Gate` (a gate and a downward expander), `Limiter` (a lookahead limiter, with a true-peak detector from the `fir` crate's oversampler), `Brickwall`, `TransientShaper` (with the `TransientDetector`, which positions each attack to the sample), `Leveller`, `DynamicEq`, `Multiband` (a compressor per band of a Linkwitz-Riley crossover, each band's threshold drivable per frame) and `EnvelopeFilter`.
- The loudness: `KWeighting`, `ChannelWeights`, the `LoudnessMeter` (momentary, short-term and gated integrated) and the `TruePeakMeter` of Annex 2.

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_dynamics::{Compressor, CompressorControls, CompressorSignals, GAIN_RAMP};
use tutti_units::{CompressionRatio, Db, SampleRate};

let rate = SampleRate::HZ_48000;
let mut compressor =
    Compressor::<f32>::new(ChannelCount::MONO, rate, GAIN_RAMP.to_samples_ceil(rate));
compressor
    .retarget(&CompressorControls {
        threshold: Db::new(-20.0),
        ratio: CompressionRatio::new(4.0),
        ..CompressorControls::default()
    })
    .unwrap();

let input = [1.0f32; 64]; // 20 dB over the threshold
let mut output = [0.0f32; 64];
let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
// A compressor on its own signal listens to its input.
compressor.process(CompressorSignals::default(), block.input(), &mut block).unwrap();
// 4:1 over -20 dB takes 20 dB over to 5 dB over: a reduction of 15 dB.
assert!((output[0] - 10f32.powf(-15.0 / 20.0)).abs() < 1e-5);
```

Every processor takes a block of `tutti-buffers`, allocates when it is built and never after, and reports its `latency` and its `tail`. A control that is a number is checked when it is given (`retarget` returns a `ControlsError` that names it and changes nothing), and a control that moves a gain ramps. A NaN or an infinity in a key reads as quiet or as the largest level, so it does not latch; one in the signal resets the recursion of its channel after the block. The crate is `no_std` with `alloc`.

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
