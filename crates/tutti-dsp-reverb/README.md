# tutti-dsp-reverb

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Artificial reverberation: Freeverb, a feedback delay network, a plate, a spring, and the early-reflection and decorrelation stages that go with them. After Julius O. Smith, *Physical Audio Signal Processing*.

`Freeverb`, `FdnReverb` (a feedback delay network through a Householder, Hadamard, identity, reflection, circulant or dense orthogonal `Matrix`, each line absorbing as `Absorption` says, Jot's loop filter from the decay times of three bands, with a size, a diffusion and a modulation), `PlateReverb` (Dattorro's figure-eight tank) and `SpringReverb` (a dispersive loop) process a block, their decay controls moving on ramps they own. With the `fft` feature, `Shimmer` is an `FdnReverb` whose feedback goes partly through a pitch shifter, its gain bounded so that the loop never gains and its tail stated. `Network` is a reverb as a value that says how it decays and how long it rings without running it, and each reverb gives its own. `NestedAllPass` is a Gardner diffuser, an all-pass inside an all-pass. `EarlyReflections` is a tapped delay line, `ShoeboxRoom` makes its taps by the image-source method, and `Decorrelator` runs a `VelvetNoise` filter on each channel.

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_reverb::{FdnControls, FdnLayout, FdnReverb};
use tutti_units::{SampleRate, Seconds};

// Eight lines through a Householder matrix at 48 kHz: 3 s at DC, 1.5 s in the mid band and 0.6 s at Nyquist.
let rate = SampleRate::HZ_48000;
let mut reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 8), rate).unwrap();
reverb
    .retarget(&FdnControls {
        low: Some(Seconds::new(3.0)),
        mid: Some(Seconds::new(1.5)),
        high: Some(Seconds::new(0.6)),
        ..FdnControls::DEFAULT
    })
    .unwrap();
reverb.jump_to_target();

let mut input = [0.0f32; 4_800];
input[0] = 1.0;
let mut output = [0.0f32; 2 * 4_800];
let mut block = Block::new(
    Planes::mono(&input),
    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
)
.unwrap();
reverb.process(&mut block).unwrap();

// The network says the decay asked for, and the tail it declares covers the ring-out.
let [dc, nyquist] = reverb.network().rt60().map(Option::unwrap);
assert!((dc.get() - 3.0).abs() < 1e-6 && (nyquist.get() - 0.6).abs() < 1e-6);
assert!(reverb.tail(TAIL_FLOOR).samples().is_some());
```

The crate is `no_std` without `fft` (with `alloc` for the lines), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers), `tutti-dsp-delay-line` (the lines and all-passes), `tutti-dsp-section` (the damping one-pole), `tutti-dsp-interpolation` (the ramp), `tutti-dsp-lti` (the tail floor), `rand_xoshiro` and `rand_core` (the velvet-noise sequences) and `thiserror`. The tutti crates outside this repository are git dependencies pinned by revision until they are on crates.io.

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## Features

- `fft` (off by default): `Shimmer`. It depends on `tutti-dsp-stft` and makes the crate `std`.
- `serde` (off by default): `Serialize` and `Deserialize` of the feedback matrices, the layouts and controls of the reverbs, the shoebox room, the taps and all-passes, and the range-checked values. It enables no `std`.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
