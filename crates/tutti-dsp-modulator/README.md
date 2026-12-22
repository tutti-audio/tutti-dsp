# tutti-dsp-modulator

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Modulators (Udo Zölzer (ed.), *DAFX*, "Modulators and demodulators"; the "Frequency shifter" of Vadim Zavalishin, *The Art of VA Filter Design*).

`Tremolo` scales the input by a gain an LFO moves between unity and `1 - |depth|` (a negative depth swings it the other way). `AutoPan` places a stereo pair between left and right by an LFO under `tutti-dsp-spatial`'s equal-power law, so a source in both channels keeps its power. `RingModulator` multiplies the input by a sine carrier: a sine in gives its sum and difference frequencies and neither the carrier nor the input. `FrequencyShifter` moves every frequency by a shift in hertz, up or down, by single-sideband modulation of the quadrature pair of `tutti-dsp-recursive-design`'s `PhaseSplitter`; within its quadrature band the unwanted sideband is at most 44 dB down. Any cut of the stream into blocks renders the same bits.

Each effect takes per-frame offsets of the controls a signal moves (the rate and depth of `Tremolo` and `AutoPan`, the frequency of `RingModulator`, the shift of `FrequencyShifter`): `process` is given a signals struct of required `Modulation`s (`tutti-dsp-interpolation`), added frame by frame to the control's value by their law and clamped into the control's range. A signal of zeros is the control alone, bit for bit.

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_modulator::{Tremolo, TremoloControls, TremoloSignals};
use tutti_dsp_oscillator::LfoWave;
use tutti_units::{SampleRate, Samples};

let mut tremolo = Tremolo::new(
    ChannelCount::STEREO,
    SampleRate::HZ_48000,
    LfoWave::Sine,
    &TremoloControls::DEFAULT,
    Samples::new(240),
);

let input = [0.5f32; 2 * 64];
let mut output = [0.0f32; 2 * 64];
let mut block = Block::new(
    Planes::new(&input, ChannelCount::STEREO).unwrap(),
    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
)
.unwrap();
// Nothing drives the rate or the depth: both signals are zeros.
let zeros = [0.0f32; 64];
let rate = Modulation { law: Offset::Octaves, frames: &zeros };
let depth = Modulation { law: Offset::Linear, frames: &zeros };
tremolo.process(TremoloSignals { rate, depth }, &mut block).unwrap();
// The wave starts at zero, so the gain starts at `1 - depth / 2`: three quarters at half depth.
assert!((output[0] - 0.375).abs() < 1e-6);
```

The crate is `no_std` (with `alloc` for the per-channel states), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers), `tutti-dsp-interpolation` (the ramp and the per-frame offsets), `tutti-dsp-oscillator` (the LFO and the carrier), `tutti-dsp-section`, `tutti-dsp-recursive-design` (the phase splitter), `tutti-dsp-spatial` (the pan law) and `tutti-dsp-lti` (the tail floor). The tutti crates outside this repository are git dependencies pinned by revision until they are on crates.io.

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of the controls of the tremolo, auto-pan, ring modulator and frequency shifter. It enables no `std`.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
