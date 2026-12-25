# tutti-dsp-time-varying-delay

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Flanger, chorus, vibrato and phaser effects: a delay line read at a delay that an oscillator sweeps, and a chain of swept all-pass filters.

`ModulatedDelay` is a delay line of any width read at a delay an LFO sweeps, with recirculation that cannot grow however the delay moves. Flanging, chorus and vibrato are one structure with different numbers, so they are values of `Sweep` (`Sweep::FLANGER`, `Sweep::CHORUS`, `Sweep::vibrato`) and not types. `Vibrato` is a modulated delay told a pitch swing in cents, whose centre, swing and rate `VibratoSignals` move at every frame. `Phaser` is a chain of first-order all-pass sections whose break frequency an LFO sweeps across a `SweepRange`, with recirculation. Both output the wet signal: the sum with the direct signal, which makes the notches, is the caller's mix. A delay that the caller moves is clamped to `DELAY_SLEW`, because a moving delay is a pitch bend; the sweep's own moves are the effect and are read in closed form, so any cut of the stream into blocks renders the same bits. `ModulatedDelaySignals` move the modulated delay's centre, depth, rate and feedback at every frame: an offset is added to the control's ramped value and is not smoothed. A NaN or an infinity that reaches a channel is dropped with it after the block that wrote it.

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_delay_line::DelayTime;
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_time_varying_delay::{
    ModulatedDelay, ModulatedDelayLayout, ModulatedDelaySignals, Sweep,
};
use tutti_units::{Phase, SampleRate, Samples, Seconds};

// A stereo flanger, the channels half a cycle apart.
let layout = ModulatedDelayLayout::new(
    ChannelCount::STEREO,
    SampleRate::HZ_48000,
    DelayTime::new(Seconds::new(0.02)).unwrap(),
    Samples::new(240),
)
.with_spread(Phase::new(0.5).unwrap());
let mut flanger = ModulatedDelay::<f32>::new(&layout, &Sweep::FLANGER);

let input = [0.25f32; 2 * 64];
let mut output = [0.0f32; 2 * 64];
let mut block = Block::new(
    Planes::new(&input, ChannelCount::STEREO).unwrap(),
    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
)
.unwrap();
// Nothing drives the controls: the offsets are zeros.
let zeros = [0.0f32; 64];
let still = Modulation { law: Offset::Linear, frames: &zeros };
let signals = ModulatedDelaySignals { centre: still, depth: still, rate: still, feedback: still };
flanger.process(signals, &mut block).unwrap();
// The wet signal starts silent: it is the input delayed by about a millisecond.
assert_eq!(output[0], 0.0);
```

The crate is `no_std` (with `alloc` for the lines), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers), `tutti-dsp-delay-line` (the line a sweep reads), `tutti-dsp-section` (the phaser's all-pass stages), `tutti-dsp-oscillator` (the LFO), `tutti-dsp-interpolation` (the ramps) and `thiserror`. The tutti crates outside this repository are git dependencies pinned by revision until they are on crates.io.

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of the sweep and phaser controls, the sweep range and the two layouts. It enables no `std`.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
