# tutti-dsp-modulator

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](../../Cargo.toml)

Modulators (Udo Zölzer (ed.), *DAFX*, "Modulators and demodulators"; the "Frequency shifter" of Vadim Zavalishin, *The Art of VA Filter Design*).

`Tremolo` scales the input by a gain an LFO moves between unity and `1 - |depth|` (a negative depth swings it the other way). `AutoPan` places a stereo pair between left and right by an LFO under `tutti-dsp-spatial`'s equal-power law, so a source in both channels keeps its power. `RingModulator` multiplies the input by a sine carrier: a sine in gives its sum and difference frequencies and neither the carrier nor the input. `FrequencyShifter` moves every frequency by a shift in hertz, up or down, by single-sideband modulation of the quadrature pair of `tutti-dsp-recursive-design`'s `PhaseSplitter`; within its quadrature band the unwanted sideband is at most 44 dB down. Any cut of the stream into blocks renders the same bits.

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_modulator::{Tremolo, TremoloControls};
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
tremolo.process(&mut block).unwrap();
// The wave starts at zero, so the gain starts at `1 - depth / 2`: three quarters at half depth.
assert!((output[0] - 0.375).abs() < 1e-6);
```

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
