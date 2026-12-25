# tutti-dsp-oscillator

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

A band-limited oscillator that generates a sine, saw, square or triangle wave, and an `Lfo` for modulating parameters (a sine, triangle, square, pulse, saw, sample-and-hold, once or twice a cycle, or smooth-random wave; a step sequence; a sum of waves at ratios of the rate; an optional count of cycles; the random waves hash an index under a seed, so they are a function of the clock). The saw, square and triangle are computed with PolyBLEP correction after V. Välimäki and A. Huovilainen, "Antialiasing Oscillators in Subtractive Synthesis", IEEE Signal Processing Magazine, 2007, and PolyBLAMP (after F. Esqueda, V. Välimäki and S. Bilbao, "Rounding Corners with BLAMP", DAFx-16, 2016) for the triangle's corners, which removes most of the aliasing that a plain waveform has. A `PulseOscillator` is a pulse wave whose duty cycle is an argument of each sample, with the same correction at both edges, and a `SyncedOscillator` is hard sync, the reset of the phase by a master corrected as a jump (PolyBLEP) and a change of slope (PolyBLAMP). A `Blit` is a band-limited impulse train, every harmonic below Nyquist at equal amplitude (T. Stilson and J. Smith, "Alias-Free Digital Synthesis of Classic Analog Waveforms", ICMC 1996). A `MinBlepOscillator` (saw or square) and a `MinBlepSynced` (hard sync) add a `MinBlep` at each jump: the minimum-phase band-limited step of E. Brandt, "Hard Sync Without Aliasing", ICMC 2001, kept in a `MinBlepTable` of any step given to it; `min_blep_step` of `tutti-dsp-fir` (its `fft` feature, which needs `std`) designs the standard one from a windowed sinc. The correction is causal, so the wave keeps the naive wave's phase. The phase is a 64-bit integer count of `2^-64` cycles, so it does not accumulate floating-point drift however long the oscillator runs. The wave is computed in `f32` or `f64`, whichever you ask for. `OscillatorStep::signed` runs an `Oscillator` or a `PulseOscillator` backwards below 0 Hz, for linear FM through 0 Hz, and `Oscillator::tick_modulated` reads the wave at an offset from its phase, for phase modulation. `Unison` is the law of unison: from a detune, a spread and a blend it gives each of up to eight copies of a note a frequency ratio, a pan position and a gain, evenly spaced or as A. Szabo's measurement of the supersaw, and `UnisonOscillator` is the oscillator of those copies: up to eight phases read side by side as a sine, saw, triangle or pulse (less its mean) into a stereo pair, in `f32` from 32-bit phases, with its steps, gains and width set at once or ramped.

```rust
use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
use tutti_units::{Hz, SampleRate};

let mut osc = Oscillator::new(OscillatorWave::Sine);
let step = OscillatorStep::<f32>::new(Hz::new(12_000.0), SampleRate::HZ_48000);
assert_eq!(osc.tick(step), 0.0);
assert!((osc.tick(step) - 1.0).abs() < 1e-6); // 12 kHz at 48 kHz is a quarter cycle per sample
```

The crate is `no_std` (with `alloc`), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units) only. `tutti-units` is a git dependency pinned by revision until it is on crates.io.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of the wave choices, of the unison law and of the minBLEP table. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
