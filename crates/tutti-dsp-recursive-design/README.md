# tutti-dsp-recursive-design

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Designs recursive (IIR) filters from a specification: given a filter type (low-pass or high-pass), an order and a cutoff, `Butterworth`, `ChebyshevI`, `ChebyshevII`, `Elliptic` and `LinkwitzRiley` return the coefficients as a `Sos`, a cascade of second-order sections. After Julius O. Smith, *Introduction to Digital Filters*, "Recursive Digital Filter Design", and Vadim Zavalishin, *The Art of VA Filter Design*, chapters 8 to 10. A design processes no audio: `tutti-dsp-section` runs the sections it computes. `Crossover` is the one runner here, built from this crate's designs; `PhaseSplitter` is a pair of chains of sections that a `Filter` runs.

A design takes the zeros, poles and gain of an analog prototype, maps them through the bilinear transform with prewarping at the cutoff (`prewarp`), and pairs the poles into second-order sections: a `Sos`. `Butterworth`, `ChebyshevI`, `ChebyshevII`, `Elliptic` and `LinkwitzRiley` make lowpass and highpass filters (`FilterType`) of an `Order` (a `LinkwitzRiley` one of a `LinkwitzRileyOrder`, LR4 being 4); `MatchedBell`, `Tilt` and `GraphicBands` the equalizers `tutti-dsp-section` has no design for; `Bessel` the filters of flattest group delay; `AnalogFilter` an analog filter in zero-pole-gain form with its `matched_z` digital image; `PolyphaseHalfBand` the all-pass coefficients of an elliptic IIR half-band filter; `CutDesign` holds the family and order of a cut filter as a value. A `Sos` keeps each section in direct form and in state-variable form, each derived from the analog stage, hands a `SeriesFilter` the `Series` it runs, and is an `Lti`: its response, poles, norms and tail are asked of the design. Each design that refuses a cutoff outside `(0, Nyquist)` has a `design_clamped` that moves it into `tutti_dsp_section::cutoff_range` and returns the cascade (`MatchedBell` also lowers its gain to what the pole decay allows, `Tilt` and `GraphicBands` clamp their gains); inside the ranges it is the fallible design, bit for bit. `CrossoverDesign` and `Crossover` are a Linkwitz-Riley band tree of up to six bands (`CrossoverDesign::clamped` takes any splits; their tail is read from the poles of the bands, with no run of the filter; `Crossover::process` takes a per-frame offset of each split, `CrossoverSignals`, read every 8 frames), and `PhaseSplitter` two all-pass chains whose outputs are 90 degrees apart.

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_recursive_design::{Butterworth, Order, FilterType};
use tutti_dsp_section::SeriesFilter;
use tutti_units::{Hz, SampleRate, Samples};

// A fourth-order Butterworth lowpass at 2 kHz: two sections, run as state-variable sections.
let rate = SampleRate::HZ_48000;
let design = Butterworth::new(FilterType::LowPass, Order::new(4).unwrap())
    .design(Hz::new(2_000.0), rate)
    .unwrap();
let sections = design.to_svf::<f32>();
let mut filter = SeriesFilter::new(ChannelCount::STEREO, &sections, Samples::new(16));

let input = [0.5f32; 2 * 64];
let mut output = [0.0f32; 2 * 64];
let mut block = Block::new(
    Planes::new(&input, ChannelCount::STEREO).unwrap(),
    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
)
.unwrap();
filter.process(&mut block).unwrap();
// A lowpass passes a constant: the output reaches the input.
assert!((output[2 * 64 - 1] - 0.5).abs() < 0.01);
```

The crate is `no_std` (with `alloc` for a `Crossover`'s states), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers) (the block), `tutti-dsp-interpolation` (the ramp), `tutti-dsp-section` (the sections), `tutti-dsp-lti`, `num-complex`, `libm` and `thiserror`. The tutti crates are git dependencies pinned by revision until they are on crates.io.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of the filter designs (as the arguments that make them, remade on read), of a `Sos` (its coefficients, checked on read), and of the range-checked values and vocabularies. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
