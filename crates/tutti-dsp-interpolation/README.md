# tutti-dsp-interpolation

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Linear interpolation of a value over a number of steps, for smoothing a parameter change so that it does not click. A `Ramp` moves from its current value to a new target in a fixed number of steps, reaches the target exactly, and produces the same values however the steps are split into blocks, because step `k` is computed from the two ends. It interpolates floats, read positions and sets of coefficients (anything that implements `Lerp`). The linear interpolation `lerp`, the Catmull-Rom `cubic_hermite` and the Lagrange weights `lagrange` are here too, for reading a signal at a fractional position, `FrameProgress` counts a move of a fractional number of frames, `FadeLaw` is the two gains of a crossfade, and `WindowedSinc` is the kernel of band-limited interpolation, a sinc low-pass tapered by a window, `BreakpointCurve` is a curve of breakpoints over musical time with a law per segment, and `Offset` and `Modulation` are a per-frame control signal and the law by which a runner adds it to a control.

```rust
use tutti_dsp_interpolation::Ramp;
use tutti_units::Samples;

let mut gain = Ramp::new(0.0f32).with_steps(Samples::new(4));
gain.retarget(1.0);
let values: Vec<f32> = gain.block(Samples::new(6)).collect();
assert_eq!(values, [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]);
```

The crate is `no_std` (with `alloc`), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers) and `tutti-dsp-window`. `tutti-units` is a git dependency pinned by revision until it is on crates.io.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of `Offset`, `FadeLaw`, `BreakpointCurve`, the range-checked `Steps` and the settings of the windowed-sinc kernel. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
