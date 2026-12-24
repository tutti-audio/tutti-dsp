# tutti-dsp-chaos

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Chaos generators. The logistic and Henon maps are iterated once per sample (`Iterated`); the Lorenz and Rossler flows are integrated by fourth-order Runge-Kutta with a fixed step (`Integrated`, `rk4`). Parameters are range-checked types, the output is scaled to `[-1, 1]`, and an orbit that leaves its bound is put back at its start and counted, never latched. `retarget` moves a running orbit to other parameters and keeps its state.

```rust
use tutti_dsp_chaos::{Integrated, Lorenz, StepSize};

let step = StepSize::new(0.01).unwrap();
let mut lorenz = Integrated::<f64, _, 3>::new(Lorenz::classical(), step, [1.0, 1.0, 1.0]).unwrap();
let mut block = [0.0f64; 64];
lorenz.process(&mut block);
assert!(block.iter().all(|y| y.abs() <= 1.0));
assert_eq!(lorenz.resets(), 0);
```

The crate is `no_std`, has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), a git dependency pinned by revision until it is on crates.io.

## Features

- `param` (off by default): `LogisticRate`, `HenonA`, `HenonB`, `Coefficient` and `StepSize` are each a `tutti_param::ParamValue`, so each can be a `tutti_param::Param`. It enables no `std`.
- `serde` (off by default): `Serialize` and `Deserialize` of the range-checked parameters and of the maps and flows built from them. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
