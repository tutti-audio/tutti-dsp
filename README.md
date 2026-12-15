# tutti-dsp

Signal-processing building blocks for audio in Rust, in small crates that each do one thing. They work over the views and floats of [tutti-buffers](https://github.com/tutti-audio/tutti-buffers) and the units of [tutti-units](https://github.com/tutti-audio/tutti-units), and are `no_std` (with `alloc`) unless a crate says otherwise.

## Crates

Level 0, which depends on no other crate of this repository:

| Crate | What it is |
|---|---|
| [`tutti-dsp-ramp`](crates/tutti-dsp-ramp) | A linear ramp that lands on its target in a set number of steps, read in closed form so that the values do not depend on the block size; linear and cubic interpolation. Depends on `tutti-units` and `libm`. |
| [`tutti-dsp-one-pole`](crates/tutti-dsp-one-pole) | The one-pole smoother with error feedback and the attack and release follower. Depends on `tutti-units` and `libm`. |
| [`tutti-dsp-oscillator`](crates/tutti-dsp-oscillator) | A band-limited sine, saw, square and triangle oscillator from an exact phase. Depends on `tutti-units` and `tutti-buffers`. |
| [`tutti-dsp-spectrum`](crates/tutti-dsp-spectrum) | Typed spectral data: one frame, a frames by columns grid, and the column axis (frequency bin, pitch class, coefficient, band) in the type; the magnitude and phase of a bin. Depends on `tutti-units`, `libm`, `thiserror` and `num-complex`. |

Later levels (filters, delays, dynamics, reverbs, analysis and the rest) are built on these as they are written. [`pending/`](pending) holds code of the first level-0 build that belongs to one of them; it is not part of the workspace.

## Dependencies

`tutti-units` and `tutti-buffers` are git dependencies pinned by revision until they are on crates.io, and crates.io refuses a crate with a git dependency, so these crates are published after them (release-plz publishes in dependency order).

## Minimum Rust version

Rust 1.100, the toolchain `rust-toolchain.toml` pins. Raising it is a minor release.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
