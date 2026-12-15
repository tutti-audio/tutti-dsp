# tutti-dsp

Signal-processing building blocks for audio in Rust, in small crates that each do one thing. They work over the views and floats of [tutti-buffers](https://github.com/tutti-audio/tutti-buffers) and the units of [tutti-units](https://github.com/tutti-audio/tutti-units), and are `no_std` (with `alloc`) unless a crate says otherwise.

## Crates

Level 0, which depends on no other crate of this repository:

| Crate | What it is |
|---|---|
| [`tutti-dsp-ramp`](crates/tutti-dsp-ramp) | A linear ramp that lands on its target in a set number of steps, read in closed form so that the values do not depend on the block size; linear and cubic interpolation. Depends on `tutti-units`. |
| [`tutti-dsp-one-pole`](crates/tutti-dsp-one-pole) | The one-pole smoother with error feedback, built from a time constant or a cutoff, and the attack and release follower. Depends on `tutti-units`. |
| [`tutti-dsp-oscillator`](crates/tutti-dsp-oscillator) | A band-limited sine, saw, square and triangle oscillator from an exact phase. Depends on `tutti-units`. |
| [`tutti-dsp-spectrum`](crates/tutti-dsp-spectrum) | Typed spectral data: one frame, a frames by columns grid, and the column axis (frequency bin, pitch class, coefficient, band) in the type; the magnitude and phase of a bin. Depends on `tutti-units`, `libm`, `thiserror` and `num-complex`. |

Later levels (filters, delays, dynamics, reverbs, analysis and the rest) are built on these as they are written. [`pending/`](pending) holds code of the first level-0 build that belongs to one of them; it is not part of the workspace.

## How the crates are cut

tutti-dsp is a set of crates in levels. A crate depends only on crates at a lower level, never on one beside it or above it.

- **Level 0 holds small crates of one concept each:** a ramp, a one-pole smoother, a band-limited oscillator, typed spectral data. A level-0 crate exists only for a concept that two or more families use. It depends on nothing but tutti-units (and tutti-buffers where it touches audio views).
- **Levels 1 to 3 hold family crates:** filters, delay lines, the FFT, dynamics, reverb, spatial audio, synthesis, analysis. Each is a coherent family that may be large, because what it holds belongs together.
- **No crate is a bag.** There is no `core`, `common` or `util` crate. A helper used by one family lives in that family. A helper used by several becomes a level-0 crate of its own, or moves to the lower crate whose type it is about.
- **A figure lives with the algorithm that designs it.** A one-pole coefficient from a time constant or a cutoff is `tutti-dsp-one-pole`'s; a biquad section is the filter crate's.
- **A policy lives with the algorithm that chooses it.** An oscillator that refuses to run backwards or past Nyquist clamps its own increment; the lower crate gives only the fact, `PhaseIncrement::NYQUIST`.
- **A lower crate gets only what is about its own types.** tutti-buffers gained `Block::check_channels`, because a block's shape is a buffer fact. A sidechain's "no key connected passes" stays in dynamics.

## Dependencies

`tutti-units` is a git dependency pinned by revision until it is on crates.io, and crates.io refuses a crate with a git dependency, so these crates are published after it (release-plz publishes in dependency order).

Every crate is `no_std` (with `alloc` where a crate says so), and builds for `wasm32-unknown-unknown` and for `x86_64-unknown-none`; CI checks both.

## Minimum Rust version

Rust 1.100, the toolchain `rust-toolchain.toml` pins. Raising it is a minor release.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
