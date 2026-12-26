# tutti-dsp-interpolation

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Smooth changes and in-between values, for audio.

- Glide a volume or a delay time to a new value without a click.
- Read a recording between two of its samples, simply or with high quality.
- Draw automation over beats, shape fades, and crossfade one sound into another.
- Safe to read in a real-time audio callback: reading never allocates.

## Example

```toml
[dependencies]
tutti-dsp-interpolation = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

The `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or Cargo builds two copies of `tutti-units` whose types do not match.

A gain that rises over four frames, so that switching a sound on does not click:

```rust
use tutti_dsp_interpolation::Ramp;
use tutti_units::Samples;

fn main() {
    let mut gain = Ramp::new(0.0f32).with_steps(Samples::new(4));
    gain.retarget(1.0);
    let values: Vec<f32> = gain.block(Samples::new(6)).collect();
    assert_eq!(values, [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]);
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-interpolation/src/lib.rs) says which type to use for what. Build it with `cargo doc --open -p tutti-dsp-interpolation`.

The crate is `no_std` (with `alloc`). The optional `serde` feature saves and loads curves, laws and kernels. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
