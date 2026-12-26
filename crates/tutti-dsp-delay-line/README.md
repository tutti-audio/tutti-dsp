# tutti-dsp-delay-line

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Add echoes to audio, and build the effects that come from very short echoes.

- Stereo and multi-channel echo, with ping-pong, timed in seconds or in musical notes.
- Settings that change while the sound plays, without clicks.
- Comb and all-pass filters, the parts that reverbs are made of.
- A raw delay line that can read between two samples.
- Safe to run in a real-time audio callback: processing never allocates.

## Example

```toml
[dependencies]
tutti-dsp-delay-line = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

The `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or Cargo builds two copies of `tutti-units` whose types do not match.

One click in, and an echo every 4 samples, each half as loud as the last:

```rust
use core::num::NonZeroUsize;
use tutti_dsp_delay_line::{CombFilter, CombForm};
use tutti_units::Bipolar;

fn main() {
    let mut echo = CombFilter::<f32>::new(
        CombForm::Feedback,
        NonZeroUsize::new(4).unwrap(),
        Bipolar::new(0.5).unwrap(),
    );
    let mut audio = [0.0f32; 13];
    audio[0] = 1.0;
    echo.process(&mut audio);
    assert_eq!((audio[4], audio[8], audio[12]), (1.0, 0.5, 0.25));
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-delay-line/src/lib.rs) says which type to use for what. Build it with `cargo doc --open -p tutti-dsp-delay-line`.

The crate is `no_std` (with `alloc`). The optional `serde` feature saves and loads settings. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
