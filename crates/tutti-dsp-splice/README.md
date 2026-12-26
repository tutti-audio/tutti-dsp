# tutti-dsp-splice

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Remove the click when playback jumps from one place in a sound to another.

- Hide seeks, loop wraps, edits and missing audio with a fade of 64 frames.
- Keep a sharp start sharp, such as the hit of a drum.
- Jump as often as you like, on any number of channels.
- Safe to run in a real-time audio callback: composing and jumping never allocate.

## Example

```toml
[dependencies]
tutti-dsp-splice = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-buffers = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
```

The `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or Cargo builds two copies of `tutti-buffers` whose types do not match.

Playback jumps from a signal at 1 to one at -1. Halfway through the fade the two cancel:

```rust
use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_splice::{Entry, Splice};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut splice = Splice::<f32>::new(ChannelCount::MONO);
    // The old sound, as it would have gone on for 64 more frames.
    splice.jump(Planes::mono(&[1.0; 64]), Entry::Faded)?;

    // The new sound goes through `compose`, which mixes the fading old one into it.
    let mut out = [0.0f32; 96];
    splice.compose(Planes::mono(&[-1.0; 96]), &mut PlanesMut::mono(&mut out))?;
    assert_eq!((out[0], out[32], out[64]), (1.0, 0.0, -1.0));
    Ok(())
}
```

Read more with `cargo doc --open -p tutti-dsp-splice`.

The crate is `no_std` (with `alloc`). It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
