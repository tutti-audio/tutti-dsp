# tutti-dsp-splice

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Declicking a jump in a signal. Where what plays changes at once (a seek, a loop's wrap, an edit, a source that goes missing), the old signal runs on for 64 frames as a tail fading linearly to zero, and the new one takes what the tails leave of 1. So the gains sum to 1 at every frame, jumps may come at any spacing (tails add up and none is cut short), and sides that are the same material join exactly. A new side that starts where its material starts may enter at full instead, which keeps its attack.

```rust
use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_splice::{Entry, Splice};

let mut splice = Splice::<f32>::new(ChannelCount::MONO);
// What was playing, run on for 64 frames.
splice.jump(Planes::mono(&[1.0; 64]), Entry::Faded)?;

let mut out = [0.0f32; 96];
splice.compose(Planes::mono(&[-1.0; 96]), &mut PlanesMut::mono(&mut out))?;
assert_eq!(out[0], 1.0);
assert_eq!(out[64], -1.0);
# Ok::<(), tutti_buffers::BlockMismatch>(())
```

It is not a user's fade, an envelope or a loop's crossfade.

The crate is `no_std` (with `alloc`), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units) and [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers). Both are git dependencies pinned by revision until they are on crates.io.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
