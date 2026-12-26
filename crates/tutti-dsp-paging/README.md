# tutti-dsp-paging

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Play recordings too long to keep in memory, loading them from disk a piece at a time.

- Keeps only the part about to be heard, in a fixed amount of memory.
- Says what to load next, and in what order. Reading the file is up to you.
- The audio thread never allocates, locks or waits.
- A piece that arrives late fades out and back in, with no click.

## Example

```toml
[dependencies]
tutti-dsp-paging = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-dsp-sample = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-buffers = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

Each `rev` must be the one in tutti-dsp's [`Cargo.toml`](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml), or Cargo builds two copies of a crate whose types do not match.

One page of a sample is loaded on one side and read on the other (in one thread here):

```rust
use core::num::NonZeroUsize;
use tutti_buffers::ChannelCount;
use tutti_dsp_paging::{Page, PageShape, Step, paging};
use tutti_dsp_sample::FrameAccess;
use tutti_units::Samples;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A mono sample of 100 frames in pages of 16, with two slots.
    let page = NonZeroUsize::new(16).ok_or("a page has frames")?;
    let shape = PageShape::new(Samples::new(100), ChannelCount::MONO, page)?;
    let ahead = NonZeroUsize::new(2).ok_or("two slots")?;
    let (mut planner, mut slots) = paging::<f32>(shape, ahead, 0);

    // Loading side: say which frames are about to sound, and load the page.
    let mut plan = planner.plan();
    plan.ahead(&[Samples::new(40)..Samples::new(50)])?;
    let Step::Load(loading) = plan.step() else { return Err("no page wanted".into()) };
    let mut filling = loading.fill(Page::new(shape)).map_err(|_| "wrong shape")?;
    filling.plane_mut(0).ok_or("no channel")?.fill(0.5);
    let swap = filling.send();

    // Audio side: install it and answer.
    let answer = slots.install(swap);
    assert_eq!(slots.get(0, 40), Some(0.5));

    // Loading side: take the answer.
    planner.answered(answer).map_err(|_| "not this planner's")?;
    Ok(())
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-paging/src/lib.rs) says which type to use for what. Build it with `cargo doc --open -p tutti-dsp-paging`.

The crate is `no_std` (with `alloc`). The optional `serde` feature saves and loads streaming settings. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
