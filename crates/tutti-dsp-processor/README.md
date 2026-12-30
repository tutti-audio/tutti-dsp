# tutti-dsp-processor

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Know when an audio processor has died away, so you can stop calling it and start again later.

- One trait, `StatefulProcessor`: latency, tail, rest, ramps, skipping silence and reset.
- `SilenceSkipper` counts the silence and says when a processor may be skipped.
- It is object safe, so a host can keep reverbs, compressors and its own effects in one list.
- With the `check` feature, one function tests that a processor's answers are true.

## Example

```toml
[dependencies]
tutti-dsp-processor = { git = "https://github.com/tutti-audio/tutti-dsp" }
```

Skip a processor while its input is silent and it has nothing left to say. Every change of a
setting goes through `change`, so the silence is counted again:

```rust
use tutti_dsp_processor::tutti_units::{Db, Samples};
use tutti_dsp_processor::{Input, Ran, SilenceSkipper, StatefulProcessor};

fn silent_block(skipper: &mut SilenceSkipper<Box<dyn StatefulProcessor>>) -> Ran {
    // `Input::Silent` says that every input is: the signal, side-chains and per-frame signals.
    skipper.run(Samples::new(64), Input::Silent, |_processor| {
        // Process the block here.
    })
}
```

To test your own implementation, add the feature in your dev-dependencies and call
`check_stateful_processor` from a test, saying whether its `reset` gives what silence gives or
what a new one gives:

```toml
[dev-dependencies]
tutti-dsp-processor = { git = "https://github.com/tutti-audio/tutti-dsp", features = ["check"] }
```

Read more with `cargo doc --open -p tutti-dsp-processor --all-features`.

The crate is `no_std` (the `check` feature needs `alloc`). It needs Rust 1.100 or later; that
minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
