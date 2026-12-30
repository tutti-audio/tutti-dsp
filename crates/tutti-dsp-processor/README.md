# tutti-dsp-processor

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Know when an audio processor has died away, so you can stop calling it and start again later.

- One trait, `StatefulProcessor`: latency, tail, rest, glides, skipping silence and reset.
- It is object safe, so a host can hold reverbs, compressors and its own effects together.
- With the `check` feature, one function tests that a processor's answers are true.

## Example

```toml
[dependencies]
tutti-dsp-processor = { git = "https://github.com/tutti-audio/tutti-dsp" }
```

Skip every processor of a chain at once, when none has anything left to say:

```rust
use tutti_dsp_processor::StatefulProcessor;
use tutti_dsp_processor::tutti_units::Samples;

fn skip(chain: &mut [Box<dyn StatefulProcessor>], frames: Samples) -> bool {
    let idle = chain.iter().all(|p| p.is_at_rest() && !p.is_ramping());
    if idle {
        for processor in chain {
            processor.advance(frames);
        }
    }
    idle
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
