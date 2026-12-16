# tutti-dsp-delay-line

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](../../Cargo.toml)

Delay lines (Julius O. Smith, *Physical Audio Signal Processing*).

`DelayLine` stores a fixed number of frames and reads any earlier one back, at a whole or a fractional delay, with nearest, linear or cubic Hermite interpolation.

```rust
use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
use tutti_units::{ReadPosition, Samples};

let mut line = DelayLine::<f32>::new(Samples::new(8));
for x in [0.0, 1.0, 0.0] {
    line.push(x);
}
let half = ReadPosition::new((1 << 32) + (1 << 31));
assert_eq!(line.read(half, InterpolationMode::Linear), 0.5);
```

The crate is `no_std`, has no `unsafe`, and builds for `wasm32-unknown-unknown`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
