# tutti-dsp-chaos

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![CI](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml/badge.svg)](https://github.com/tutti-audio/tutti-dsp/actions/workflows/ci.yml)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Make unruly sounds and wobbles from chaos: rules that never quite repeat.

- Four classic systems: the logistic and Henon maps, the Lorenz and Rossler flows.
- Samples from -1 to 1, ready to hear or to move a setting with.
- The same start gives the same run every time.
- A run that escapes is started again and counted.
- Safe to run in a real-time audio callback: it never allocates.

## Example

```toml
[dependencies]
tutti-dsp-chaos = { git = "https://github.com/tutti-audio/tutti-dsp" }
```

A block of the Lorenz "butterfly":

```rust
use tutti_dsp_chaos::{Integrated, Lorenz, StepSize};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let step = StepSize::new(0.01).ok_or("step out of range")?;
    let mut lorenz = Integrated::<f64, _, 3>::new(Lorenz::classical(), step, [1.0, 1.0, 1.0])
        .ok_or("start out of bounds")?;
    let mut block = [0.0f64; 64];
    lorenz.process(&mut block);
    assert!(block.iter().all(|y| y.abs() <= 1.0));
    assert_eq!(lorenz.resets(), 0);
    Ok(())
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-chaos/src/lib.rs) says which system to use and what an escape is. Build it with `cargo doc --open -p tutti-dsp-chaos`.

The crate is `no_std`. The optional `serde` feature saves and loads parameters; `param` lets another thread change them. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
