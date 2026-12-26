# tutti-dsp-recursive-design

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Recursive (IIR) filter design: turn "cut everything below 80 Hz" into the numbers a filter runs with.

- Butterworth, Chebyshev, elliptic, Bessel and Linkwitz-Riley low-pass and high-pass filters.
- Crossovers of up to six bands.
- Bell, tilt and graphic equalizers.
- A cheap 2, 4 or 8 times oversampler, and a 90 degree phase splitter.

Choose a recursive filter when cost or delay matters, and an FIR filter (`tutti-dsp-fir`) when the wave must keep its shape.

## Example

```toml
[dependencies]
tutti-dsp-recursive-design = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-dsp-section = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-buffers = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

The `rev` is the one this repository builds with, so that the types are the same.

Cut everything above 2 kHz from a stereo signal:

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_recursive_design::{Butterworth, FilterType, Order};
use tutti_dsp_section::SeriesFilter;
use tutti_units::{Hz, SampleRate, Samples};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let design = Butterworth::new(FilterType::LowPass, Order::new(4).ok_or("order")?)
        .design(Hz::new(2_000.0), SampleRate::HZ_48000)?;
    let sections = design.to_svf::<f32>();
    let mut filter = SeriesFilter::new(ChannelCount::STEREO, &sections, Samples::new(16));

    // A constant signal is far below the cutoff, so it comes through once the filter has started.
    let input = [0.5f32; 2 * 64];
    let mut output = [0.0f32; 2 * 64];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::STEREO)?,
        PlanesMut::new(&mut output, ChannelCount::STEREO)?,
    )?;
    filter.process(&mut block)?;
    assert!((output[127] - 0.5).abs() < 0.01);
    Ok(())
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-recursive-design/src/lib.rs) says which filter to use for what. Build it with `cargo doc --open -p tutti-dsp-recursive-design`.

The crate is `no_std` (with `alloc`). The optional `serde` feature saves and loads designs. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
