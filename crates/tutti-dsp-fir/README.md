# tutti-dsp-fir

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Finite impulse response (FIR) filters: cut frequencies, change the sample rate, and apply the sound of a room or cabinet, without bending the shape of a wave.

- Low-pass, high-pass, band-pass and band-stop design from frequencies in hertz.
- Equiripple (Remez) design, and linear-phase design from an equalizer's curve.
- Oversampling by 2, 4 or 8.
- Partitioned convolution for long impulse responses, mono to matrix.

Choose FIR when the wave must keep its shape, and a recursive filter (`tutti-dsp-recursive-design`) when cost or delay matters most.

## Example

```toml
[dependencies]
tutti-dsp-fir = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-buffers = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

The `rev` is the one this repository builds with, so that the types are the same.

Cut everything above 4 kHz:

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fir::{FirDesign, FirFilter, FirResponse};
use tutti_units::{Hz, SampleRate};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let low_pass = FirResponse::LowPass { cutoff: Hz::new(4_000.0) };
    let fir = FirDesign::new(low_pass, Hz::new(1_000.0)).design(SampleRate::HZ_48000)?;
    let mut filter = FirFilter::<f64>::new(ChannelCount::MONO, &fir);

    // A constant signal is far below the cutoff, so it comes through unchanged.
    let input = vec![0.5; fir.len().get() * 2];
    let mut output = vec![0.0; input.len()];
    filter.process(&mut Block::new(Planes::mono(&input), PlanesMut::mono(&mut output))?)?;
    assert!((output[output.len() - 1] - 0.5).abs() < 1e-9);
    Ok(())
}
```

The [documentation of the crate](https://github.com/tutti-audio/tutti-dsp/blob/main/crates/tutti-dsp-fir/src/lib.rs) says which type to use for what. Build it with `cargo doc --open --all-features -p tutti-dsp-fir`.

The crate is `no_std` (with `alloc`) unless the `fft` feature is on; that feature adds convolution and the FFT-based designs. The `serde` feature saves and loads designs. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
