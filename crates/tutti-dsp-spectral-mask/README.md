# tutti-dsp-spectral-mask

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Change a sound frequency by frequency. Audio is measured in short frames, each split into
frequency bins, and a mask gives every bin a gain from 0 to 1.

- Noise removal, with a measured noise profile or a tracker that follows the noise.
- Harmonic/percussive separation, to split sustained tones from drum hits.
- Cross-synthesis, to give one sound the tone colour of another.
- The masks are `no_std`, with `alloc`. The `stft` feature runs them on audio.

## Example

At 48 kHz with 1024-sample frames, a 1.5 kHz sine lands on bin 32. Spectral subtraction keeps
that bin and removes the hiss around it:

```toml
[dependencies]
tutti-dsp-spectral-mask = { git = "https://github.com/tutti-audio/tutti-dsp" }
tutti-spectrum = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
```

```rust
use tutti_dsp_spectral_mask::{GainRule, OverSubtraction, SpectralFloor, SpectralSubtraction};
use tutti_spectrum::{Spectrum, SpectrumMut};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The size of each of 513 bins: hiss of 1, and a sine of 101 on bin 32.
    let noise = [1.0f64; 513];
    let mut noisy = noise;
    noisy[32] = 101.0;

    let mut rule = SpectralSubtraction::new(
        OverSubtraction::new(1.0).unwrap(),
        SpectralFloor::new(0.0).unwrap(),
    );
    let mut mask = [0.0f64; 513];
    rule.gains(Spectrum::new(&noisy), Spectrum::new(&noise), SpectrumMut::new(&mut mask))?;

    assert_eq!(mask[33], 0.0);
    assert!((mask[32] - 100.0 / 101.0).abs() < 1e-12);
    Ok(())
}
```

## Where to read more

The crate documentation (`cargo doc --features stft --open`) shows noise removal on audio and
says which type to use.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
