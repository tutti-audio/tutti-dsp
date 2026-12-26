# tutti-dsp-stft

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Change a sound frequency by frequency: cut it into short overlapping frames, edit the
frequencies in each, and turn them back into sound. That is the short-time Fourier transform.

- Edit the bins of a stream with a function of your own, or analyse a whole recording.
- Stretch a sound in time without changing its pitch, or shift its pitch without changing its
  length.
- Play a recording in memory along any forward path, with drum hits kept sharp.
- The frame and bin arithmetic is `no_std`, with `alloc`.

## Example

A mask is one gain per bin. At 48 kHz with 1024-sample frames, a 1.5 kHz tone is on bin 32 and a
6 kHz tone on bin 128, so removing bins 100 and up leaves the first:

```toml
[dependencies]
tutti-dsp-stft = { git = "https://github.com/tutti-audio/tutti-dsp", features = ["fft"] }
tutti-buffers = { git = "https://github.com/tutti-audio/tutti-buffers", rev = "c7a169b9d93cc75959d4bd389025eefb3ce7f18a" }
tutti-units = { git = "https://github.com/tutti-audio/tutti-units", rev = "3c1b1b05e59207b4966eac702d26c956ed9b8d39" }
```

```rust
use std::f64::consts::TAU;
use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_stft::{ColaGeometry, HopSize, Stft, StftGeometry, WindowLength};
use tutti_units::{SampleRate, Samples};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Frames of 1024 samples, each starting 256 after the last.
    let geometry = StftGeometry::new(
        SampleRate::new(48_000.0).unwrap(),
        WindowLength::new(Samples::new(1_024)).unwrap(),
        HopSize::new(Samples::new(256)).unwrap(),
    );
    let mut stft = Stft::<f64>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry)?);

    let tone = |hz: f64, n: usize| (TAU * hz * n as f64 / 48_000.0).sin();
    let input: Vec<f64> = (0..4_096).map(|n| tone(1_500.0, n) + tone(6_000.0, n)).collect();
    let mut output = vec![0.0; 4_096];
    stft.process(Planes::mono(&input), PlanesMut::mono(&mut output), |_, mut spectra| {
        for mut row in spectra.rows_mut() {
            for value in &mut row.as_mut_slice()[100..] {
                *value *= 0.0;
            }
        }
    })?;

    // The output is one window, 1024 samples, late.
    assert!((output[3_000] - tone(1_500.0, 3_000 - 1_024)).abs() < 1e-9);
    Ok(())
}
```

## Where to read more

The crate documentation (`cargo doc --features fft --open`) explains frames, hops, bins and
windows, and says which type to use. Ready-made masks are in `tutti-dsp-spectral-mask`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
