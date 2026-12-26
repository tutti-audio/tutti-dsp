# tutti-dsp-analysis

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Measure things about a sound: how loud it is, how bright, where the notes start and where the beats are.

- Level, stereo balance and the silent parts of a recording.
- Note onsets, tempo and beats.
- Brightness, noisiness and other measures of tone colour.
- The waveform outline that an editor draws.
- The delay between two recordings of the same sound.

## Example

```toml
[dependencies]
tutti-dsp-analysis = { git = "https://github.com/tutti-audio/tutti-dsp" }
```

The tempo of a sound with a hit every half second. The input is a *novelty curve*, one number per short frame that jumps where a note starts:

```rust
use tutti_dsp_analysis::tutti_spectrum::Series;
use tutti_dsp_analysis::tutti_units::SampleRate;
use tutti_dsp_analysis::{TempoConfig, estimate_tempo};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 50 frames a second, and a hit every 25 frames.
    let mut novelty = [0.0f64; 400];
    for at in (0..400).step_by(25) {
        novelty[at] = 1.0;
    }
    let frame_rate = SampleRate::new(50.0).ok_or("not a rate")?;
    let estimate = estimate_tempo(Series::new(&novelty), frame_rate, &TempoConfig::new())?;
    assert!((estimate.tempo.get() - 120.0).abs() < 0.5);
    Ok(())
}
```

Read more with `cargo doc --open -p tutti-dsp-analysis --all-features`. For loudness in LUFS, see `tutti-dsp-dynamics`.

The crate is `no_std` (with `alloc`). The optional `fft` feature adds alignment, correlation and the cepstrum, and needs `std`. The optional `serde` feature saves and loads settings. It needs Rust 1.100 or later; that minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
