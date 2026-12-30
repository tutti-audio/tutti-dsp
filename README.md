# tutti-dsp

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](Cargo.toml)

Audio processing for Rust programs: effects, filters, synthesis, sample playback and analysis. Each job is its own small crate, so you take only what you need.

- Add echo, reverb, compression, distortion and other effects to audio.
- Make sound with oscillators, synthesizer voices and noise.
- Play recordings, stretch them in time, and stream the long ones.
- Find the tempo, pitch, key and chords of music.

## Example

```toml
[dependencies]
tutti-dsp-noise = { git = "https://github.com/tutti-audio/tutti-dsp" }
```

Ten milliseconds of pink noise at 48 kHz (7 is the random seed):

```rust
use tutti_dsp_noise::{Noise, NoiseColour};

fn main() {
    let mut noise = Noise::<f32>::new(NoiseColour::Pink, 7);
    let mut audio = [0.0f32; 480];
    noise.process(&mut audio);
    assert!(audio.iter().any(|&sample| sample != 0.0));
}
```

## The crates

### Effects

| Looking for | Use |
|---|---|
| Echo and ping-pong delay, comb and all-pass filters, raw delay lines | [`tutti-dsp-delay-line`](crates/tutti-dsp-delay-line) |
| Chorus, flanger, vibrato and phaser | [`tutti-dsp-time-varying-delay`](crates/tutti-dsp-time-varying-delay) |
| Reverb: room, plate and spring sounds | [`tutti-dsp-reverb`](crates/tutti-dsp-reverb) |
| Knowing when a processor has died away, so it can be skipped | [`tutti-dsp-processor`](crates/tutti-dsp-processor) |
| Compressor, limiter, gate, multiband, dynamic EQ, transient shaper, auto-wah and loudness meters | [`tutti-dsp-dynamics`](crates/tutti-dsp-dynamics) |
| Distortion and saturation: waveshaping, wavefolding, diode clipper, tube stage, magnetic hysteresis | [`tutti-dsp-nonlinear`](crates/tutti-dsp-nonlinear) |
| Tremolo, auto-pan, ring modulator and frequency shifter | [`tutti-dsp-modulator`](crates/tutti-dsp-modulator) |
| Fewer bits, with dither and noise shaping, or a bit crusher | [`tutti-dsp-quantization`](crates/tutti-dsp-quantization) |
| Panning, stereo width, surround and ambisonics, distance and Doppler, 3D sound on headphones or speakers | [`tutti-dsp-spatial`](crates/tutti-dsp-spatial) |

### Filters

| Looking for | Use |
|---|---|
| Everyday filters: low-pass, high-pass, band-pass, notch, EQ bell and shelves | [`tutti-dsp-section`](crates/tutti-dsp-section) |
| Steeper filters designed to a specification, crossovers and graphic EQ | [`tutti-dsp-recursive-design`](crates/tutti-dsp-recursive-design) |
| Linear-phase filters, oversampling and convolution (cabinets, rooms) | [`tutti-dsp-fir`](crates/tutti-dsp-fir) |
| Models of analog synthesizer filters, such as the Moog ladder | [`tutti-dsp-analog-filter`](crates/tutti-dsp-analog-filter) |

### Making sound

| Looking for | Use |
|---|---|
| Sine, saw, square and triangle oscillators that do not alias, LFOs, unison | [`tutti-dsp-oscillator`](crates/tutti-dsp-oscillator) |
| Synth voices: FM, additive, wavetable, granular, struck objects, vowels, envelopes, a metronome click | [`tutti-dsp-synthesis`](crates/tutti-dsp-synthesis) |
| White, pink, brown, blue and violet noise | [`tutti-dsp-noise`](crates/tutti-dsp-noise) |
| Signals from chaotic systems, such as the Lorenz attractor | [`tutti-dsp-chaos`](crates/tutti-dsp-chaos) |

### Playing recordings

| Looking for | Use |
|---|---|
| Playing a sample at any speed, with loops | [`tutti-dsp-sample`](crates/tutti-dsp-sample) |
| Playing samples too large to keep in memory | [`tutti-dsp-paging`](crates/tutti-dsp-paging) |
| No click when playback jumps | [`tutti-dsp-splice`](crates/tutti-dsp-splice) |
| Faster or slower at the same pitch | [`tutti-dsp-wsola`](crates/tutti-dsp-wsola) |

### Analysis and the frequency domain

| Looking for | Use |
|---|---|
| Level (RMS), stereo position, silence, onsets, tempo, beats, timbre and waveform outlines for drawing | [`tutti-dsp-analysis`](crates/tutti-dsp-analysis) |
| The key and chords of music | [`tutti-dsp-tonal`](crates/tutti-dsp-tonal) |
| The pitch of a single voice or instrument | [`tutti-dsp-pitch`](crates/tutti-dsp-pitch) |
| A spectrum over time, time-stretch and pitch shift | [`tutti-dsp-stft`](crates/tutti-dsp-stft) |
| Separating drums from tones, removing background noise | [`tutti-dsp-spectral-mask`](crates/tutti-dsp-spectral-mask) |

### Building blocks

| Looking for | Use |
|---|---|
| Smooth parameter changes, curves, crossfades, reading between samples | [`tutti-dsp-interpolation`](crates/tutti-dsp-interpolation) |
| Window functions for spectral analysis | [`tutti-dsp-window`](crates/tutti-dsp-window) |
| Frequency response, stability and latency of a filter | [`tutti-dsp-lti`](crates/tutti-dsp-lti) |

## Good to know

Audio buffers and spectra come from [tutti-buffers](https://github.com/tutti-audio/tutti-buffers), and units such as sample rates and decibels from [tutti-units](https://github.com/tutti-audio/tutti-units).

The crates work without the standard library (`no_std`, some with `alloc`) and build for WebAssembly. These need the standard library: `tutti-dsp-pitch`; the `fft` feature of `tutti-dsp-analysis`, `-fir`, `-reverb`, `-spatial`, `-stft` and `-synthesis`; and the `stft` feature of `tutti-dsp-spectral-mask`. A `param` feature, where a crate has one, needs a target with 64-bit atomics.

Rust 1.100 or later; that minimum is raised only in a minor release. The crates are not on crates.io yet. To work on this repository, see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
