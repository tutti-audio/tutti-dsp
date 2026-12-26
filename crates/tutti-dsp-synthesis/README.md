# tutti-dsp-synthesis

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Sound synthesis. `AdditiveBank` sums sine partials at ratios of the played frequency (Julius O. Smith, *Spectral Audio Signal Processing*, "Additive Synthesis"); its spectrum holds exactly its partials, none above the Nyquist. `ModalBank` is a struck body as up to 64 damped modes, each the impulse-invariant two-pole section whose impulse response is `g r^n sin(w n)` for a frequency and a T60 (Smith, *Physical Audio Signal Processing*, "Modal Expansion"); `Modes::circular_membrane` and `Modes::rectangular_membrane` design a drum head's modes, the circular one's at the ratios of the zeros of the Bessel functions `J_m`. Each mode is kept as a state that turns and shrinks, so controls moved by a per-frame signal (`process_modulated`, read every 8 frames) never make a ring grow. `FormantFilter` is a vowel: five parallel resonant band-passes at the formants of a `Formants` table, whose `csound` table (the Csound manual's formant values) has five voices and five vowels; its band-passes are state-variable sections, and a per-frame signal can morph it between two vowels. `FmVoice` is a phase-modulation voice of up to six operators wired by an `Algorithm`, run through the half-band oversampler of `tutti-dsp-fir`; a two-operator voice has the Bessel-function spectrum `J_n(I)` at `fc + n fm` (Chowning 1973); per-frame signals move its frequency and index. `Vosim` is the formant oscillator of Kaegi and Tempelaars: events of `N` squared-sine pulses of width `1/formant`, each `b` times the one before, repeated at the fundamental given each sample. `Fof` is Rodet's formant-wave-function oscillator: a grain every period, `e^(-pi B t) sin(2 pi f t)` under a raised-cosine onset, so the formant's -3 dB bandwidth is `B`, with the overlapping grains summed in a bounded set of slots whose refusals are counted. `Granular` is a cloud of windowed grains read from a shared source, started by a seeded `GrainScheduler`. `Envelope` is the delay, attack, hold, decay, sustain and release envelope, with linear, dB-linear and `tutti_dsp_interpolation::Law` curves (a curved stage is read at a progress, a line and a dB line keep their exact recurrences); the attack can start from a level above silence, and decay and release measure their times each in its own way; it runs from per-frame gate, trigger and stage-control signals, takes new stage times mid-stage without a jump, and catches a release again for a damper pedal (`recapture`, General MIDI 2 section 3.3.7), and its `EnvelopeLeg` of a stage is the closed form and the per-frame step a bank of voices reads. `PointEnvelope` is an envelope of points, each segment with its own time, level and shape (a `Law`, or one that the caller reads from a table of its own), with a sustain point, a repeat before it and new points taken while it sounds. `Click` is a metronome's click, a short sine burst under a linear attack and release with a tone for an accented and one for a normal beat; a trigger while it sounds restarts it, and it is exactly zero after its tail. `WavetableOscillator` plays single-cycle waveforms band-limited at every pitch from a `Wavetable` of one level per octave, made of levels band-limited already (`Wavetable::from_levels`) or, with the `fft` feature, cut out of each waveform's spectrum (`Wavetable::new`). A table also starts at a phase, runs backwards below 0 Hz (`WavetableStep::signed`), takes a phase offset for phase modulation, and is read by the nearest sample, a line or a cubic (`WavetableInterpolation`); a `WavetablePhase` is an oscillator's phase for a voice that does not own its table.

```rust
use tutti_dsp_synthesis::{AdditiveBank, AdditiveControls, Partial, Partials};
use tutti_units::{Amplitude, FrequencyRatio, Hz, SampleRate, Samples};

// A square wave's first two partials: odd harmonics at 1/n.
let partials = [
    Partial::new(FrequencyRatio::new(1.0).unwrap(), Amplitude::new(1.0).unwrap()),
    Partial::new(FrequencyRatio::new(3.0).unwrap(), Amplitude::new(1.0 / 3.0).unwrap()),
];
let mut bank = AdditiveBank::<f32>::new(Partials::try_from(&partials[..]).unwrap(), SampleRate::HZ_48000, Samples::new(480));
bank.retarget(&AdditiveControls { frequency: Hz::new(1_000.0), ..AdditiveControls::DEFAULT });
let mut block = [0.0f32; 48];
bank.process(&mut block);
assert_eq!(block[0], 0.0); // every sine starts at phase 0
```

Each synthesizer is built once, on the control side, where it allocates; processing, retargeting, restarting and resetting allocate nothing. A voice is `Clone`, and its phases run on across a retarget, so a change of frequency does not click; the additive bank and the FM voice own the ramps of their level (and the FM voice's index and feedback), which take the number of frames the voice is built with.

Without the `fft` feature the crate is `no_std` (with `alloc`), has no `unsafe`, and builds for `wasm32-unknown-unknown`; the feature adds `realfft` and makes the crate `std`. It depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers), `tutti-dsp-oscillator`, `tutti-dsp-window`, `tutti-dsp-interpolation`, `tutti-dsp-fir` (the oversampler), `tutti-dsp-noise`, `tutti-dsp-section` and `thiserror`. The tutti crates outside this repository are git dependencies pinned by revision until they are on crates.io.

## Features

- `fft` (off by default): `Wavetable::new`, which builds a table from whole waveforms by a real FFT of each. The FFT needs `std`, so the feature makes the crate `std`. Playing a table needs neither.
- `serde` (off by default): `Serialize` and `Deserialize` of the designs and controls of the synthesizers (the partials, the operator algorithm and patch, the modes, the envelope stages, the points and repeat of a point envelope, the formants, the click's tones and envelope and the grain, Vosim and FOF settings) with their range-checked values. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
