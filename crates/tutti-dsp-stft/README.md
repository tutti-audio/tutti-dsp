# tutti-dsp-stft

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

The short-time Fourier transform (Julius O. Smith, *Spectral Audio Signal Processing*, chapters 8 to 11).

`StftGeometry` is the window length, the hop size, the window and the sample rate of a transform, with the arithmetic of its frames and bins: the bin a frequency falls on, the frames over a signal, the gain the window leaves on a sinusoid. `ColaGeometry` is a geometry whose squared window is constant-overlap-add, which an overlap-add synthesis needs to return its input; the conversion refuses the others with a named `StftError`. A Kaiser window is not exactly constant-overlap-add at any hop: `StftGeometry::hop_within` finds the widest hop whose overlap-add ripple is under a bound, and `ColaGeometry::within` converts under it.

`Stft` is the streaming transform of "Overlap-Add (OLA) STFT Processing": the analysis, a hook over the bins of each frame (a `GridViewMut` whose rows are the channels' `SpectrumMut`), and the synthesis, over any number of channels, pulled by its output. A hook that leaves the bins alone returns the input one window late; one that changes them is a spectral effect. `analyze` is its one-shot form, a `Grid` of the transform of every frame of a signal.

`PhaseVocoder` is the transform and a phase handling, the streaming phase vocoder of "Time Scale Modification": it lengthens or shortens its input by a `StretchFactor` (of `tutti-units`) without moving its pitch, over any number of channels with one phase solution shared between them (identity phase locking), pulled by its output. At unity stretch it returns its input, one window late. A NaN or an infinity in the input reaches the output for the frames whose windows hold it and does not latch.

`PlacedVocoder` is the phase vocoder for a signal at random access: its frames sit on a hop grid at a `HopOffset`, and for each the caller says where in the signal it is centred and gives that window, so the speed may follow any forward path. It has no latency and no input ring. `start` at the first output frame wanted; the frames that overlap it are run first, with synthesis, so that frame is as full as any later one. A position behind the last, or more than a window and a frame past it, is refused; a jump takes `start` or `relocate`.

`TransientDetector` finds the attacks of a signal, read ahead of the frames. A `PlacedVocoder` told of one with `transient` reads the frames over it at unit step and resets the phases of the bins that rise, so it comes out once, on the output frame given; `Transients::Off` turns that off. Attacks under a window apart are taken as one, and keep their distance.

`PitchShifter` is a phase vocoder and a cubic read of its output: a `PitchShift` of up to two octaves either way, independent of the stretch, so the two combine. Its stream is led with a fixed lead of silence, so the input it asks for is enough for the output it is given at any shift, however either control moves; `latency()` is the window and that lead, and is the delay of an impulse at no shift.

`tail` reports the ring-out as a `Tail` of `tutti-units`, beside the `latency` of the window: past the frame an input impulse lands on, a window less one frame of response for `Stft` (exact), and a ceiling that follows the stretch and the shift for `PhaseVocoder` and `PitchShifter`, then silence. `finish` brings out the last window of a stream, `start_at_history` starts a stream on a signal's own history, and `discard` runs the frames of its ramp without the synthesis.

```rust
use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_stft::{ColaGeometry, HopSize, PhaseVocoder, StftGeometry, WindowLength};
use tutti_units::{SampleRate, Samples, StretchFactor};

let geometry = StftGeometry::new(
    SampleRate::new(48_000.0).unwrap(),
    WindowLength::new(Samples::new(1_024)).unwrap(),
    HopSize::new(Samples::new(256)).unwrap(),
);
let mut vocoder = PhaseVocoder::<f32>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry).unwrap());
vocoder.retarget(StretchFactor::new(1.5).unwrap());

// Ask what 512 output frames take, read that much of the source, and process.
let needed = vocoder.input_needed(Samples::new(512)).get();
let source = vec![0.25f32; needed];
let mut out = vec![0.0f32; 512];
let counts = vocoder.process(Planes::mono(&source), PlanesMut::mono(&mut out)).unwrap();
assert_eq!((counts.consumed.get(), counts.produced.get()), (needed, 512));
```

The geometry (`StftGeometry`, `ColaGeometry`, `StftWindow`, the two range-checked sizes and `StftError`) is `no_std` with `alloc`. The `fft` feature, off by default, adds `Stft`, `analyze`, `PhaseVocoder`, `PlacedVocoder`, `TransientDetector` and `PitchShifter` and makes the crate `std`, because the FFT of [`realfft`](https://crates.io/crates/realfft) and [`rustfft`](https://crates.io/crates/rustfft) does; the example above needs it. The crate has no `unsafe` and builds for `wasm32-unknown-unknown`. It depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), `tutti-spectrum` (in the [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers) repository, with its `fft` feature for `FftFloat`), `tutti-dsp-window` and `thiserror`, and with `fft` on `tutti-buffers`, `tutti-dsp-interpolation`, `libm` and `realfft`. The tutti crates are git dependencies pinned by revision until they are on crates.io.

## Features

- `fft` (off by default): `Stft`, `analyze`, `PhaseVocoder`, `PlacedVocoder`, `TransientDetector` and `PitchShifter`. The real FFT needs `std`, so the feature makes the crate `std`; without it the crate is the `no_std` geometry (`StftGeometry`, `ColaGeometry`) and its error.
- `serde` (off by default): `Serialize` and `Deserialize` of the geometry, its window, the pitch shift and, with `fft`, `Transients`. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
