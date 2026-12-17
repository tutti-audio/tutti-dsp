# tutti-dsp

Signal-processing building blocks for audio in Rust, in small crates that each do one thing. They work over the views of [tutti-buffers](https://github.com/tutti-audio/tutti-buffers) (time) and `tutti-spectrum` (frequency, in the same repository) and the units of [tutti-units](https://github.com/tutti-audio/tutti-units), and are `no_std` (with `alloc`) unless a crate says otherwise.

## Scope

This repository holds pure DSP algorithms over buffer views, organised by textbook chapter: windows, filters, delay lines, dynamics, reverb, spatial audio, synthesis and the rest. Its lowest crates depend only on tutti-units. A helper shared beyond one family (a ramp, an interpolation kernel) is its own small crate, and any crate takes just that one.

It does not hold the views or the units. Buffers, channel layouts and spectra are in [tutti-buffers](https://github.com/tutti-audio/tutti-buffers); quantities, ranges and conversions are in [tutti-units](https://github.com/tutti-audio/tutti-units); real-time primitives are in [tutti-rt](https://github.com/tutti-audio/tutti-rt). It has no graph, node, session or MIDI code: those sit above it.

In the stack, these crates depend on tutti-units (with `tutti-music` and `tutti-curve`) and tutti-buffers (with `tutti-spectrum`); the graph and the application are built on them.

## Crates

Levels are computed from the dependencies (a crate is one above the highest crate it names, and 0 if it names none of this repository).

| Level | Crate | What it is |
|---|---|---|
| 0 | [`tutti-dsp-window`](crates/tutti-dsp-window) | Spectrum analysis windows: the generalized cosine family and the Kaiser window, periodic. |
| 0 | [`tutti-dsp-lti`](crates/tutti-dsp-lti) | `Lti`, the queries of a linear time-invariant system: frequency response, spectral radius, norms, stability, latency and tail. |
| 0 | [`tutti-dsp-oscillator`](crates/tutti-dsp-oscillator) | A band-limited sine, saw, square and triangle oscillator from an exact phase, a pulse with a modulated width, hard sync, and the control-rate `Lfo` (with sample-and-hold and smooth-random waves). |
| 0 | [`tutti-dsp-noise`](crates/tutti-dsp-noise) | Seeded white, pink (Kellet), brown, blue and violet noise. |
| 1 | [`tutti-dsp-interpolation`](crates/tutti-dsp-interpolation) | A linear ramp that lands in a set number of steps, linear and cubic interpolation, and the windowed-sinc kernel. Depends on `tutti-dsp-window`. |
| 1 | [`tutti-dsp-fir`](crates/tutti-dsp-fir) | FIR filters: the windowed-sinc design (low-pass, high-pass, band-pass, band-stop, half-band) as linear-phase taps, the half-band oversampler, and with the `fft` feature the linear-phase design from a target magnitude, the partitioned FFT convolver and the `MatrixConvolver`. Depends on `tutti-dsp-window` and `tutti-dsp-lti`. |
| 1 | [`tutti-dsp-quantization`](crates/tutti-dsp-quantization) | The uniform quantizer, RPDF and TPDF dither, error-feedback noise shaping into an integer sample format, and the bit crusher. Depends on `tutti-dsp-noise`. |
| 1 | [`tutti-dsp-wsola`](crates/tutti-dsp-wsola) | Time-domain time-stretch by waveform-similarity overlap-add (`Wsola`): a streaming stretcher that keeps the pitch, with a search for the best join whose width is fixed when it is built. Depends on `tutti-dsp-window`. |
| 1 | [`tutti-dsp-analysis`](crates/tutti-dsp-analysis) | Spectral shape features, onset novelty, the mel filterbank, DCT-II and MFCC, linear prediction, the constant-Q transform, Viterbi decoding, beat tracking, band edges, median and local maxima, RMS and parabolic peak, and with `fft` the cross-correlator and the cepstrum. Depends on `tutti-dsp-window`. |
| 2 | [`tutti-dsp-section`](crates/tutti-dsp-section) | Filter sections: first- and second-order sections and the state-variable filter with their designs, the one-pole smoother, and the `Filter` that applies a section to a block. Depends on `tutti-dsp-interpolation` and `tutti-dsp-lti`. |
| 2 | [`tutti-dsp-synthesis`](crates/tutti-dsp-synthesis) | Sound synthesis: `AdditiveBank` (a sum of sine partials with no partial above Nyquist), `FmVoice` (operators wired by an `Algorithm`, run oversampled), `Granular` with its seeded `GrainScheduler`, the multi-stage `Envelope` (delay, attack, hold, decay, sustain, release; linear and dB-linear curves), and with the `fft` feature `WavetableOscillator`, band-limited at every pitch. Depends on `tutti-dsp-oscillator`, `tutti-dsp-window`, `tutti-dsp-interpolation` and `tutti-dsp-fir`. |
| 2 | [`tutti-dsp-stft`](crates/tutti-dsp-stft) | The short-time Fourier transform: the geometry of a window and a hop (`StftGeometry`, `ColaGeometry`), `Stft`, a streaming analysis, hook over the bins of each frame and synthesis (`analyze` is its one-shot `Grid`), `PhaseVocoder`, a streaming time-scale modification that keeps the pitch, and `PitchShifter`, a vocoder and a cubic read, with `PitchShift`. Needs `std` (the FFT). Depends on `tutti-dsp-window` and `tutti-dsp-interpolation`. |
| 2 | [`tutti-dsp-tonal`](crates/tutti-dsp-tonal) | Tonal analysis: chroma, the harmonic pitch class profile of Gomez (peaks folded into the twelve pitch classes with their subharmonics and an estimated tuning), as `tutti-spectrum` frames on the pitch-class axis, and the key of a chroma by correlation with the Krumhansl-Kessler or Temperley profiles, and the chords of a chromagram from a table of chord shapes (the triads by default) with Viterbi smoothing. Depends on `tutti-dsp-analysis`, and on `tutti-music` for the vocabulary. |
| 3 | [`tutti-dsp-delay-line`](crates/tutti-dsp-delay-line) | Delay lines: the interpolating `DelayLine`, the comb and the Schroeder all-pass (`CombFilter`, `AllPassFilter`, `Comb`), and `Delay`, the feedback delay of any width with tempo-synced times, cross-feedback routing and time and feedback ramps it owns. Depends on `tutti-dsp-section`, `tutti-dsp-interpolation` and `tutti-dsp-lti`. |
| 3 | [`tutti-dsp-recursive-design`](crates/tutti-dsp-recursive-design) | Recursive (IIR) filter design, the coefficients computed from a specification: Butterworth, Chebyshev I and II, elliptic and Linkwitz-Riley filters as a cascade of sections (`Sos`) that `tutti-dsp-section` runs, the matched bell, tilt and graphic equalizer, a Linkwitz-Riley crossover, and the phase splitter. Depends on `tutti-dsp-section`, `tutti-dsp-interpolation` and `tutti-dsp-lti`. |
| 3 | [`tutti-dsp-nonlinear`](crates/tutti-dsp-nonlinear) | Nonlinear processing: waveshaping curves (`Curve`, `Waveshape`, `Waveshaper`) with antiderivative antialiasing to the second order, the capped Newton solve (`newton`, `newton_warm`) and `wright_omega`, and the circuits `DiodeClipper`, `TubeStage` and `Hysteresis` (Jiles-Atherton). Depends on `tutti-dsp-section`, `tutti-dsp-interpolation`, `tutti-dsp-fir` and `tutti-dsp-lti`. |
| 3 | [`tutti-dsp-spectral-mask`](crates/tutti-dsp-spectral-mask) | Masks over a magnitude spectrogram: harmonic/percussive separation by median filtering along time and along frequency (FitzGerald), binary masks with a separation factor and soft Wiener masks of a power, which sum to 1, written to a `Grid`. With `stft`, `Hpss` runs the separation on audio inside `Stft`. `no_std` without `stft`. Depends on `tutti-dsp-analysis` (the median) and, with `stft`, `tutti-dsp-stft`. |
| 4 | [`tutti-dsp-waveguide`](crates/tutti-dsp-waveguide) | Strings as digital waveguides: the Karplus-Strong string, the two-rail waveguide string with an excitation and a pickup position, and the all-pass tuning of both. Depends on `tutti-dsp-delay-line`, `tutti-dsp-section` and `tutti-dsp-lti`. |
| 4 | [`tutti-dsp-time-varying-delay`](crates/tutti-dsp-time-varying-delay) | Time-varying delay effects: `ModulatedDelay`, a delay line of any width read at a delay an LFO sweeps (flanger, chorus and vibrato are values of `Sweep`), and `Phaser`, a swept chain of first-order all-pass sections. Depends on `tutti-dsp-delay-line`, `tutti-dsp-section`, `tutti-dsp-oscillator`, `tutti-dsp-interpolation` and `tutti-dsp-lti`. |
| 4 | [`tutti-dsp-reverb`](crates/tutti-dsp-reverb) | Artificial reverberation: `Freeverb`, the feedback delay network (`FdnReverb`, Jot's `Absorption`, `Matrix`), Dattorro's `PlateReverb`, `SpringReverb`, `EarlyReflections` with `ShoeboxRoom`, the velvet-noise `Decorrelator`, and `Network`, a reverb as a value that states its decay and tail. Depends on `tutti-dsp-delay-line`, `tutti-dsp-section`, `tutti-dsp-interpolation` and `tutti-dsp-lti`. |
| 4 | [`tutti-dsp-spatial`](crates/tutti-dsp-spatial) | Spatial audio: pan laws, mid/side and `StereoWidening`, `Polarity`, `Fold` (the channel up- and down-mix of one `ChannelMap` into another), `Distance` with Doppler and air absorption, vector base amplitude panning over a `SpeakerLayout`, AmbiX ambisonics (`AmbisonicEncoder`, `AmbisonicRotator`, `AmbisonicDecoder`), and with the `fft` feature the binaural `HrtfBinaural`. Depends on `tutti-dsp-delay-line`, `tutti-dsp-section`, `tutti-dsp-interpolation`, `tutti-dsp-window` and `tutti-dsp-lti`, and with `fft` on `tutti-dsp-fir`. |
| 4 | [`tutti-dsp-dynamics`](crates/tutti-dsp-dynamics) | Dynamics: the envelope follower and level detector (`Follower`, `Detector`), the compressor, gate and downward expander, the lookahead limiter with a true-peak detector, the brickwall, the transient shaper, the leveller, the dynamic equalizer, the multiband compressor and the envelope filter, and BS.1770 loudness (`KWeighting`, `ChannelWeights`, the loudness and true-peak meters). Depends on `tutti-dsp-section`, `tutti-dsp-delay-line`, `tutti-dsp-recursive-design`, `tutti-dsp-fir`, `tutti-dsp-interpolation` and `tutti-dsp-lti`. |
| 4 | [`tutti-dsp-analog-filter`](crates/tutti-dsp-analog-filter) | Zero-delay-feedback models of analog filter circuits after Zavalishin: the Moog ladder (`Ladder` over a block, `LadderCoefficients` with a `tick` for a voice; the 12 and 24 dB low-pass and high-pass taps, linear or saturated at the loop input or at every stage), the diode ladder (self-oscillating at `k = 17`, a `tanh` model solved in four dimensions), the Sallen-Key filter (low-pass, band-pass, high-pass, with the asymptotically linear saturator) and the saturated state-variable filter (an antisaturator in its damping, a morph from low-pass through notch to high-pass). Depends on `tutti-dsp-section`, `tutti-dsp-nonlinear` and `tutti-dsp-interpolation`. |
| 5 | [`tutti-dsp-modulator`](crates/tutti-dsp-modulator) | Modulators: `Tremolo` and `AutoPan` (equal-power) from an LFO (a sine, triangle, square or saw, at a positive or negative depth), the `RingModulator`, and the single-sideband `FrequencyShifter` over the phase splitter. Depends on `tutti-dsp-oscillator`, `tutti-dsp-spatial` (the pan law), `tutti-dsp-section`, `tutti-dsp-recursive-design`, `tutti-dsp-interpolation` and `tutti-dsp-lti`. |

## How the crates are cut

tutti-dsp is a set of crates in levels. A crate depends only on crates at a lower level, never on one beside it or above it.

- **A level is computed from the dependencies:** a crate with no dependency on another crate here is level 0, and any other is one above the highest crate it names. Level 0 holds the crates the others stand on (a window, an LTI system, an oscillator, noise); kind (small or family) is a separate matter.
- **A crate is a coherent set.** A small crate holds one concept that two or more families use; a family crate (filters, delay lines, dynamics, reverb, spatial audio, synthesis) may be large, because what it holds belongs together.
- **No crate is a bag.** There is no `core`, `common` or `util` crate. A helper used by one family lives in that family. A helper used by several becomes a level-0 crate of its own, or moves to the lower crate whose type it is about.
- **A figure lives with the algorithm that designs it.** A one-pole coefficient from a time constant or a cutoff is the section crate's; a biquad section is the section crate's too.
- **A policy lives with the algorithm that chooses it.** An oscillator that refuses to run backwards or past Nyquist clamps its own increment; the lower crate gives only the fact, `PhaseIncrement::NYQUIST`.
- **A lower crate gets only what is about its own types.** tutti-buffers gained `Block::check_channels`, because a block's shape is a buffer fact. A sidechain's "no key connected passes" stays in dynamics.

## Dependencies

Every dependency is declared once, in the root `[workspace.dependencies]`. `tutti-units`, `tutti-buffers` and `tutti-spectrum` are git dependencies pinned by full revision until they are on crates.io, and crates.io refuses a crate with a git dependency, so these crates are published after them (release-plz publishes in dependency order).

Every crate but `tutti-dsp-stft` is `no_std` (with `alloc` where a crate says so) and builds for `x86_64-unknown-none`; `tutti-dsp-stft` needs `std` because `rustfft` does, and so do `tutti-dsp-analysis`, `tutti-dsp-fir`, `tutti-dsp-synthesis` and `tutti-dsp-spatial` with their `fft` feature, and `tutti-dsp-spectral-mask` with its `stft` feature. Every crate builds for `wasm32-unknown-unknown`. CI checks both targets.

## Minimum Rust version

Rust 1.100, the toolchain `rust-toolchain.toml` pins. Raising it is a minor release.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
