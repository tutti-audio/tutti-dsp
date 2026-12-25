# tutti-dsp-delay-line

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

Delay lines and the effects built from them: an interpolating delay line, comb and all-pass filters, and a multi-channel feedback delay. Based on Julius O. Smith, *Physical Audio Signal Processing*.

`DelayLine` stores a fixed number of frames and reads any earlier one back, at a whole or a fractional delay, with nearest, linear, cubic Hermite or Lagrange (order 1 to 7) interpolation. `FeedbackLine` is a line in a feedback loop whose delay may move at any rate: what it feeds back is limited to the peak of the frames around the read, so the loop cannot grow and has a finite ring-out (`echo_train_to_input_limited`), where a plain loop with a cubic or a Lagrange read can grow without limit. `ThiranAllPass` is the all-pass fractional delay of maximally flat group delay, of any order up to 16. `CombFilter` is a comb (feedforward or feedback, the feedback comb's loop damped by a one-pole) and `AllPassFilter` a Schroeder all-pass, each on one line, and `Comb` runs a comb on every channel of a block with its coefficient on a ramp it owns. `Delay` is a feedback delay of any width: its time ramps at no more than `DELAY_SLEW`, follows a tempo through `NoteTimes`, recirculates through a `FeedbackRouting`, and can be driven frame by frame by a time and a feedback signal. Its lines are `FeedbackLine`s: no sweep of its time makes its loop grow. A NaN or an infinity that reaches a loop is dropped with the loop after the block that wrote it.

```rust
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_delay_line::{Delay, DelayControls, DelayLayout, DelaySignals, DelayTime};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_units::{Feedback, SampleRate, Samples, Seconds};

// A mono delay of up to a second, at 1 kHz: 20 frames of delay, half of it fed back.
let rate = SampleRate::new(1_000.0).unwrap();
let layout = DelayLayout::new(ChannelCount::MONO, DelayTime::new(Seconds::new(1.0)).unwrap());
let mut delay = Delay::<f32>::new(&layout, rate, Samples::new(16));
delay.retarget(
    &DelayControls {
        time: Seconds::new(0.02),
        feedback: Feedback::new(0.5).unwrap(),
        ..DelayControls::DEFAULT
    },
    None,
);
delay.jump_to_target();

let mut input = [0.0f32; 64];
input[0] = 1.0;
let mut output = [0.0f32; 64];
let mut block = Block::new(
    Planes::new(&input, ChannelCount::MONO).unwrap(),
    PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
)
.unwrap();
// No signal drives the time or the feedback: offsets of zero leave them as they are.
let zeros = [0.0f32; 64];
let silent = Modulation { law: Offset::Linear, frames: &zeros };
delay.process(DelaySignals { time: silent, feedback: silent }, &mut block).unwrap();
// The impulse appears 20 frames later, and each echo is half the last.
assert_eq!((output[20], output[40], output[60]), (1.0, 0.5, 0.25));
```

The crate is `no_std`, has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units) and `tutti-music` (the note values of a tempo-synced delay), [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers) (the block), `tutti-dsp-interpolation` (the ramp and the reads), `tutti-dsp-section` (the loop's one-pole) and `thiserror`. The tutti crates are git dependencies pinned by revision until they are on crates.io.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of the delay controls, the layout and its routing and times, and the range-checked values and vocabularies they hold. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
