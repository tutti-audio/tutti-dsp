# tutti-dsp-waveguide

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/tutti-dsp/blob/main/Cargo.toml)

String and wind models: the Karplus-Strong plucked string, with the extensions of Jaffe and Smith, a two-wave digital waveguide string, the struck string of a piano with its felt hammer, a bowed string, a clarinet, a flute, a brass instrument and a double reed, tuned to a given pitch. Based on Julius O. Smith, *Physical Audio Signal Processing*, and on Jaffe and Smith, "Extensions of the Karplus-Strong Plucked-String Algorithm".

`KarplusStrong` is the plucked string as Karplus and Strong build it: a delay loop with a loss filter, excited by the signal summed into it. `WaveguideString` is a string as two traveling waves between two reflecting ends, excited and read at a position along it; it can be stiff (`Inharmonicity`) and leave its bridge end to the caller (`bridge_wave`, `tick_reflected`), so that several strings meet at one bridge. Both lose by a `StringLoss`: by default the measured losses of a nylon or bronze guitar string (`GuitarStrings`; Woodhouse and others 2012), stated in seconds and hertz so that a string decays alike at any sample rate, or decay times given; `StringLoss::Average` is the two-point average of 1983, which takes its share per trip and so decays differently at another rate. `StruckString` is one note of a piano: one to three stiff waveguide strings on one passive bridge (Weinreich's coupling), struck by one `Hammer`, a power-law felt with Stulov's hysteresis solved each frame so that it adds no energy; its strings ring of themselves for the times of a piano's aftersound at the note's pitch or for times given (`StringDecay`), and the bridge's admittance, a piano's by default (`Bridge`), takes beside them from what the strings do together; its output is the force on the bridge, and it runs its loop at 1, 2, 4 or 8 times the sample rate as its pitch range asks. `KarplusStrongControls` also sets the dynamics low-pass on the excitation (`DynamicsBandwidth`) and the stiffness of the string (`Inharmonicity`, a dispersion all-pass); `PickComb` is the comb for the position of a pick; and `retarget_in` moves a string's pitch in a straight line instead of jumping. `BowedString` is the waveguide string with a bow: a friction table (`BowTable`) at the bow point, driven by the bow's velocity and force, which takes Helmholtz motion (the string sticks to the bow for the fraction `1 - beta` of the period). Its output is the force on the bridge without its static part, a near sawtooth with no body of its own: a body is a resonator after it. It loses its upper partials by a `BowedLoss`, a time at a frequency that goes as `1 / f^2` elsewhere, a cello's string's by default (`BowedLoss::CELLO`, `BowedLoss::VIOLIN`). `Clarinet` is a cylindrical bore as one delay loop, inverting at the open end through a one-pole low-pass, closed at the mouthpiece by a single reed (`ReedTable`, the piecewise-linear table of PASP) driven by the mouth pressure; only the odd harmonics resonate. `Flute` is an open bore as one delay loop, driven by an air jet through the mass of the air in the embouchure hole (the jet-drive model of Auvray and others, 2014, as Woodhouse gives it): a jet a quarter of a period late (`JetRatio`) sounds the note, blowing harder sharpens it and then overblows it, and the offset of the edge in the jet (`JetOffset`) sets the even harmonics. `Brass` is one delay loop of a period with a low-pass at the bell and a lip-reed valve at the mouthpiece, a mass on a spring passing a Bernoulli flow: the bore's length is the fundamental of its harmonic series, and the lips' resonance picks the harmonic that sounds (`BrassControls::lip_for` gives it for a note). A brass is built for a pitch range too, and runs its loop at 1, 2 or 4 times the sample rate, the least that leaves its sharpest lips no gap on the highest notes. `ConicalBore` is a truncated cone as one delay loop in parallel with the inertance of its missing apex and the compliance of a reed, so it has all the harmonics of its pitch; `DoubleReed` is a quasi-static double reed (`DoubleReedFlow`, after Almeida, Vergez and Caussé) on it, whose second register is the octave: an oboe and a bassoon are settings of it. PASP gives the reed table in closed form and the bow table only as a figure, so the rustdoc of `BowTable` states the closed form used. The strings are tuned so that the loop is `fs / f0` frames long at the fundamental: the whole delay, the phase delay of the loss filter and that of a first-order all-pass add up to it (a clarinet's bore is half a period, since it inverts). A bowed string takes a linear interpolator in the all-pass's place (`BowedTuning`): the bow locks to the delay of every harmonic, but its stick and slip fall on whole frames, so it is built for a pitch range (`LowestPitch`, `HighestPitch`) and runs its loop at 1, 2, 4 or 8 times the sample rate, the least that leaves 48 frames a period at the top of the range, for a pitch within 2.8 cents; an oversampled string is `latency()` frames late. `LowestPitch` sizes the lines, and a loop never asks for more than the longest line.

```rust
use tutti_dsp_waveguide::{KarplusStrong, KarplusStrongControls, LowestPitch};
use tutti_units::{Hz, SampleRate, Seconds};

let mut string = KarplusStrong::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
string.retarget(&KarplusStrongControls {
    frequency: Hz::new(220.0),
    decay: Some(Seconds::new(2.0)),
    ..KarplusStrongControls::DEFAULT
});
// A short burst plucks it; the rest of the block is its ring.
let mut block = vec![0.0f32; 4_800];
for (i, x) in block.iter_mut().take(218).enumerate() {
    *x = if i % 3 == 0 { 1.0 } else { -0.5 };
}
string.process(&mut block);
assert!(block[1_000..].iter().any(|&y| y != 0.0));
```

The crate is `no_std`, has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), `tutti-dsp-delay-line` (the lines and the all-pass), `tutti-dsp-interpolation`, `tutti-dsp-section` (the loss filter), `tutti-dsp-noise` (a flute's breath), `tutti-dsp-fir` and [`tutti-buffers`](https://github.com/tutti-audio/tutti-buffers) (the half-bands of an oversampled bowed string or brass) and `tutti-dsp-lti` (the tail floor), and behind `param` on `tutti-param`. The tutti crates outside this repository are git dependencies pinned by revision until they are on crates.io.

## Features

- `serde` (off by default): `Serialize` and `Deserialize` of the string, clarinet, flute, brass, cone and double-reed controls, the bow and reed tables, the bowed string's loss, the double reed's flow, and the range-checked values they hold. It enables no `std`.
- `param` (off by default): `ApexRatio`, `JetRatio`, `LipDamping`, `PressureRecovery`, `RadiationLoss`, `ReedAperture` and `ReflectionPole` are each a `tutti_param::ParamValue`, so each can be a `tutti_param::Param`. It enables no `std`.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tutti-audio/tutti-dsp/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in these crates by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
