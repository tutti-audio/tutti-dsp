//! The answers of each `StatefulProcessor` here are true.

use core::num::NonZeroUsize;
use tutti_buffers::{Block, ChannelCount, ChannelIndex, Planes, PlanesMut};
use tutti_dsp_processor::{StatefulProcessor, check_stateful_processor};

use tutti_dsp_reverb::{
    AllPass, Decorrelator, EarlyReflections, FdnControls, FdnLayout, FdnReverb, Freeverb,
    FreeverbControls, NestedAllPass, PlateControls, PlateLayout, PlateReverb, SpringControls,
    SpringLayout, SpringReverb, Tap, VelvetDensity, VelvetLength,
};
use tutti_units::{
    AllPassCoefficient, Db, Gain, Hz, Mix, SampleRate, SampleSpan, Samples, Seconds,
};

fn controls(room: f64, damp: f64) -> FreeverbControls {
    FreeverbControls {
        room: Mix::new(room).unwrap(),
        damp: Mix::new(damp).unwrap(),
    }
}

#[test]
fn freeverb() {
    for channel in 0..2 {
        check_stateful_processor(
            || {
                let mut reverb = Freeverb::<f32>::new(SampleRate::HZ_48000);
                reverb.retarget(&controls(0.5, 0.5));
                reverb.jump_to_target();
                reverb
            },
            |reverb, input, output| {
                let mut both = [0.0f32; 128];
                let both = &mut both[..2 * input.len()];
                let mut block = Block::new(
                    Planes::mono(input),
                    PlanesMut::new(both, ChannelCount::STEREO).expect("two channels"),
                )
                .expect("same length");
                reverb.process(&mut block).expect("mono to stereo");
                let start = channel * input.len();
                output.copy_from_slice(&both[start..start + input.len()]);
            },
        )
        .changes(|reverb| reverb.retarget(&controls(0.7, 0.2)))
        .longest(Samples::new(2_000))
        // over its longest comb and its all-passes
        .floor(Db::new(-60.0))
        .run()
        .unwrap();
    }
}

/// A level these reverbs' tails are claimed to.
const FLOOR: Db = Db::new(-60.0);
const RATE: SampleRate = SampleRate::HZ_48000;

/// Runs `process` from a mono input into two channels and writes the first out.
fn left(input: &[f32], output: &mut [f32], process: impl FnOnce(&mut Block<'_, f32>)) {
    let mut both = [0.0f32; 128];
    let both = &mut both[..2 * input.len()];
    let mut block = Block::new(
        Planes::mono(input),
        PlanesMut::new(both, ChannelCount::STEREO).expect("two channels"),
    )
    .expect("same length");
    process(&mut block);
    output.copy_from_slice(&both[..input.len()]);
}

fn mono<'a>(input: &'a [f32], output: &'a mut [f32]) -> Block<'a, f32> {
    Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length")
}

fn lines() -> FdnLayout {
    let lengths = [241, 307, 353, 401].map(|n| NonZeroUsize::new(n).unwrap());
    FdnLayout::new(lengths.to_vec())
}

/// The settings of the FDNs below.
fn fdn_controls(seconds: f64, diffusion: f64) -> FdnControls {
    FdnControls {
        low: Some(Seconds::new(seconds)),
        mid: Some(Seconds::new(seconds)),
        high: Some(Seconds::new(seconds / 2.0)),
        diffusion: Mix::new(diffusion).unwrap(),
        ..FdnControls::DEFAULT
    }
}

#[test]
fn fdn_reverb() {
    check_stateful_processor(
        || {
            let mut reverb = FdnReverb::<f32>::new(&lines(), RATE).expect("a layout");
            reverb.retarget(&fdn_controls(0.3, 0.5)).expect("in range");
            reverb.jump_to_target();
            reverb
        },
        |reverb, input, output| {
            left(input, output, |block| {
                reverb.process(block).expect("stereo")
            })
        },
    )
    .changes(|reverb| {
        // A size near the first: the check wants every ramp over within a second.
        let size = Mix::new(0.55).unwrap();
        let controls = FdnControls {
            size,
            ..fdn_controls(0.5, 1.0)
        };
        reverb.retarget(&controls).expect("in range")
    })
    .longest(Samples::new(1_000))
    .floor(FLOOR)
    .run()
    .unwrap();
}

/// What a reverb heard before a skip never sounds again, also with a larger size set after it.
#[test]
fn a_larger_size_after_a_skip_plays_nothing_old() {
    let lengths = [20_011, 22_013, 24_001, 26_003].map(|n| NonZeroUsize::new(n).unwrap());
    let mut reverb =
        FdnReverb::<f32>::new(&FdnLayout::new(lengths.to_vec()), RATE).expect("a layout");
    let controls = |size: f64| FdnControls {
        size: Mix::new(size).unwrap(),
        ..fdn_controls(0.05, 1.0)
    };
    reverb.retarget(&controls(0.0)).expect("in range");
    reverb.jump_to_target();
    // Runs `frames` frames of `level` and returns the largest magnitude that comes out.
    let run = |reverb: &mut FdnReverb<f32>, level: f32, frames: usize| {
        let mut peak = 0.0f32;
        for start in (0..frames).step_by(64) {
            let n = 64.min(frames - start);
            let input = [level; 64];
            let mut output = [0.0f32; 64];
            left(&input[..n], &mut output[..n], |block| {
                reverb.process(block).expect("stereo")
            });
            peak = output[..n].iter().fold(peak, |p, y| p.max(y.abs()));
        }
        peak
    };
    run(&mut reverb, 1.0, 96_000);
    let tail = reverb.tail(FLOOR).samples().expect("a finite tail").get();
    run(&mut reverb, 0.0, tail);
    reverb.advance(Samples::new(48_000));
    assert!(reverb.is_at_rest());
    reverb.retarget(&controls(1.0)).expect("in range");
    reverb.jump_to_target();
    assert_eq!(run(&mut reverb, 0.0, 96_000), 0.0);
    // What comes in after the skip comes out as ever.
    assert!(run(&mut reverb, 1.0, 96_000) > 0.0);
}

#[cfg(feature = "fft")]
#[test]
fn shimmer() {
    use tutti_dsp_reverb::Shimmer;
    use tutti_dsp_stft::{ColaGeometry, HopSize, PitchShift, StftGeometry, WindowLength};

    let window = StftGeometry::new(
        RATE,
        WindowLength::new(Samples::new(1_024)).unwrap(),
        HopSize::new(Samples::new(256)).unwrap(),
    );
    let geometry = ColaGeometry::try_from(window).expect("overlaps to a constant");
    check_stateful_processor(
        || {
            let mut shimmer =
                Shimmer::<f32>::new(&lines(), RATE, PitchShift::new(1_200.0).unwrap(), geometry)
                    .expect("a layout");
            shimmer.retarget(&fdn_controls(0.3, 0.5)).expect("in range");
            shimmer.set_amount(Mix::new(0.3).unwrap());
            shimmer.jump_to_target();
            shimmer
        },
        |shimmer, input, output| {
            left(input, output, |block| {
                shimmer.process(block).expect("stereo")
            })
        },
    )
    .changes(|shimmer| {
        shimmer.retarget(&fdn_controls(0.5, 1.0)).expect("in range");
        shimmer.set_amount(Mix::new(0.8).unwrap());
    })
    .longest(Samples::new(4_000))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn plate_reverb() {
    let controls = |seconds: f64, damping: f64| PlateControls {
        decay: Some(Seconds::new(seconds)),
        damping: Mix::new(damping).unwrap(),
        ..PlateControls::DEFAULT
    };
    check_stateful_processor(
        || {
            let mut plate = PlateReverb::<f32>::new(&PlateLayout::DEFAULT, RATE);
            plate.retarget(&controls(0.4, 0.2)).expect("in range");
            plate.jump_to_target();
            plate
        },
        |plate, input, output| left(input, output, |block| plate.process(block).expect("stereo")),
    )
    .changes(|plate| plate.retarget(&controls(0.8, 0.6)).expect("in range"))
    .longest(Samples::new(12_000))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn spring_reverb() {
    let controls = |seconds: f64, tone: f64| SpringControls {
        decay: Some(Seconds::new(seconds)),
        tone: Hz::new(tone),
        ..SpringControls::DEFAULT
    };
    check_stateful_processor(
        || {
            let mut spring =
                SpringReverb::<f32>::new(&SpringLayout::DEFAULT, RATE).expect("a layout");
            spring.retarget(&controls(0.5, 4_000.0)).expect("in range");
            spring.jump_to_target();
            spring
        },
        |spring, input, output| {
            if SpringLayout::DEFAULT.width() == ChannelCount::MONO {
                spring.process(&mut mono(input, output)).expect("mono");
            } else {
                let mut two = [0.0f32; 128];
                let mut out = [0.0f32; 128];
                let frames = input.len();
                two[..frames].copy_from_slice(input);
                two[frames..2 * frames].copy_from_slice(input);
                let mut block = Block::new(
                    Planes::new(&two[..2 * frames], ChannelCount::STEREO).expect("two"),
                    PlanesMut::new(&mut out[..2 * frames], ChannelCount::STEREO).expect("two"),
                )
                .expect("same length");
                spring.process(&mut block).expect("stereo");
                output.copy_from_slice(&out[..frames]);
            }
        },
    )
    .changes(|spring| spring.retarget(&controls(1.0, 2_000.0)).expect("in range"))
    .longest(Samples::new(12_000))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn decorrelator() {
    let density = VelvetDensity::new(Hz::new(2_000.0)).unwrap();
    let length = VelvetLength::new(Seconds::new(0.03)).unwrap();
    check_stateful_processor(
        || {
            Decorrelator::<f32>::new(ChannelCount::MONO, RATE, density, length, 7)
                .expect("sequences")
        },
        |decorrelator, input, output| {
            decorrelator
                .process(&mut mono(input, output))
                .expect("mono");
        },
    )
    .longest(Samples::new(1_500))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn early_reflections() {
    let tap = |delay: f64, gain: f64| Tap {
        delay: SampleSpan::new(delay).unwrap(),
        gain: Gain::new(gain),
        channel: ChannelIndex::new(0).unwrap(),
    };
    check_stateful_processor(
        || {
            EarlyReflections::<f32>::new(&[tap(10.0, 0.7), tap(331.5, 0.4), tap(900.0, -0.3)])
                .expect("taps")
        },
        |early, input, output| early.process(&mut mono(input, output)).expect("mono"),
    )
    .longest(Samples::new(901))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn nested_all_pass() {
    let level = |delay, gain| AllPass {
        delay: NonZeroUsize::new(delay).unwrap(),
        gain: AllPassCoefficient::new(gain).unwrap(),
    };
    check_stateful_processor(
        || NestedAllPass::<f32>::new(level(113, 0.6), &[level(37, 0.5), level(11, -0.4)]),
        |diffuser, input, output| {
            output.copy_from_slice(input);
            diffuser.process(output);
        },
    )
    .longest(Samples::new(161))
    .floor(FLOOR)
    .run()
    .unwrap();
}

/// A node that skips calls `advance` alone, and the shimmer comes to rest by it: also at a floor
/// that the feedback has not died out to zero under.
#[cfg(feature = "fft")]
#[test]
fn a_skipped_shimmer_comes_to_rest() {
    use tutti_dsp_processor::StatefulProcessor;
    use tutti_dsp_reverb::Shimmer;
    use tutti_dsp_stft::{ColaGeometry, HopSize, PitchShift, StftGeometry, WindowLength};

    let window = StftGeometry::new(
        RATE,
        WindowLength::new(Samples::new(1_024)).unwrap(),
        HopSize::new(Samples::new(256)).unwrap(),
    );
    let geometry = ColaGeometry::try_from(window).expect("overlaps to a constant");
    let mut shimmer =
        Shimmer::<f32>::new(&lines(), RATE, PitchShift::new(1_200.0).unwrap(), geometry)
            .expect("a layout");
    shimmer.set_amount(Mix::new(0.5).unwrap());
    shimmer.jump_to_target();
    let run = |shimmer: &mut Shimmer<f32>, level: f32| {
        let (input, mut output) = ([level; 64], [0.0f32; 64]);
        left(&input, &mut output, |block| {
            shimmer.process(block).expect("stereo")
        });
    };
    for _ in 0..100 {
        run(&mut shimmer, 0.5);
    }
    let tail = shimmer
        .tail(Db::new(-30.0))
        .samples()
        .expect("a figure")
        .get();
    for _ in 0..tail.div_ceil(64) {
        run(&mut shimmer, 0.0);
    }
    StatefulProcessor::advance(&mut shimmer, Samples::new(64 * 4_000));
    assert!(shimmer.is_at_rest());
    // Nothing is left in the delayed feedback or the shifter to play.
    for _ in 0..500 {
        let (input, mut output) = ([0.0f32; 64], [1.0f32; 64]);
        left(&input, &mut output, |block| {
            shimmer.process(block).expect("stereo")
        });
        assert_eq!(output, [0.0; 64]);
    }
}

/// A size on its way is a ramp, and the frames left are those the network takes.
#[test]
fn a_size_on_its_way_is_a_ramp_until_the_frames_left_have_run() {
    let size = |size: f64| FdnControls {
        size: Mix::new(size).unwrap(),
        ..fdn_controls(0.3, 0.5)
    };
    let mut reverb = FdnReverb::<f32>::new(&lines(), RATE).expect("a layout");
    reverb.retarget(&size(0.0)).expect("in range");
    reverb.jump_to_target();
    assert_eq!(reverb.ramp_frames_left(), Samples::ZERO);
    let run = |reverb: &mut FdnReverb<f32>, frames: usize| {
        let (input, mut output) = ([0.0f32; 64], [0.0f32; 64]);
        for start in (0..frames).step_by(64) {
            let n = 64.min(frames - start);
            left(&input[..n], &mut output[..n], |block| {
                reverb.process(block).expect("stereo")
            });
        }
    };
    // In the middle of a chunk, so that the next one is not at the next frame.
    run(&mut reverb, 7);
    reverb.retarget(&size(1.0)).expect("in range");
    let frames = reverb.ramp_frames_left().get();
    // Far longer than the 20 ms of the other ramps, which are 960 frames.
    assert!(frames > 10_000, "{frames}");
    let mut skipped = reverb.clone();
    run(&mut reverb, frames - 1);
    assert!(reverb.is_ramping());
    assert_eq!(reverb.ramp_frames_left(), Samples::new(1));
    run(&mut reverb, 1);
    assert!(!reverb.is_ramping());
    assert_eq!(reverb.ramp_frames_left(), Samples::ZERO);
    skipped.advance(Samples::new(frames - 1));
    assert!(skipped.is_ramping());
    skipped.advance(Samples::new(1));
    assert!(!skipped.is_ramping());
}

/// A shimmer counts its network's size and its own amount.
#[cfg(feature = "fft")]
#[test]
fn a_shimmer_says_how_long_its_size_and_its_amount_are_on_their_way() {
    use tutti_dsp_reverb::Shimmer;
    use tutti_dsp_stft::{ColaGeometry, HopSize, PitchShift, StftGeometry, WindowLength};

    let window = StftGeometry::new(
        RATE,
        WindowLength::new(Samples::new(1_024)).unwrap(),
        HopSize::new(Samples::new(256)).unwrap(),
    );
    let geometry = ColaGeometry::try_from(window).expect("overlaps to a constant");
    let mut shimmer =
        Shimmer::<f32>::new(&lines(), RATE, PitchShift::new(1_200.0).unwrap(), geometry)
            .expect("a layout");
    shimmer.jump_to_target();
    let larger = FdnControls {
        size: Mix::new(1.0).unwrap(),
        ..FdnControls::DEFAULT
    };
    for change in [
        &(|s: &mut Shimmer<f32>| s.set_amount(Mix::new(0.9).unwrap()))
            as &dyn Fn(&mut Shimmer<f32>),
        &|s: &mut Shimmer<f32>| s.retarget(&larger).expect("in range"),
    ] {
        change(&mut shimmer);
        let frames = shimmer.ramp_frames_left();
        shimmer.advance(Samples::new(frames.get() - 1));
        assert!(shimmer.is_ramping());
        shimmer.advance(Samples::new(1));
        assert!(!shimmer.is_ramping(), "{frames:?}");
        assert_eq!(shimmer.ramp_frames_left(), Samples::ZERO);
    }
}
