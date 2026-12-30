//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_dynamics::{
    ChannelWeight, ChannelWeights, CompressorCurve, DynamicEq, DynamicEqControls, DynamicEqSignals,
    DynamicMode, Dynamics, DynamicsControls, DynamicsSignals, EnvelopeFilter,
    EnvelopeFilterControls, EnvelopeFilterSignals, FilterResponse, GainCurve, Gate, GateControls,
    GateSignals, KeyFilter, Leveller, LevellerControls, LevellerSignals, Limiter, LimiterControls,
    LimiterSignals, Lookahead, Multiband, MultibandControls, MultibandSignals, TransientControls,
    TransientShaper, TransientSignals, TransientTimes, UpwardCompressorCurve,
};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_processor::{
    Input, ProcessorCheck, Ran, ResetsTo, SilenceSkipper, StatefulProcessor,
    check_stateful_processor,
};
use tutti_dsp_recursive_design::{CrossoverDesign, MAX_SPLITS};
use tutti_units::{
    Ballistics, CompressionRatio, Db, Hz, Q, SampleRate, Samples, Seconds, Semitones,
};

/// [`check_stateful_processor`], after a comparison it does not make: a processor moved over
/// silence with `advance` once its tail has run out is as one that ran that silence, and at rest.
fn check_both<'a, P: StatefulProcessor + 'a>(
    build: impl Fn() -> P + 'a,
    process: impl Fn(&mut P, &[f32], &mut [f32]) + 'a,
) -> ProcessorCheck<'a, P> {
    advances_as_it_runs(&build, &process);
    check_stateful_processor(build, process)
}

fn advances_as_it_runs<P: StatefulProcessor>(
    build: &impl Fn() -> P,
    process: &impl Fn(&mut P, &[f32], &mut [f32]),
) {
    let run = |processor: &mut P, input: &[f32]| {
        let mut output = vec![0.0; input.len()];
        for (input, output) in input.chunks(64).zip(output.chunks_mut(64)) {
            process(processor, input, output);
        }
        output
    };
    let sound: Vec<f32> = (0..24_000_u32)
        .map(|i| (i.wrapping_mul(7919) % 1_000) as f32 / 500.0 - 1.0)
        .collect();
    let done = || {
        let mut processor = build();
        run(&mut processor, &sound);
        let mut silent = 0;
        while !processor
            .tail(FLOOR)
            .samples()
            .is_some_and(|tail| silent >= processor.latency().get().get() + tail.get())
        {
            assert!(silent < 480_000, "the tail never runs out");
            run(&mut processor, &[0.0; 64]);
            silent += 64;
        }
        processor
    };
    let most = FLOOR.to_amplitude().get() as f32;
    for frames in [1, 1_000, 48_000] {
        let mut ran = done();
        run(&mut ran, &vec![0.0; frames]);
        let mut advanced = done();
        advanced.advance(Samples::new(frames));
        assert!(
            advanced.is_at_rest(),
            "not at rest after `advance` over {frames} frames"
        );
        let ran = run(&mut ran, &sound[..4_800]);
        let advanced = run(&mut advanced, &sound[..4_800]);
        for (at, (a, b)) in ran.iter().zip(&advanced).enumerate() {
            assert!(
                (a - b).abs() <= most,
                "after {frames} frames, frame {at}: {a} run, {b} advanced"
            );
        }
    }
}

/// A processor with times of 1 and 20 ms and a key filter, checked with its makeup changed.
fn check<C: GainCurve + Copy + Send>(curve: C, resets_to: ResetsTo) {
    let controls = |makeup: f64| {
        let mut controls = DynamicsControls::new(curve);
        controls.times = Ballistics::new(Seconds::new(0.001), Seconds::new(0.02)).unwrap();
        controls.makeup = Db::new(makeup);
        controls.key_filter = KeyFilter::high_pass(Hz::new(200.0));
        controls
    };
    check_both(
        || {
            let mut dynamics = Dynamics::<f32, C>::new(
                ChannelCount::MONO,
                SampleRate::HZ_48000,
                Samples::new(960),
                curve,
            );
            dynamics.retarget(&controls(0.0)).expect("in range");
            dynamics.jump_to_target();
            dynamics
        },
        |dynamics, input, output| {
            let zeros = [0.0f32; 64];
            let still = Modulation {
                law: Offset::Linear,
                frames: &zeros[..],
            };
            let signals = DynamicsSignals {
                threshold: still,
                makeup: still,
                attack: still,
                release: still,
            };
            let mut block =
                Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length");
            dynamics
                .process(signals, Planes::mono(input), &mut block)
                .expect("mono");
        },
    )
    .changes(|dynamics| dynamics.retarget(&controls(6.0)).expect("in range"))
    .floor(Db::new(-90.0))
    .resets_to(resets_to)
    .run()
    .unwrap();
}

#[test]
fn compressor() {
    let ratio = Some(CompressionRatio::new(4.0).unwrap());
    check(
        CompressorCurve::new(Db::new(-30.0), ratio, Db::new(6.0)).unwrap(),
        ResetsTo::Silence,
    );
}

/// Its gain rests at a lift of 12 dB, which `new` and `reset` leave out.
#[test]
fn upward_compressor() {
    let ratio = Some(CompressionRatio::new(2.0).unwrap());
    check(
        UpwardCompressorCurve::new(Db::new(-30.0), ratio, Db::new(0.0), Db::new(12.0)).unwrap(),
        ResetsTo::New,
    );
}

/// An upward compressor whose range is turned down during a long silence: the gain it keeps moves,
/// which a skipper must run and not skip. The next quiet sound is as through one never skipped.
#[test]
fn a_skipper_runs_what_a_change_moves() {
    let ratio = Some(CompressionRatio::new(4.0).unwrap());
    let curve = |range: f64| {
        UpwardCompressorCurve::new(Db::new(-20.0), ratio, Db::new(0.0), Db::new(range)).unwrap()
    };
    let controls = |range: f64| {
        let mut controls = DynamicsControls::new(curve(range));
        controls.times = Ballistics::new(Seconds::new(0.005), Seconds::new(0.1)).unwrap();
        controls
    };
    let build = || {
        let mut dynamics = Dynamics::<f32, UpwardCompressorCurve>::new(
            ChannelCount::MONO,
            SampleRate::HZ_48000,
            Samples::new(960),
            curve(12.0),
        );
        dynamics.retarget(&controls(12.0)).expect("in range");
        dynamics
    };
    let process =
        |dynamics: &mut Dynamics<f32, UpwardCompressorCurve>, input: &[f32], output: &mut [f32]| {
            let zeros = [0.0f32; 64];
            let still = Modulation {
                law: Offset::Linear,
                frames: &zeros[..],
            };
            let signals = DynamicsSignals {
                threshold: still,
                makeup: still,
                attack: still,
                release: still,
            };
            let mut block =
                Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length");
            dynamics
                .process(signals, Planes::mono(input), &mut block)
                .expect("mono");
        };

    let mut never = build();
    let mut skipper = SilenceSkipper::new(build(), Db::new(-120.0));
    let mut skipped = 0;
    let mut difference = 0.0f32;
    // Ten seconds of silence, the range turned to 3 dB at five, then a quiet sound.
    for block in 0..8_000 {
        if block == 3_750 {
            never.retarget(&controls(3.0)).expect("in range");
            skipper.change(|dynamics| dynamics.retarget(&controls(3.0)).expect("in range"));
        }
        let (level, silent) = if block < 7_500 {
            (0.0, Input::Silent)
        } else {
            (0.01, Input::Sound)
        };
        let input = [level; 64];
        let (mut a, mut b) = ([0.0; 64], [0.0; 64]);
        process(&mut never, &input, &mut a);
        if skipper.run(Samples::new(64), silent, |d| process(d, &input, &mut b)) == Ran::Skipped {
            skipped += 1;
        }
        for (a, b) in a.iter().zip(&b) {
            difference = difference.max((a - b).abs());
        }
    }
    assert!(skipped > 5_000, "{skipped} blocks skipped");
    assert!(difference < 1e-6, "{difference}");
}

const FLOOR: Db = Db::new(-90.0);
const RATE: SampleRate = SampleRate::HZ_48000;
const ZEROS: [f32; 64] = [0.0; 64];

/// A per-frame signal that moves nothing.
const STILL: Modulation<'static, f32> = Modulation {
    law: Offset::Linear,
    frames: &ZEROS,
};

fn mono<'a>(input: &'a [f32], output: &'a mut [f32]) -> Block<'a, f32> {
    Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length")
}

fn times(attack: f64, release: f64) -> Ballistics {
    Ballistics::new(Seconds::new(attack), Seconds::new(release)).unwrap()
}

#[test]
fn gate() {
    let controls = |range: f64| GateControls {
        threshold: Db::new(-20.0),
        times: times(0.002, 0.05),
        hold: Seconds::new(0.01),
        range: Db::new(range),
        ..GateControls::default()
    };
    check_both(
        || {
            let mut gate = Gate::<f32>::new(ChannelCount::MONO, RATE, Samples::new(960));
            gate.retarget(&controls(-40.0)).expect("in range");
            gate.jump_to_target();
            gate
        },
        |gate, input, output| {
            let signals = GateSignals {
                threshold: STILL,
                attack: STILL,
                release: STILL,
                hold: STILL,
                range: STILL,
            };
            gate.process(signals, Planes::mono(input), &mut mono(input, output))
                .expect("mono");
        },
    )
    .changes(|gate| gate.retarget(&controls(-12.0)).expect("in range"))
    .floor(FLOOR)
    .run()
    .unwrap();
}

/// An upward band starts at 0 dB after a `reset`, and a downward one where silence leaves it.
#[test]
fn dynamic_eq() {
    for (mode, resets_to) in [
        (DynamicMode::Downward, ResetsTo::Silence),
        (DynamicMode::Upward, ResetsTo::New),
    ] {
        let controls = |centre: f64| DynamicEqControls {
            centre: Hz::new(centre),
            mode,
            threshold: Db::new(-20.0),
            ratio: Some(CompressionRatio::new(4.0).unwrap()),
            times: times(0.005, 0.05),
            ..DynamicEqControls::default()
        };
        check_both(
            || {
                let mut eq = DynamicEq::<f32>::new(ChannelCount::MONO, RATE, Samples::new(32))
                    .expect("an interval in range");
                eq.retarget(&controls(1_000.0)).expect("in range");
                eq.jump_to_target();
                eq
            },
            |eq, input, output| {
                let signals = DynamicEqSignals {
                    centre: STILL,
                    q: STILL,
                    threshold: STILL,
                    attack: STILL,
                    release: STILL,
                    range: STILL,
                };
                eq.process(signals, Planes::mono(input), &mut mono(input, output))
                    .expect("mono");
            },
        )
        .changes(|eq| eq.retarget(&controls(3_000.0)).expect("in range"))
        .floor(FLOOR)
        .resets_to(resets_to)
        .run()
        .unwrap();
    }
}

#[test]
fn envelope_filter() {
    let controls = |base: f64| EnvelopeFilterControls {
        base: Hz::new(base),
        depth: Semitones::new(36.0),
        q: Q::new(4.0).unwrap(),
        times: times(0.005, 0.02),
    };
    check_both(
        || {
            let mut filter = EnvelopeFilter::<f32>::new(
                ChannelCount::MONO,
                RATE,
                FilterResponse::LowPass,
                Samples::new(16),
            )
            .expect("an interval in range");
            filter.retarget(&controls(200.0)).expect("in range");
            filter.jump_to_target();
            filter
        },
        |filter, input, output| {
            let signals = EnvelopeFilterSignals {
                base: STILL,
                depth: STILL,
                q: STILL,
                attack: STILL,
                release: STILL,
            };
            filter
                .process(signals, &mut mono(input, output))
                .expect("mono");
        },
    )
    .changes(|filter| filter.retarget(&controls(800.0)).expect("in range"))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn limiter() {
    let build = || Limiter::<f32>::new(ChannelCount::MONO, RATE, Lookahead::DEFAULT);
    let latency = build().latency().get();
    for true_peak in [false, true] {
        let controls = |release: f64| LimiterControls {
            threshold: Db::new(-12.0),
            ceiling: Db::new(-6.0),
            release: Seconds::new(release),
        };
        check_both(
            || {
                let mut limiter = if true_peak {
                    Limiter::<f32>::true_peak(ChannelCount::MONO, RATE, Lookahead::DEFAULT)
                        .expect("a design")
                } else {
                    build()
                };
                limiter.retarget(&controls(0.05)).expect("in range");
                limiter
            },
            |limiter, input, output| {
                let signals = LimiterSignals {
                    threshold: STILL,
                    ceiling: STILL,
                    release: STILL,
                };
                limiter
                    .process(signals, &mut mono(input, output))
                    .expect("mono");
            },
        )
        // The release does not move where the gain rests.
        .changes(|limiter| limiter.retarget(&controls(0.02)).expect("in range"))
        .longest(Samples::new(latency.get() + 64))
        .floor(FLOOR)
        .run()
        .unwrap();
    }
}

/// Silence does not bring its gain back, so `reset` gives what a new one gives.
#[test]
fn leveller() {
    let controls = |attack: f64| LevellerControls {
        times: times(attack, 0.3),
        ..LevellerControls::default()
    };
    let weights = ChannelWeights::new([ChannelWeight::Unity]).expect("one channel");
    check_stateful_processor(
        || {
            let mut leveller = Leveller::<f32>::new(RATE, &weights).expect("a design");
            leveller.retarget(&controls(0.2)).expect("in range");
            leveller
        },
        |leveller, input, output| {
            let signals = LevellerSignals {
                target: STILL,
                max_boost: STILL,
                max_cut: STILL,
                gate: STILL,
                attack: STILL,
                release: STILL,
            };
            leveller
                .process(signals, &mut mono(input, output))
                .expect("mono");
        },
    )
    .changes(|leveller| leveller.retarget(&controls(0.1)).expect("in range"))
    .floor(Db::new(-60.0))
    .resets_to(ResetsTo::New)
    .run()
    .unwrap();
}

#[test]
fn multiband() {
    let design = |split: f64| CrossoverDesign::new(&[Hz::new(split)], RATE).expect("under Nyquist");
    let controls = |split: f64, makeup: f64| {
        let mut controls = MultibandControls::new(design(split));
        for band in &mut controls.bands {
            let ratio = Some(CompressionRatio::new(4.0).unwrap());
            band.compressor.curve =
                CompressorCurve::new(Db::new(-20.0), ratio, Db::new(0.0)).expect("in range");
            band.compressor.times = times(0.005, 0.05);
            band.compressor.makeup = Db::new(makeup);
        }
        controls
    };
    check_both(
        || {
            let mut multiband = Multiband::<f32>::new(
                ChannelCount::MONO,
                design(300.0),
                Samples::new(960),
                Samples::new(32),
            )
            .expect("an interval in range");
            multiband
                .retarget(&controls(300.0, 0.0))
                .expect("two bands");
            multiband.jump_to_target();
            multiband
        },
        |multiband, input, output| {
            let split = [STILL; MAX_SPLITS];
            let band = DynamicsSignals {
                threshold: STILL,
                makeup: STILL,
                attack: STILL,
                release: STILL,
            };
            let signals = MultibandSignals {
                splits: split,
                bands: [band; CrossoverDesign::MAX_BANDS],
            };
            multiband
                .process(signals, &mut mono(input, output))
                .expect("mono");
        },
    )
    .changes(|multiband| {
        multiband
            .retarget(&controls(3_000.0, 6.0))
            .expect("two bands");
    })
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn transient_shaper() {
    let controls = |attack: f64, sustain: f64| TransientControls {
        attack: Db::new(attack),
        sustain: Db::new(sustain),
    };
    check_both(
        || {
            let mut shaper = TransientShaper::<f32>::new(
                ChannelCount::MONO,
                RATE,
                TransientTimes::default(),
                Samples::new(960),
            );
            shaper.retarget(&controls(6.0, -3.0)).expect("in range");
            shaper.jump_to_target();
            shaper
        },
        |shaper, input, output| {
            let signals = TransientSignals {
                attack: STILL,
                sustain: STILL,
            };
            shaper
                .process(signals, &mut mono(input, output))
                .expect("mono");
        },
    )
    .changes(|shaper| shaper.retarget(&controls(-6.0, 9.0)).expect("in range"))
    .floor(FLOOR)
    .run()
    .unwrap();
}

/// In `f64` the crossover's filters are far from 0 when the tail has run, where an `f32` bank has
/// underflowed to it.
#[test]
fn a_multiband_in_f64_is_at_rest_after_advance() {
    let design = CrossoverDesign::new(&[Hz::new(300.0)], RATE).expect("under Nyquist");
    let mut multiband = Multiband::<f64>::new(
        ChannelCount::MONO,
        design,
        Samples::new(960),
        Samples::new(32),
    )
    .expect("an interval in range");
    let mut controls = MultibandControls::new(design);
    for band in &mut controls.bands {
        band.compressor.times = times(0.001, 0.001);
    }
    multiband.retarget(&controls).expect("two bands");
    multiband.jump_to_target();
    let zeros64 = [0.0f64; 64];
    let still64 = Modulation {
        law: Offset::Linear,
        frames: &zeros64[..],
    };
    let band = DynamicsSignals {
        threshold: still64,
        makeup: still64,
        attack: still64,
        release: still64,
    };
    let signals = MultibandSignals {
        splits: [still64; MAX_SPLITS],
        bands: [band; CrossoverDesign::MAX_BANDS],
    };
    let run = |multiband: &mut Multiband<f64>, input: [f64; 64]| {
        let mut output = [0.0; 64];
        let mut block =
            Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).expect("same length");
        multiband.process(signals, &mut block).expect("mono");
    };
    run(&mut multiband, [0.5; 64]);
    let tail = multiband.tail(FLOOR).samples().expect("a finite tail");
    for _ in 0..tail.get().div_ceil(64) {
        run(&mut multiband, [0.0; 64]);
    }
    assert!(!multiband.is_at_rest());
    multiband.advance(Samples::new(1));
    assert!(multiband.is_at_rest());
}
