//! A processor that is new or reset starts where silence leaves it, but never louder than its
//! input: a cut and a closed gate are there from the first frame, a lift comes in with silence.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_dynamics::{
    CompressorCurve, DynamicEq, DynamicEqControls, DynamicEqSignals, DynamicMode, Dynamics,
    DynamicsControls, DynamicsSignals, GAIN_RAMP, GainCurve, Gate, GateControls, GateSignals,
    UpwardCompressorCurve, UpwardExpanderCurve,
};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_units::{Ballistics, CompressionRatio, Db, SampleRate, Samples, Seconds};

const RATE: SampleRate = SampleRate::HZ_48000;
/// The frames of a block.
const FRAMES: usize = 64;
/// The blocks of silence that leave every processor here at rest: 4 s.
const SILENT_BLOCKS: usize = 3000;

fn still(zeros: &[f32]) -> Modulation<'_, f32> {
    Modulation {
        law: Offset::Linear,
        frames: zeros,
    }
}

fn times() -> Ballistics {
    Ballistics::new(Seconds::new(0.01), Seconds::new(0.1)).unwrap()
}

fn ratio(ratio: f64) -> CompressionRatio {
    CompressionRatio::new(ratio).unwrap()
}

/// What `process` makes of a block of `level`.
fn output(level: f32, mut process: impl FnMut(&mut Block<'_, f32>)) -> Vec<f32> {
    let input = [level; FRAMES];
    let mut output = vec![0.0; FRAMES];
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
    process(&mut block);
    output
}

fn assert_alike(started: &[f32], silent: &[f32]) {
    for (frame, (a, b)) in started.iter().zip(silent).enumerate() {
        assert!(
            (a - b).abs() <= 1e-4 * b.abs(),
            "frame {frame}: {a}, after silence {b}"
        );
    }
}

fn run<C: GainCurve>(processor: &mut Dynamics<f32, C>, level: f32) -> Vec<f32> {
    let zeros = [0.0; FRAMES];
    let signals = DynamicsSignals {
        threshold: still(&zeros),
        makeup: still(&zeros),
        attack: still(&zeros),
        release: still(&zeros),
    };
    output(level, |block| {
        processor.process(signals, block.input(), block).unwrap();
    })
}

/// Checks a `Dynamics` of `curve` that is new, and one that is reset after its times are set.
fn check_dynamics<C: GainCurve + Copy>(curve: C) {
    let new = || {
        Dynamics::<f32, C>::new(
            ChannelCount::MONO,
            RATE,
            GAIN_RAMP.to_samples_ceil(RATE),
            curve,
        )
    };
    let mut silent = new();
    let controls = DynamicsControls {
        times: times(),
        ..DynamicsControls::new(curve)
    };
    silent.retarget(&controls).unwrap();
    for _ in 0..SILENT_BLOCKS {
        run(&mut silent, 0.0);
    }
    assert!(silent.is_at_rest());
    let heard = run(&mut silent, 0.001);

    // Before `retarget`, a new one already rests.
    assert!(new().is_at_rest());
    let mut started = new();
    started.retarget(&controls).unwrap();
    assert_alike(&run(&mut started, 0.001), &heard);

    let mut reset = new();
    reset.retarget(&controls).unwrap();
    run(&mut reset, 0.5);
    reset.reset();
    assert!(reset.is_at_rest());
    assert_alike(&run(&mut reset, 0.001), &heard);
}

/// Checks a `Dynamics` of a `curve` that lifts silence: new and reset it gives its input
/// unchanged at first, and silence brings it to its rest.
fn check_lift<C: GainCurve + Copy>(curve: C) {
    let new = || {
        let mut d = Dynamics::<f32, C>::new(
            ChannelCount::MONO,
            RATE,
            GAIN_RAMP.to_samples_ceil(RATE),
            curve,
        );
        d.retarget(&DynamicsControls {
            times: times(),
            ..DynamicsControls::new(curve)
        })
        .unwrap();
        d
    };
    let mut reset = new();
    for _ in 0..SILENT_BLOCKS {
        run(&mut reset, 0.0);
    }
    reset.reset();
    for mut started in [new(), reset] {
        assert!(started.rest() > Db::UNITY);
        assert!(!started.is_at_rest());
        // A key at which neither curve has moved far from 0 dB in one frame of attack.
        let first = run(&mut started, 0.001)[0];
        assert!(first < 0.0011, "starts lifted: {first}");
        for _ in 0..SILENT_BLOCKS {
            run(&mut started, 0.0);
        }
        assert!(started.is_at_rest());
    }
}

#[test]
fn an_upward_compressor_starts_without_its_lift() {
    let curve = UpwardCompressorCurve::new(
        Db::new(-40.0),
        Some(ratio(2.0)),
        Db::new(0.0),
        Db::new(12.0),
    );
    check_lift(curve.unwrap());
}

#[test]
fn an_upward_expander_that_lifts_silence_starts_without_its_lift() {
    let curve = UpwardExpanderCurve::new(Db::new(-200.0), ratio(2.0), Db::new(0.0), Db::new(12.0));
    check_lift(curve.unwrap());
}

#[test]
fn a_compressor_that_cuts_silence_starts_at_its_cut() {
    let curve = CompressorCurve::new(Db::new(-200.0), Some(ratio(4.0)), Db::new(0.0));
    check_dynamics(curve.unwrap());
}

/// The first block of a gate with `controls` that is reset, and of one that heard silence.
fn check_gate(controls: &GateControls) {
    let zeros = [0.0; FRAMES];
    let signals = GateSignals {
        threshold: still(&zeros),
        attack: still(&zeros),
        release: still(&zeros),
        hold: still(&zeros),
        range: still(&zeros),
    };
    let run = |gate: &mut Gate<f32>, level: f32| {
        output(level, |block| {
            gate.process(signals, block.input(), block).unwrap();
        })
    };
    let new = || {
        let mut gate = Gate::<f32>::new(ChannelCount::MONO, RATE, Samples::new(240));
        gate.retarget(controls).unwrap();
        gate.jump_to_target();
        gate
    };
    let mut silent = new();
    for _ in 0..SILENT_BLOCKS {
        run(&mut silent, 0.0);
    }
    assert!(silent.is_at_rest());
    assert!(silent.rest() > 0.0, "the gate is not closed on silence");

    let mut reset = new();
    run(&mut reset, 0.5);
    reset.reset();
    assert!(reset.is_at_rest());
    // Under the threshold of the expander, so that where the gate stands shows.
    assert_alike(&run(&mut reset, 0.001), &run(&mut silent, 0.001));
}

#[test]
fn a_gate_that_opens_on_silence_is_reset_open() {
    check_gate(&GateControls {
        threshold: Db::new(-200.0),
        times: times(),
        range: Db::new(-80.0),
        ..GateControls::default()
    });
}

#[test]
fn an_expander_that_silence_leaves_part_open_is_reset_part_open() {
    check_gate(&GateControls {
        threshold: Db::new(-40.0),
        times: times(),
        range: Db::new(-80.0),
        ratio: Some(ratio(1.1)),
        ..GateControls::default()
    });
}

/// A first block of a full-scale sound, right after `new` or `reset`, is nowhere louder than the
/// sound: a lift does not start lifted.
#[test]
fn a_full_scale_start_is_not_lifted() {
    let square: Vec<f32> = (0..FRAMES)
        .map(|n| if (n / 24) % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let peak = |x: &[f32]| x.iter().fold(0.0f32, |p, &y| p.max(y.abs()));
    let zeros = [0.0; FRAMES];
    for range in [12.0, 60.0] {
        let curve = UpwardCompressorCurve::new(
            Db::new(-40.0),
            Some(ratio(4.0)),
            Db::new(0.0),
            Db::new(range),
        )
        .unwrap();
        let mut new = Dynamics::<f32, _>::new(
            ChannelCount::MONO,
            RATE,
            GAIN_RAMP.to_samples_ceil(RATE),
            curve,
        );
        new.retarget(&DynamicsControls {
            times: times(),
            ..DynamicsControls::new(curve)
        })
        .unwrap();
        let mut reset = new.clone();
        for _ in 0..SILENT_BLOCKS {
            run(&mut reset, 0.0);
        }
        reset.reset();
        for d in [&mut new, &mut reset] {
            let signals = DynamicsSignals {
                threshold: still(&zeros),
                makeup: still(&zeros),
                attack: still(&zeros),
                release: still(&zeros),
            };
            let mut out = vec![0.0; FRAMES];
            let mut block = Block::new(Planes::mono(&square), PlanesMut::mono(&mut out)).unwrap();
            d.process(signals, block.input(), &mut block).unwrap();
            assert!(peak(&out) <= 1.0, "range {range}: {}", peak(&out));
        }
    }

    let signals = DynamicEqSignals {
        centre: still(&zeros),
        q: still(&zeros),
        threshold: still(&zeros),
        attack: still(&zeros),
        release: still(&zeros),
        range: still(&zeros),
    };
    for range in [12.0, 24.0] {
        let controls = DynamicEqControls {
            mode: DynamicMode::Upward,
            threshold: Db::new(-40.0),
            times: times(),
            ratio: Some(ratio(4.0)),
            range: Db::new(range),
            ..DynamicEqControls::default() // 1 kHz, 48 frames a turn
        };
        let tone: Vec<f32> = (0..FRAMES)
            .map(|n| (std::f64::consts::TAU * n as f64 / 48.0).sin() as f32)
            .collect();
        let mut eq = DynamicEq::<f32>::new(ChannelCount::MONO, RATE, Samples::new(FRAMES)).unwrap();
        eq.retarget(&controls).unwrap();
        eq.jump_to_target();
        for _ in 0..SILENT_BLOCKS {
            let mut out = vec![0.0; FRAMES];
            let mut block =
                Block::new(Planes::mono(&[0.0; FRAMES]), PlanesMut::mono(&mut out)).unwrap();
            eq.process(signals, block.input(), &mut block).unwrap();
        }
        assert_eq!(eq.gain(), Db::new(range));
        eq.reset();
        let mut out = vec![0.0; FRAMES];
        let mut block = Block::new(Planes::mono(&tone), PlanesMut::mono(&mut out)).unwrap();
        eq.process(signals, block.input(), &mut block).unwrap();
        assert!(peak(&out) <= 1.0, "eq range {range}: {}", peak(&out));
    }
}

/// The first block of a dynamic EQ with `controls` that is reset after a tone, and of one that
/// heard silence, and the two.
fn dynamic_eq(controls: &DynamicEqControls) -> (DynamicEq<f32>, DynamicEq<f32>) {
    let zeros = [0.0; FRAMES];
    let signals = DynamicEqSignals {
        centre: still(&zeros),
        q: still(&zeros),
        threshold: still(&zeros),
        attack: still(&zeros),
        release: still(&zeros),
        range: still(&zeros),
    };
    // A tone at the centre of the band, which the lift shows on.
    let tone: Vec<f32> = (0..FRAMES)
        .map(|n| {
            let turns = controls.centre.get() * n as f64 / f64::from(48_000);
            (0.001 * (std::f64::consts::TAU * turns).sin()) as f32
        })
        .collect();
    let run = |eq: &mut DynamicEq<f32>, input: &[f32]| {
        let mut output = vec![0.0; FRAMES];
        let mut block = Block::new(Planes::mono(input), PlanesMut::mono(&mut output)).unwrap();
        eq.process(signals, block.input(), &mut block).unwrap();
        output
    };
    let new = || {
        let mut eq = DynamicEq::<f32>::new(ChannelCount::MONO, RATE, Samples::new(FRAMES)).unwrap();
        eq.retarget(controls).unwrap();
        eq.jump_to_target();
        eq
    };
    let mut silent = new();
    for _ in 0..SILENT_BLOCKS {
        run(&mut silent, &[0.0; FRAMES]);
    }
    assert!(silent.is_at_rest());
    let mut reset = new();
    run(&mut reset, &tone);
    reset.reset();
    (reset, silent)
}

#[test]
fn an_upward_dynamic_eq_is_reset_without_its_lift() {
    let (mut reset, silent) = dynamic_eq(&DynamicEqControls {
        mode: DynamicMode::Upward,
        threshold: Db::new(-40.0),
        times: times(),
        ratio: Some(ratio(2.0)),
        range: Db::new(12.0),
        ..DynamicEqControls::default()
    });
    assert_eq!(silent.gain(), Db::new(12.0));
    assert_eq!(reset.gain(), Db::UNITY);
    assert!(!reset.is_at_rest());
    let zeros = [0.0; FRAMES];
    let signals = DynamicEqSignals {
        centre: still(&zeros),
        q: still(&zeros),
        threshold: still(&zeros),
        attack: still(&zeros),
        release: still(&zeros),
        range: still(&zeros),
    };
    for _ in 0..SILENT_BLOCKS {
        let mut out = vec![0.0; FRAMES];
        let mut block =
            Block::new(Planes::mono(&[0.0; FRAMES]), PlanesMut::mono(&mut out)).unwrap();
        reset.process(signals, block.input(), &mut block).unwrap();
    }
    assert!(reset.is_at_rest());
    assert_eq!(reset.gain(), Db::new(12.0));
}

#[test]
fn a_dynamic_eq_that_cuts_silence_is_reset_cut() {
    let (reset, silent) = dynamic_eq(&DynamicEqControls {
        threshold: Db::new(-200.0),
        times: times(),
        ratio: Some(ratio(4.0)),
        range: Db::new(12.0),
        ..DynamicEqControls::default()
    });
    assert_eq!(silent.gain(), Db::new(-12.0));
    assert_eq!(reset.gain(), Db::new(-12.0));
    assert!(reset.is_at_rest());
}
