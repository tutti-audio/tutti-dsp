//! The compressor, gate, limiter, brickwall, transient shaper and leveller process, retarget, report
//! their latency and tail and reset after a NaN without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::ChannelCount;
use tutti_dsp_dynamics::{
    Brickwall, BrickwallControls, BrickwallSignals, ChannelWeight, ChannelWeights, CompressorCurve,
    Dynamics, DynamicsControls, DynamicsSignals, Gate, GateControls, GateSignals, KeyFilter,
    Leveller, LevellerControls, LevellerSignals, Limiter, LimiterControls, LimiterSignals,
    Lookahead, TransientControls, TransientDetector, TransientDetectorDesign, TransientShaper,
    TransientSignals, TransientTime, TransientTimes,
};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::{CompressionRatio, Db, Hz, SampleRate, Samples, Seconds};

use crate::{FRAMES, block, stereo_input};

const RATE: SampleRate = SampleRate::HZ_48000;

/// A control signal of `FRAMES` values around `db` dB, one NaN and one infinity among them.
fn driven_db(db: f32) -> Vec<f32> {
    let mut signal: Vec<f32> = (0..FRAMES).map(|i| db + (i % 7) as f32).collect();
    signal[11] = f32::NAN;
    signal[12] = f32::INFINITY;
    signal
}

#[test]
fn a_compressor_runs_without_allocating() {
    let mut compressor = Dynamics::<f32, CompressorCurve>::new(
        ChannelCount::STEREO,
        RATE,
        Samples::new(240),
        CompressorCurve::default(),
    );
    let input = stereo_input();
    let mut output = vec![0.0f32; 2 * FRAMES];
    let driven = driven_db(-25.0);
    let zeros = vec![0.0f32; FRAMES];
    assert_no_alloc(|| {
        let still = Modulation {
            law: Offset::Linear,
            frames: &zeros[..],
        };
        let moved = Modulation {
            law: Offset::Linear,
            frames: &driven[..],
        };
        for round in 0..100 {
            compressor
                .retarget(&DynamicsControls {
                    makeup: Db::new(f64::from(round % 3)),
                    key_filter: if round % 2 == 0 {
                        KeyFilter::high_pass(Hz::new(100.0 + f64::from(round)))
                    } else {
                        KeyFilter::Off
                    },
                    ..DynamicsControls::new(
                        CompressorCurve::new(
                            Db::new(-30.0 + f64::from(round % 7)),
                            Some(CompressionRatio::new(2.0 + f64::from(round % 5)).unwrap()),
                            Db::new(0.0),
                        )
                        .unwrap(),
                    )
                })
                .unwrap();
            let mut block = block(&input, &mut output);
            let key = block.input();
            let signals = DynamicsSignals {
                threshold: still,
                makeup: still,
                attack: still,
                release: still,
            };
            compressor.process(signals, key, &mut block).unwrap();
            // Every control driven per frame, a NaN among the frames.
            let signals = DynamicsSignals {
                threshold: moved,
                makeup: moved,
                attack: moved,
                release: moved,
            };
            compressor
                .process(signals, block.input(), &mut block)
                .unwrap();
            let _ = (
                compressor.width(),
                compressor.take_deepest(),
                compressor.latency(),
                compressor.tail(TAIL_FLOOR),
            );
        }
        compressor.jump_to_target();
        compressor.reset();
    });
}

#[test]
fn a_gate_runs_without_allocating() {
    let mut gate = Gate::<f32>::new(ChannelCount::STEREO, RATE, Samples::new(240));
    let input = stereo_input();
    let mut output = vec![0.0f32; 2 * FRAMES];
    let driven = driven_db(-25.0);
    let zeros = vec![0.0f32; FRAMES];
    assert_no_alloc(|| {
        let still = Modulation {
            law: Offset::Linear,
            frames: &zeros[..],
        };
        let moved = Modulation {
            law: Offset::Linear,
            frames: &driven[..],
        };
        for round in 0..100 {
            gate.retarget(&GateControls {
                threshold: Db::new(-20.0 - f64::from(round % 9)),
                range: Db::new(-f64::from(round % 40)),
                hold: Seconds::new(0.001 * f64::from(round % 4)),
                ratio: Some(CompressionRatio::new(1.0 + f64::from(round % 3)).unwrap()),
                ..GateControls::default()
            })
            .unwrap();
            let mut block = block(&input, &mut output);
            let key = block.input();
            let signals = GateSignals {
                threshold: still,
                attack: still,
                release: still,
                hold: still,
                range: still,
            };
            gate.process(signals, key, &mut block).unwrap();
            // Every control driven per frame, a NaN among the frames.
            let signals = GateSignals {
                threshold: moved,
                attack: moved,
                release: moved,
                hold: moved,
                range: moved,
            };
            gate.process(signals, block.input(), &mut block).unwrap();
            let _ = (gate.width(), gate.latency(), gate.tail(TAIL_FLOOR));
        }
        gate.jump_to_target();
        gate.reset();
    });
}

#[test]
fn a_limiter_runs_in_both_modes_without_allocating() {
    let lookahead = Lookahead::new(Seconds::new(0.002)).unwrap();
    let mut limiters = [
        Limiter::<f32>::new(ChannelCount::STEREO, RATE, lookahead),
        Limiter::<f32>::true_peak(ChannelCount::STEREO, RATE, lookahead).unwrap(),
    ];
    let input = stereo_input();
    let mut output = vec![0.0f32; 2 * FRAMES];
    let driven = driven_db(-9.0);
    let zeros = vec![0.0f32; FRAMES];
    assert_no_alloc(|| {
        let still = Modulation {
            law: Offset::Linear,
            frames: &zeros[..],
        };
        let moved = Modulation {
            law: Offset::Linear,
            frames: &driven[..],
        };
        for limiter in &mut limiters {
            for round in 0..100 {
                limiter
                    .retarget(&LimiterControls {
                        threshold: Db::new(-12.0 + f64::from(round % 6)),
                        ceiling: Db::new(-3.0 + f64::from(round % 3) * 0.5),
                        release: Seconds::new(0.002 + f64::from(round % 5) * 0.01),
                    })
                    .unwrap();
                let mut block = block(&input, &mut output);
                let signals = LimiterSignals {
                    threshold: still,
                    ceiling: still,
                    release: still,
                };
                limiter.process(signals, &mut block).unwrap();
                // Every control driven per frame, a NaN among the frames.
                let signals = LimiterSignals {
                    threshold: moved,
                    ceiling: moved,
                    release: moved,
                };
                limiter.process(signals, &mut block).unwrap();
                let _ = (limiter.width(), limiter.latency(), limiter.tail(TAIL_FLOOR));
                let _ = limiter.take_deepest();
            }
            limiter.reset();
        }
    });
}

#[test]
fn a_brickwall_runs_without_allocating() {
    let mut wall = Brickwall::<f32>::new(ChannelCount::STEREO);
    let input = stereo_input();
    let mut output = vec![0.0f32; 2 * FRAMES];
    let driven = driven_db(-6.0);
    let zeros = vec![0.0f32; FRAMES];
    assert_no_alloc(|| {
        for round in 0..100 {
            wall.retarget(&BrickwallControls {
                ceiling: Db::new(-f64::from(round % 12)),
            })
            .unwrap();
            let mut block = block(&input, &mut output);
            for offsets in [&zeros, &driven] {
                let ceiling = Modulation {
                    law: Offset::Linear,
                    frames: &offsets[..],
                };
                wall.process(BrickwallSignals { ceiling }, &mut block)
                    .unwrap();
            }
            let _ = (wall.width(), wall.latency(), wall.tail(TAIL_FLOOR));
        }
    });
}

#[test]
fn a_transient_shaper_runs_without_allocating() {
    let time = |t| TransientTime::new(Seconds::new(t)).unwrap();
    let times = TransientTimes::new(time(0.001), time(0.05)).unwrap();
    let mut shaper =
        TransientShaper::<f32>::new(ChannelCount::STEREO, RATE, times, Samples::new(240));
    let input = stereo_input();
    let mut output = vec![0.0f32; 2 * FRAMES];
    let zeros = vec![0.0f32; FRAMES];
    let driven = driven_db(-3.0);
    assert_no_alloc(|| {
        for round in 0..100 {
            shaper
                .retarget(&TransientControls {
                    attack: Db::new(f64::from(round % 25) - 12.0),
                    sustain: Db::new(f64::from(round % 13) - 6.0),
                })
                .unwrap();
            let mut block = block(&input, &mut output);
            for offsets in [&zeros, &driven] {
                let amounts = Modulation {
                    law: Offset::Linear,
                    frames: &offsets[..],
                };
                let signals = TransientSignals {
                    attack: amounts,
                    sustain: amounts,
                };
                shaper.process(signals, &mut block).unwrap();
            }
            let _ = (shaper.width(), shaper.latency(), shaper.tail(TAIL_FLOOR));
        }
        shaper.jump_to_target();
        shaper.reset();
    });
}

#[test]
fn a_leveller_runs_without_allocating() {
    let weights = ChannelWeights::new([ChannelWeight::Unity, ChannelWeight::Unity]).unwrap();
    let mut leveller = Leveller::<f32>::new(RATE, &weights).unwrap();
    let input = stereo_input();
    let mut output = vec![0.0f32; 2 * FRAMES];
    let zeros = vec![0.0f32; FRAMES];
    let driven = driven_db(-3.0);
    assert_no_alloc(|| {
        // 100 frames a call: a hop of 4800 frames completes every 48 calls.
        for round in 0..300 {
            leveller
                .retarget(&LevellerControls {
                    target: Db::new(-23.0 + f64::from(round % 5)),
                    ..LevellerControls::default()
                })
                .unwrap();
            let mut block = block(&input, &mut output);
            for offsets in [&zeros, &driven] {
                let signal = Modulation {
                    law: Offset::Linear,
                    frames: &offsets[..],
                };
                let signals = LevellerSignals {
                    target: signal,
                    max_boost: signal,
                    max_cut: signal,
                    gate: signal,
                    attack: signal,
                    release: signal,
                };
                leveller.process(signals, &mut block).unwrap();
            }
            let _ = (
                leveller.width(),
                leveller.gain(),
                leveller.short_term(),
                leveller.latency(),
                leveller.gain_tail(TAIL_FLOOR),
            );
        }
        leveller.reset();
    });
}

#[test]
fn a_transient_detector_runs_without_allocating() {
    let mut detector =
        TransientDetector::<f32>::new(RATE, &TransientDetectorDesign::default()).unwrap();
    let input = stereo_input();
    assert_no_alloc(|| {
        for _ in 0..100 {
            // The second channel carries a NaN, an infinity and loud frames.
            for &x in &input[FRAMES..] {
                let _ = detector.push(x);
            }
            detector.reset();
        }
    });
}
