use super::*;
use core::f64::consts::TAU;
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{amplitude_at, channel, noise, render};
use tutti_dsp_interpolation::Offset;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::Db;

const RATE: SampleRate = SampleRate::HZ_48000;

/// `process` with a signal of zeros: the controls alone.
trait Still {
    fn still<F: Float>(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch>;
}

impl Still for RingModulator {
    fn still<F: Float>(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let zeros = vec![F::ZERO; block.frames().get()];
        let frequency = Modulation {
            law: Offset::Octaves,
            frames: &zeros,
        };
        self.process(RingModulatorSignals { frequency }, block)
    }
}

fn ring(width: ChannelCount, frequency: f64) -> RingModulator {
    RingModulator::new(
        width,
        RATE,
        &RingModulatorControls {
            frequency: Hz::new(frequency),
        },
    )
}

fn sine(frames: usize, frequency: f64) -> Vec<f64> {
    tutti_dsp_fixtures::sine(frames, Hz::new(frequency), RATE)
}

/// A sine at `f` through a carrier at `fc` has the sum and the difference frequencies, each at half
/// the input's amplitude, and nothing at the carrier, at the input or anywhere else. 4800 frames at
/// 48 kHz hold whole cycles of every multiple of 10 Hz, so the DFT at one is exact.
#[test]
fn a_sine_gives_only_the_sum_and_the_difference() {
    // The difference of the second pair is negative: a cosine's sign does not matter, so it folds.
    for (f, fc) in [(1_000.0, 3_000.0), (5_000.0, 2_000.0), (700.0, 11_300.0)] {
        let mut r = ring(ChannelCount::MONO, fc);
        let y = render(
            ChannelCount::MONO,
            ChannelCount::MONO,
            &sine(4_800, f),
            4_800,
            |_, b| r.still(b).unwrap(),
        );
        let amplitude_of = |hz: f64| amplitude_at(&y, Hz::new(hz), RATE);
        assert!(
            (amplitude_of(f + fc) - 0.5).abs() < 1e-9,
            "sum, {f} and {fc}"
        );
        assert!(
            (amplitude_of((f - fc).abs()) - 0.5).abs() < 1e-9,
            "difference, {f} and {fc}"
        );
        assert!(
            amplitude_of(f) < 1e-9,
            "the input, {f} and {fc}: {}",
            amplitude_of(f)
        );
        assert!(
            amplitude_of(fc) < 1e-9,
            "the carrier, {f} and {fc}: {}",
            amplitude_of(fc)
        );
        assert!(amplitude_of(f + 2.0 * fc) < 1e-9);
    }
}

/// A sine at the carrier's own frequency gives `1/2 - 1/2 cos(2 w n)`: a DC of one half, and the
/// second harmonic.
#[test]
fn a_sine_at_the_carrier_gives_a_half_of_dc() {
    let mut r = ring(ChannelCount::MONO, 2_000.0);
    let y = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &sine(4_800, 2_000.0),
        4_800,
        |_, b| r.still(b).unwrap(),
    );
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    assert!((mean - 0.5).abs() < 1e-9);
    assert!((amplitude_at(&y, Hz::new(4_000.0), RATE) - 0.5).abs() < 1e-9);
}

/// With a constant input of 1 the output is the carrier: `sin(2 pi fc n / fs)`.
#[test]
fn a_constant_input_gives_the_carrier() {
    let mut r = ring(ChannelCount::MONO, 1_234.5);
    let y = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 2_000],
        333,
        |_, b| r.still(b).unwrap(),
    );
    for (n, &y) in y.iter().enumerate() {
        assert!(
            (y - (TAU * 1_234.5 * n as f64 / 48_000.0).sin()).abs() < 1e-12,
            "frame {n}"
        );
    }
}

/// A change of frequency bends the phase's slope and never jumps it: the carrier's step from one
/// frame to the next is at most `2 pi f / fs` of the higher frequency, across the change.
#[test]
fn a_change_of_frequency_does_not_jump_the_carrier() {
    let mut r = ring(ChannelCount::MONO, 100.0);
    let x = [1.0f64; 4_000];
    let a = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &x[..1_000],
        1_000,
        |_, b| r.still(b).unwrap(),
    );
    r.retarget(&RingModulatorControls {
        frequency: Hz::new(3_000.0),
    });
    let b = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &x[..3_000],
        3_000,
        |_, b| r.still(b).unwrap(),
    );
    let carrier: Vec<f64> = a.into_iter().chain(b).collect();
    let bound = TAU * 3_000.0 / 48_000.0;
    for (n, pair) in carrier.windows(2).enumerate() {
        assert!((pair[1] - pair[0]).abs() <= bound + 1e-12, "frame {n}");
    }
    // And the high carrier follows the phase the low one left: the closed form of the two legs.
    let phase = |n: usize| (100.0 * 1_000.0 + 3_000.0 * (n - 1_000) as f64) / 48_000.0;
    assert!((carrier[2_000] - (TAU * phase(2_000)).sin()).abs() < 1e-9);
}

/// Every channel is on the one carrier, in phase, and any cut of the stream renders the same bits,
/// with a retarget at a frame the cuts share (frame 100).
#[test]
fn the_channels_share_the_carrier_and_any_cut_renders_the_same_bits() {
    let w = ChannelCount::STEREO;
    let one = sine(200, 800.0);
    let x: Vec<f64> = one.iter().chain(&one).copied().collect();
    let run = |cut: usize| {
        let mut r = ring(w, 1_700.0);
        render(w, w, &x, cut, |frames, b| {
            if frames.start == 100 {
                r.retarget(&RingModulatorControls {
                    frequency: Hz::new(2_900.0),
                });
            }
            r.still(b).unwrap();
        })
    };
    // Two calls with the retarget between them.
    let whole = run(100);
    assert_eq!(channel(&whole, w, 0), channel(&whole, w, 1));
    for cut in [1, 2, 4, 5, 10, 20, 25, 50] {
        assert_eq!(run(cut), whole, "cut {cut}");
    }
}

/// Below 0 Hz, or not finite, the carrier's phase holds, so a block of ones reads the sine's value at
/// the phase it stopped at; above half the sample rate it runs at half the sample rate.
#[test]
fn a_frequency_that_is_negative_or_not_finite_holds_the_phase_and_a_high_one_is_nyquist() {
    let w = ChannelCount::MONO;
    // A quarter cycle a frame, so one frame leaves the phase at a quarter cycle, the sine's peak; a
    // frozen phase reads 1 from then on, and one that ran on would read 0, -1, 0, 1.
    for frequency in [-100.0, f64::NAN, f64::INFINITY] {
        let mut r = ring(w, 12_000.0);
        let _ = render(w, w, &[1.0f64; 1], 1, |_, b| r.still(b).unwrap());
        r.retarget(&RingModulatorControls {
            frequency: Hz::new(frequency),
        });
        let y = render(w, w, &[1.0f64; 8], 8, |_, b| r.still(b).unwrap());
        assert!(
            y.iter().all(|&y| (y - 1.0).abs() < 1e-12),
            "{frequency}: {y:?}"
        );
    }
    let x = [1.0f64; 8];
    let run = |f: f64| {
        let mut r = ring(w, f);
        render(w, w, &x, 8, |_, b| r.still(b).unwrap())
    };
    assert_eq!(run(30_000.0), run(24_000.0));
}

#[test]
fn restart_puts_the_carrier_back_at_phase_zero() {
    let mut r = ring(ChannelCount::MONO, 440.0);
    let first = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 100],
        100,
        |_, b| r.still(b).unwrap(),
    );
    r.restart();
    assert_eq!(
        render(
            ChannelCount::MONO,
            ChannelCount::MONO,
            &[1.0f64; 100],
            100,
            |_, b| r.still(b).unwrap()
        ),
        first
    );
}

/// A restart after a retarget is a fresh modulator at the new frequency.
#[test]
fn restart_after_a_retarget_is_fresh_at_the_new_frequency() {
    let w = ChannelCount::MONO;
    let mut r = ring(w, 440.0);
    r.retarget(&RingModulatorControls {
        frequency: Hz::new(1_234.0),
    });
    let _ = render(w, w, &[1.0f64; 77], 77, |_, b| r.still(b).unwrap());
    r.restart();
    let mut fresh = ring(w, 1_234.0);
    let again = render(w, w, &[1.0f64; 100], 100, |_, b| r.still(b).unwrap());
    let want = render(w, w, &[1.0f64; 100], 100, |_, b| fresh.still(b).unwrap());
    assert_eq!(again, want);
}

#[test]
fn a_nan_does_not_latch() {
    let mut x = vec![1.0f64; 100];
    x[10] = f64::NAN;
    let mut r = ring(ChannelCount::MONO, 440.0);
    let y = render(ChannelCount::MONO, ChannelCount::MONO, &x, 100, |_, b| {
        r.still(b).unwrap()
    });
    assert!(y[10].is_nan());
    assert!(y.iter().enumerate().all(|(n, y)| n == 10 || y.is_finite()));
}

#[test]
fn a_block_of_another_width_is_refused() {
    let mut r = ring(ChannelCount::STEREO, 440.0);
    let input = [1.0f32; 8];
    let mut output = [7.0f32; 8];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    assert!(r.still(&mut block).is_err());
    assert_eq!(output, [7.0; 8]);
}

#[test]
fn it_has_no_latency_and_no_tail() {
    let r = ring(ChannelCount::MONO, 440.0);
    assert_eq!(
        (r.latency(), r.tail(TAIL_FLOOR), r.tail(Db::new(-120.0))),
        (Latency::ZERO, Tail::None, Tail::None)
    );
}

/// `advance(n)` leaves the carrier where `n` frames of processing would, bit for bit, whatever the
/// input of those frames: `advance(n)` then a block renders the same bits as a block of `n` frames
/// then the block, at every `n`, after a retarget, and on every channel.
#[test]
fn advance_is_the_frames_it_stands_for() {
    let heard = noise(100, 1);
    let next = noise(2_000, 2);
    for n in [0usize, 1, 97, 1_000, 48_000, 1_000_003] {
        let fresh_ring = || {
            let mut r = ring(ChannelCount::MONO, 440.0);
            r.retarget(&RingModulatorControls {
                frequency: Hz::new(1_234.5),
            });
            r
        };
        let play = |r: &mut RingModulator, x: &[f64]| {
            render(
                ChannelCount::MONO,
                ChannelCount::MONO,
                x,
                x.len().max(1),
                |_, b| r.still(b).unwrap(),
            )
        };
        let mut skipped = fresh_ring();
        play(&mut skipped, &heard);
        skipped.advance(Samples::new(n));
        let got = play(&mut skipped, &next);

        let mut run = fresh_ring();
        play(&mut run, &heard);
        play(&mut run, &vec![1.0; n]);
        let want = play(&mut run, &next);

        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "advance({n})"
        );
    }
}

/// One call with `frequency` as the offsets, on a mono block of ones: the output is the carrier.
fn carrier(r: &mut RingModulator, law: Offset, frequency: &[f64]) -> Vec<f64> {
    let w = ChannelCount::MONO;
    let ones = vec![1.0; frequency.len()];
    render(w, w, &ones, frequency.len(), |_, b| {
        let frequency = Modulation {
            law,
            frames: frequency,
        };
        r.process(RingModulatorSignals { frequency }, b).unwrap();
    })
}

/// `sin(2 pi p)` at the phase `p` of each frame: the sum of the steps of the frames before it, for
/// the frequency in hertz of each frame.
fn sine_of(hertz: impl IntoIterator<Item = f64>) -> Vec<f64> {
    let mut phase = 0.0f64;
    hertz
        .into_iter()
        .map(|f| {
            let y = (TAU * phase).sin();
            phase = (phase + f / RATE.get()).fract();
            y
        })
        .collect()
}

fn assert_close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (n, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() < 1e-9, "frame {n}: {a} for {b}");
    }
}

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|x| x.to_bits()).collect()
}

/// A moving offset in octaves.
fn moving(frames: usize) -> Vec<f64> {
    (0..frames).map(|n| (n as f64 * 0.013).sin()).collect()
}

/// A step of an octave at frame 100: the carrier runs at 1 kHz up to there and at 2 kHz from there,
/// its phase `100 / 48` cycles at the step, with no jump.
#[test]
fn a_step_of_the_frequency_offset_bends_the_phase_at_its_frame() {
    let offsets: Vec<f64> = (0..300).map(|n| f64::from(u8::from(n >= 100))).collect();
    let y = carrier(
        &mut ring(ChannelCount::MONO, 1_000.0),
        Offset::Octaves,
        &offsets,
    );
    let want: Vec<f64> = (0..300)
        .map(|n| {
            let cycles = if n <= 100 {
                n as f64 / 48.0
            } else {
                100.0 / 48.0 + (n - 100) as f64 / 24.0
            };
            (TAU * cycles).sin()
        })
        .collect();
    assert_close(&y, &want);
}

/// Each frame's frequency is the control moved by that frame's offset, by the law: in octaves, and
/// in hertz.
#[test]
fn every_frame_of_the_offset_follows_its_law() {
    let octaves = moving(700);
    let y = carrier(
        &mut ring(ChannelCount::MONO, 900.0),
        Offset::Octaves,
        &octaves,
    );
    assert_close(&y, &sine_of(octaves.iter().map(|o| 900.0 * o.exp2())));
    let hertz: Vec<f64> = octaves.iter().map(|o| 500.0 * o).collect();
    let y = carrier(&mut ring(ChannelCount::MONO, 900.0), Offset::Linear, &hertz);
    assert_close(&y, &sine_of(hertz.iter().map(|o| 900.0 + o)));
}

#[test]
fn a_frame_that_is_not_finite_is_the_control() {
    let offsets = [
        1.0,
        f64::NAN,
        f64::INFINITY,
        1.0,
        f64::NEG_INFINITY,
        1.0,
        0.0,
    ];
    let y = carrier(
        &mut ring(ChannelCount::MONO, 3_000.0),
        Offset::Octaves,
        &offsets,
    );
    let hertz = [6e3, 3e3, 3e3, 6e3, 3e3, 6e3, 3e3];
    assert_close(&y, &sine_of(hertz));
}

/// A sum below 0 Hz stops the phase and one above half the sample rate runs at half of it.
#[test]
fn the_sum_is_clamped_at_both_ends() {
    // The first frame leaves the phase at an eighth of a cycle.
    let run = |then: f64| {
        let mut offsets = [then; 9];
        offsets[0] = 0.0;
        carrier(
            &mut ring(ChannelCount::MONO, 6_000.0),
            Offset::Linear,
            &offsets,
        )
    };
    let below = run(-10_000.0);
    assert_close(&below, &sine_of([6e3, 0., 0., 0., 0., 0., 0., 0., 0.]));
    let above = run(24_000.0);
    assert_close(
        &above,
        &sine_of([6e3, 24e3, 24e3, 24e3, 24e3, 24e3, 24e3, 24e3, 24e3]),
    );
}

#[test]
fn a_signal_shorter_than_the_block_is_refused_and_nothing_runs() {
    let mut r = ring(ChannelCount::MONO, 1_000.0);
    let mut fresh = r.clone();
    let input = [1.0f64; 8];
    let mut output = [7.0f64; 8];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    for short in [[0.0; 7], [0.5; 7]] {
        let frequency = Modulation {
            law: Offset::Octaves,
            frames: &short,
        };
        assert_eq!(
            r.process(RingModulatorSignals { frequency }, &mut block),
            Err(BlockMismatch::Frames {
                expected: Samples::new(8),
                found: Samples::new(7),
            })
        );
    }
    assert_eq!(output, [7.0; 8]);
    assert_eq!(
        carrier(&mut r, Offset::Octaves, &[0.0; 8]),
        carrier(&mut fresh, Offset::Octaves, &[0.0; 8])
    );
}

#[test]
fn any_cut_of_a_moving_offset_renders_the_same_bits_and_the_channels_agree() {
    let w = ChannelCount::STEREO;
    let one = sine(1_536, 800.0);
    let x: Vec<f64> = one.iter().chain(&one).copied().collect();
    let offsets = moving(1_536);
    let run = |cut: usize| {
        let mut r = ring(w, 1_700.0);
        render(w, w, &x, cut, |frames, b| {
            let frequency = Modulation {
                law: Offset::Octaves,
                frames: &offsets[frames],
            };
            r.process(RingModulatorSignals { frequency }, b).unwrap();
        })
    };
    let whole = run(1_536);
    assert_eq!(channel(&whole, w, 0), channel(&whole, w, 1));
    let mono = carrier(
        &mut ring(ChannelCount::MONO, 1_700.0),
        Offset::Octaves,
        &offsets,
    );
    let want: Vec<f64> = mono.iter().zip(&one).map(|(c, x)| c * x).collect();
    assert_close(channel(&whole, w, 1), &want);
    for cut in [1, 17, 64, 512] {
        assert_eq!(bits(&run(cut)), bits(&whole), "cut {cut}");
    }
}

/// A NaN frame moves nothing and takes the call to the loop that reads the signal: its bits are
/// those of the loop that reads none.
#[test]
fn the_loop_with_a_signal_and_the_loop_without_give_the_same_bits() {
    let zeros = [0.0; 500];
    let mut nans = zeros;
    nans[499] = f64::NAN;
    let mut a = ring(ChannelCount::MONO, 1_234.5);
    let mut b = a.clone();
    for _ in 0..3 {
        assert_eq!(
            bits(&carrier(&mut a, Offset::Octaves, &zeros)),
            bits(&carrier(&mut b, Offset::Octaves, &nans))
        );
    }
}

/// After a call with offsets the carrier runs on at the control's frequency, with a signal of zeros
/// and through [`RingModulator::advance`].
#[test]
fn after_a_moving_offset_the_carrier_is_at_the_control_again() {
    let mut offsets = moving(100);
    offsets.resize(300, 0.0);
    let whole = carrier(
        &mut ring(ChannelCount::MONO, 1_000.0),
        Offset::Octaves,
        &offsets,
    );
    let mut r = ring(ChannelCount::MONO, 1_000.0);
    let _ = carrier(&mut r, Offset::Octaves, &offsets[..100]);
    let mut skipped = r.clone();
    assert_eq!(
        bits(&carrier(&mut r, Offset::Octaves, &offsets[100..])),
        bits(&whole[100..])
    );
    skipped.advance(Samples::new(150));
    assert_eq!(
        bits(&carrier(&mut skipped, Offset::Octaves, &offsets[250..])),
        bits(&whole[250..])
    );
}
