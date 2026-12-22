use super::*;
use std::f64::consts::PI;
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{assert_close, assert_tail_covers_worst_input, noise, scaled_noise};
use tutti_dsp_interpolation::Offset;
use tutti_units::{Db, Hz, Q, SampleRate};

use crate::{MAX_Q, MIN_CUTOFF, MIN_Q, Section, Svf, SvfShape, cutoff_range};

const RATE: SampleRate = SampleRate::HZ_48000;
const RAMP: Samples = Samples::new(16);
const S: usize = 8;

fn controls(shape: SvfShape, cutoff: f64, q: f64) -> SvfControls {
    SvfControls {
        shape,
        cutoff: Hz::new(cutoff),
        q: Q::new(q).unwrap(),
    }
}

fn lowpass(cutoff: f64) -> SvfControls {
    controls(SvfShape::LowPass, cutoff, 2.0)
}

fn shapes() -> [SvfShape; 9] {
    let gain = Db::new(9.0);
    [
        SvfShape::LowPass,
        SvfShape::HighPass,
        SvfShape::BandPass,
        SvfShape::BandPassConstantSkirtGain,
        SvfShape::Notch,
        SvfShape::AllPass,
        SvfShape::Peaking { gain },
        SvfShape::LowShelf { gain },
        SvfShape::HighShelf { gain },
    ]
}

fn runner<F: Float>(width: u16, initial: SvfControls) -> ModulatedSvf<F> {
    ModulatedSvf::new(ChannelCount::from_count(width), initial, RATE, RAMP)
}

/// Renders the mono frames of `x` in calls of at most `block` frames, the offsets of each call cut
/// from `cutoff` (in octaves) and `q` (added).
fn render_into<F: Float>(
    filter: &mut ModulatedSvf<F>,
    x: &[F],
    cutoff: &[F],
    q: &[F],
    block: usize,
    out: &mut Vec<F>,
) {
    for ((x, cutoff), q) in x
        .chunks(block)
        .zip(cutoff.chunks(block))
        .zip(q.chunks(block))
    {
        let mut y = vec![F::ZERO; x.len()];
        let signals = ModulatedSvfSignals {
            cutoff: Modulation {
                law: Offset::Octaves,
                frames: cutoff,
            },
            q: Modulation {
                law: Offset::Linear,
                frames: q,
            },
        };
        let mut io = Block::new(Planes::mono(x), PlanesMut::mono(&mut y)).unwrap();
        filter.process(signals, &mut io).unwrap();
        out.extend(y);
    }
}

fn render(filter: &mut ModulatedSvf<f64>, x: &[f64], cutoff: &[f64], q: &[f64]) -> Vec<f64> {
    let mut out = Vec::new();
    render_into(filter, x, cutoff, q, x.len().max(1), &mut out);
    out
}

fn zeros(n: usize) -> Vec<f64> {
    vec![0.0; n]
}

/// The output of a `Filter` over the design of `initial` with no retarget.
fn fixed(initial: SvfControls, x: &[f64]) -> Vec<f64> {
    let section = SvfCoefficients::from(initial.design::<f64>(RATE));
    crate::testing::run(&section, x)
}

/// Offsets that move nothing give the bits of a `Filter` retargeted at the same frames, at every
/// block size: signals of zeros of either sign, and frames that are not finite or overflow, which
/// run the per-frame path.
#[test]
fn offsets_that_move_nothing_are_the_filter() {
    let changes: [(usize, SvfControls); 4] = [
        (64, lowpass(4_000.0)),
        // Seven frames into the ramp of the one before.
        (
            71,
            controls(SvfShape::HighShelf { gain: Db::new(6.0) }, 900.0, 0.7),
        ),
        (
            200,
            controls(
                SvfShape::Peaking {
                    gain: Db::new(-12.0),
                },
                2_000.0,
                5.0,
            ),
        ),
        (333, controls(SvfShape::Notch, 300.0, 1.0)),
    ];
    let x: Vec<f32> = scaled_noise(512, 3, 1.0);
    let initial = lowpass(500.0);
    let mut want = vec![0.0f32; 512];
    {
        let mut filter = Filter::new(
            ChannelCount::MONO,
            SvfCoefficients::from(initial.design::<f32>(RATE)),
            RAMP,
        );
        let mut start = 0;
        for (end, next) in changes
            .iter()
            .map(|&(at, c)| (at, Some(c)))
            .chain([(512, None)])
        {
            let mut io = Block::new(
                Planes::mono(&x[start..end]),
                PlanesMut::mono(&mut want[start..end]),
            )
            .unwrap();
            filter.process(&mut io).unwrap();
            if let Some(next) = next {
                filter.retarget(SvfCoefficients::from(next.design::<f32>(RATE)));
            }
            start = end;
        }
    }
    for odd in [0.0f32, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for block in [1, 17, 64, 512] {
            let mut filter = runner::<f32>(1, initial);
            let cutoff = vec![odd; 512];
            let q = vec![odd; 512];
            let mut got = Vec::new();
            let mut start = 0;
            for (end, next) in changes
                .iter()
                .map(|&(at, c)| (at, Some(c)))
                .chain([(512, None)])
            {
                render_into(
                    &mut filter,
                    &x[start..end],
                    &cutoff[start..end],
                    &q[start..end],
                    block,
                    &mut got,
                );
                if let Some(next) = next {
                    filter.retarget(next);
                }
                start = end;
            }
            assert_eq!(got, want, "offset {odd}, blocks of {block}");
        }
    }
    // An offset in octaves whose result overflows leaves the value, as one that is not finite does.
    let x = noise(64, 4);
    let got = render(&mut runner(1, initial), &x, &vec![5_000.0; 64], &zeros(64));
    assert_eq!(got, fixed(initial, &x));
}

/// Offsets between the frames a stride reads move nothing, through the per-frame path and across a
/// ramp.
#[test]
fn only_the_first_frame_of_a_stride_is_read() {
    let x = noise(160, 5);
    let cutoff: Vec<f64> = (0..160)
        .map(|i| if i % S == 0 { 0.0 } else { 3.0 })
        .collect();
    let mut a = runner(1, lowpass(500.0));
    let mut b = runner(1, lowpass(500.0));
    a.retarget(lowpass(3_000.0));
    b.retarget(lowpass(3_000.0));
    let got = render(&mut a, &x, &cutoff, &cutoff);
    let want = render(&mut b, &x, &zeros(160), &zeros(160));
    assert_eq!(got, want);
}

/// A lowpass written out from the trapezoidal equations (`a1 = 1 / (1 + g (g + k))`), the gain of
/// each frame `tan(pi f / rate)` at the cutoff of the first frame of its stride.
///
/// The runner's recurrence is the same filter in the form that stores `1 - a1`, so the two round
/// differently: 1e-12 of a signal within +-4.
#[test]
fn a_cutoff_offset_tunes_the_filter_stride_by_stride() {
    let n = 1_024;
    let x = noise(n, 6);
    let offset: Vec<f64> = (0..n).map(|i| 2.0 * (i as f64 * 0.031).sin()).collect();
    let got = render(&mut runner(1, lowpass(1_000.0)), &x, &offset, &zeros(n));
    let (mut ic1, mut ic2) = (0.0f64, 0.0f64);
    let want: Vec<f64> = (0..n)
        .map(|i| {
            let cutoff = 1_000.0 * 2f64.powf(offset[i - i % S]);
            let g = (PI * cutoff / 48_000.0).tan();
            let k = 0.5;
            let a1 = 1.0 / (1.0 + g * (g + k));
            let (a2, a3) = (g * a1, g * g * a1);
            let v3 = x[i] - ic2;
            let v1 = a1 * ic1 + a2 * v3;
            let v2 = ic2 + a2 * ic1 + a3 * v3;
            (ic1, ic2) = (2.0 * v1 - ic1, 2.0 * v2 - ic2);
            v2
        })
        .collect();
    assert_close(&got, &want, 1e-12);
}

/// A step of the offset changes the response from the first stride at or after its frame, and no
/// frame before it.
#[test]
fn a_step_of_the_offset_takes_effect_at_the_next_stride() {
    let x = noise(160, 7);
    let base = fixed(lowpass(500.0), &x);
    for (step, from) in [(96, 96), (97, 104), (103, 104)] {
        let offset: Vec<f64> = (0..160).map(|i| if i < step { 0.0 } else { 2.0 }).collect();
        let got = render(&mut runner(1, lowpass(500.0)), &x, &offset, &zeros(160));
        assert_eq!(&got[..from], &base[..from], "step at {step}");
        assert_ne!(got[from], base[from], "step at {step}");
    }
}

/// A constant offset is the design at the moved values, for every shape: the gain is kept.
#[test]
fn a_constant_offset_is_the_design_at_the_moved_values() {
    let x = noise(128, 8);
    for shape in shapes() {
        let got = render(
            &mut runner(1, controls(shape, 500.0, 2.0)),
            &x,
            &vec![1.0; 128],
            &vec![1.5; 128],
        );
        assert_eq!(got, fixed(controls(shape, 1_000.0, 3.5), &x), "{shape:?}");
    }
}

/// The sum of a control and its offset is kept in the range of the clamped designs.
#[test]
fn a_moved_value_is_clamped_into_the_design_range() {
    let x = noise(128, 9);
    let top = cutoff_range(RATE).end().get();
    for (octaves, add, cutoff, q) in [
        (20.0, 0.0, top, 2.0),
        (-20.0, 0.0, MIN_CUTOFF.get(), 2.0),
        (0.0, 1e9, 500.0, MAX_Q.get()),
        (0.0, -1e9, 500.0, MIN_Q.get()),
    ] {
        let got = render(
            &mut runner(1, lowpass(500.0)),
            &x,
            &vec![octaves; 128],
            &vec![add; 128],
        );
        assert_eq!(
            got,
            fixed(controls(SvfShape::LowPass, cutoff, q), &x),
            "{octaves} octaves, Q {add}"
        );
    }
}

/// While a control ramps, a modulated frame is designed at every frame from the values as they
/// ramp, the offset added after.
#[test]
fn a_control_ramps_under_modulation_frame_by_frame() {
    let gain = |db: f64| SvfShape::Peaking { gain: Db::new(db) };
    let (from, to) = (
        controls(gain(0.0), 500.0, 2.0),
        controls(gain(12.0), 2_000.0, 4.0),
    );
    let x = noise(64, 10);
    let mut filter = runner(1, from);
    let mut got = render(&mut filter, &x[..5], &[1.0; 5], &zeros(5));
    filter.retarget(to);
    got.extend(render(&mut filter, &x[5..], &vec![1.0; 59], &zeros(59)));

    let a = 10f64.powf(12.0 / 40.0);
    let mut state = SvfState::default();
    let want: Vec<f64> = (0..64)
        .map(|i| {
            // The steps taken of the 16: the first frame after the retarget is step 1.
            let t = ((i + 1usize).saturating_sub(5) as f64 / 16.0).min(1.0);
            let lerp = |a: f64, b: f64| a + (b - a) * t;
            let g = (PI * 2.0 * lerp(500.0, 2_000.0) / 48_000.0).tan();
            let k = 1.0 / (lerp(2.0, 4.0) * lerp(1.0, a));
            let parts = crate::SvfParts {
                g,
                k,
                m0: 1.0,
                m1: k * lerp(0.0, a * a - 1.0),
                m2: 0.0,
            };
            SvfCoefficients::from(Svf::<f64>::from_parts(parts).unwrap()).tick(&mut state, x[i])
        })
        .collect();
    // The ramps round each blend of their own way.
    assert_close(&got, &want, 1e-11);
}

/// The output does not depend on where the stream is cut, with offsets that vary, stop and start,
/// and retargets mid-stride.
#[test]
fn a_cut_of_the_stream_changes_no_bit() {
    let n = 600;
    let x = noise(n, 11);
    let cutoff: Vec<f64> = (0..n)
        .map(|i| {
            if (200..300).contains(&i) {
                0.0
            } else {
                (i as f64 * 0.07).sin()
            }
        })
        .collect();
    let q: Vec<f64> = (0..n)
        .map(|i| {
            if (203..420).contains(&i) {
                0.0
            } else {
                i as f64 * 0.01
            }
        })
        .collect();
    let changes = [
        (100, lowpass(3_000.0)),
        (203, lowpass(200.0)),
        (421, lowpass(900.0)),
    ];
    let run = |block: usize| {
        let mut filter = runner(1, lowpass(500.0));
        let mut out = Vec::new();
        let mut start = 0;
        for (end, next) in changes
            .iter()
            .map(|&(at, c)| (at, Some(c)))
            .chain([(n, None)])
        {
            render_into(
                &mut filter,
                &x[start..end],
                &cutoff[start..end],
                &q[start..end],
                block,
                &mut out,
            );
            if let Some(next) = next {
                filter.retarget(next);
            }
            start = end;
        }
        out
    };
    let whole = run(n);
    for block in [1, 3, 8, 17, 64] {
        assert_eq!(run(block), whole, "blocks of {block}");
    }
}

/// Every channel runs the same designs with a state of its own.
#[test]
fn each_channel_is_the_mono_filter() {
    let n = 200;
    let x: Vec<f64> = [noise(n, 12), noise(n, 13)].concat();
    let offset: Vec<f64> = (0..n).map(|i| (i as f64 * 0.05).sin()).collect();
    let mut y = vec![0.0; 2 * n];
    let signal = |law| Modulation {
        law,
        frames: &offset[..],
    };
    let mut io = Block::new(
        Planes::new(&x, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(&mut y, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    runner::<f64>(2, lowpass(700.0))
        .process(
            ModulatedSvfSignals {
                cutoff: signal(Offset::Octaves),
                q: signal(Offset::Linear),
            },
            &mut io,
        )
        .unwrap();
    for c in 0..2 {
        let want = render(
            &mut runner(1, lowpass(700.0)),
            &x[c * n..][..n],
            &offset,
            &offset,
        );
        assert_eq!(&y[c * n..][..n], &want[..], "channel {c}");
    }
}

/// Advancing is running that many frames of silence with no offsets, from a clear state: with the
/// ramps and the stride where the modulated call before left them.
#[test]
fn advance_is_running_silence() {
    let x = noise(64, 14);
    let offset: Vec<f64> = (0..64).map(|i| (i as f64 * 0.3).sin()).collect();
    for before in [3, 8, 13] {
        for skipped in [1, 3, 4, 7, 40] {
            let start = || {
                let mut filter = runner(1, lowpass(500.0));
                render(&mut filter, &x[..before], &offset[..before], &zeros(before));
                filter.retarget(lowpass(4_000.0));
                filter.reset();
                filter
            };
            let (mut ran, mut advanced) = (start(), start());
            let silence = render(&mut ran, &zeros(skipped), &zeros(skipped), &zeros(skipped));
            assert!(silence.iter().all(|&y| y == 0.0));
            advanced.advance(Samples::new(skipped));
            assert_eq!(
                render(&mut advanced, &x, &offset, &zeros(64)),
                render(&mut ran, &x, &offset, &zeros(64)),
                "{before} frames, then {skipped} skipped"
            );
        }
    }
}

/// A NaN in the input reaches the state, and the next block starts from zero.
#[test]
fn a_nan_input_resets_the_state_after_its_block() {
    let x = noise(64, 15);
    let offset = vec![1.0; 64];
    let mut filter = runner(1, lowpass(500.0));
    let mut bad = x.clone();
    bad[10] = f64::NAN;
    assert!(render(&mut filter, &bad, &offset, &zeros(64))[63].is_nan());
    assert!(filter.is_at_rest());
    assert_eq!(
        render(&mut filter, &x, &offset, &zeros(64)),
        fixed(lowpass(1_000.0), &x)
    );
}

/// At rest is a state of exactly 0: not a ring that is small, and after it every output is 0.
#[test]
fn at_rest_is_a_state_of_exactly_zero() {
    let offset = [1.0];
    let mut filter = runner(1, lowpass(500.0));
    assert!(filter.is_at_rest());
    render(&mut filter, &[1.0], &offset, &[0.0]);
    let mut frames = 0;
    let mut last = 0.0;
    while !filter.is_at_rest() {
        last = render(&mut filter, &[0.0], &offset, &[0.0])[0];
        frames += 1;
        assert!(frames < 1_000_000);
    }
    // The ring was still going far under anything heard when it ended.
    assert!(last != 0.0 && last.abs() < 1e-100, "{last:e}");
    let after = render(&mut filter, &zeros(64), &vec![-3.0; 64], &zeros(64));
    assert!(after.iter().all(|&y| y == 0.0));
}

/// No tail while a ramp is in flight or after a call with an offset; the figure of the design aimed
/// at otherwise.
#[test]
fn the_tail_is_unknown_while_the_filter_moves() {
    let floor = Db::new(-120.0);
    let proven = |c: SvfControls| SvfCoefficients::from(c.design::<f64>(RATE)).tail(floor);
    let mut filter = runner(1, lowpass(500.0));
    assert_eq!(filter.tail(floor), proven(lowpass(500.0)));

    filter.retarget(lowpass(100.0));
    assert_eq!(filter.tail(floor), Tail::Unknown);
    render(&mut filter, &zeros(16), &zeros(16), &zeros(16));
    assert_eq!(filter.tail(floor), proven(lowpass(100.0)));

    for (cutoff, q) in [(1.0, 0.0), (0.0, 1.0)] {
        render(&mut filter, &zeros(16), &[cutoff; 16], &[q; 16]);
        assert_eq!(filter.tail(floor), Tail::Unknown, "{cutoff} {q}");
        render(&mut filter, &zeros(16), &zeros(16), &zeros(16));
        assert_eq!(filter.tail(floor), proven(lowpass(100.0)));
    }

    // A call of no offsets that ends a stride begun with one ran its design.
    render(&mut filter, &zeros(3), &[1.0; 3], &zeros(3));
    render(&mut filter, &zeros(1), &[0.0], &[0.0]);
    assert_eq!(filter.tail(floor), Tail::Unknown);

    // A skip is frames of no offsets.
    render(&mut filter, &zeros(16), &[1.0; 16], &zeros(16));
    filter.advance(Samples::new(64));
    assert_eq!(filter.tail(floor), proven(lowpass(100.0)));
}

/// The tail stated after a modulated and retargeted run has arrived covers the worst input.
#[test]
fn the_tail_after_arrival_covers_the_worst_input() {
    let cases = [
        controls(SvfShape::LowPass, 200.0, 20.0),
        controls(SvfShape::HighPass, 1_000.0, 8.0),
        controls(
            SvfShape::Peaking {
                gain: Db::new(24.0),
            },
            500.0,
            4.0,
        ),
        controls(
            SvfShape::LowShelf {
                gain: Db::new(-18.0),
            },
            300.0,
            0.7,
        ),
    ];
    for to in cases {
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let arrived = || {
                let mut filter = runner(1, lowpass(5_000.0));
                filter.retarget(to);
                render(&mut filter, &noise(64, 16), &[2.0; 64], &[1.0; 64]);
                render(&mut filter, &zeros(8), &zeros(8), &zeros(8));
                filter.reset();
                filter
            };
            let Tail::Finite(tail) = arrived().tail(floor) else {
                panic!("{to:?} has a finite tail");
            };
            let length = 2 * tail.get() + 64;
            let mut impulse = zeros(length + tail.get());
            impulse[0] = 1.0;
            let response = render(
                &mut arrived(),
                &impulse,
                &zeros(impulse.len()),
                &zeros(impulse.len()),
            );
            assert_tail_covers_worst_input(
                &format!("{to:?} to {floor:?}"),
                &[&response],
                tail.get(),
                floor,
                length,
                |x| vec![render(&mut arrived(), x, &zeros(x.len()), &zeros(x.len()))],
            );
        }
    }
}

/// A signal shorter than the block is refused: nothing is rendered and nothing moves.
#[test]
fn a_short_signal_is_refused() {
    let x = noise(32, 17);
    let (long, short) = (zeros(32), vec![1.0; 31]);
    let mut filter = runner(1, lowpass(500.0));
    filter.retarget(lowpass(2_000.0));
    for (cutoff, q) in [(&short, &long), (&long, &short)] {
        let mut y = vec![7.0; 32];
        let mut io = Block::new(Planes::mono(&x[..]), PlanesMut::mono(&mut y)).unwrap();
        let signals = ModulatedSvfSignals {
            cutoff: Modulation {
                law: Offset::Octaves,
                frames: cutoff,
            },
            q: Modulation {
                law: Offset::Linear,
                frames: q,
            },
        };
        assert_eq!(
            filter.process(signals, &mut io),
            Err(BlockMismatch::Frames {
                expected: Samples::new(32),
                found: Samples::new(31),
            })
        );
        assert!(y.iter().all(|&y| y == 7.0));
    }
    let mut fresh = runner(1, lowpass(500.0));
    fresh.retarget(lowpass(2_000.0));
    assert_eq!(
        render(&mut filter, &x, &long, &long),
        render(&mut fresh, &x, &long, &long)
    );
}
