use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{
    assert_tail_covers, decay_time, impulse, noise, schroeder_curve, tail_stimuli,
};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::Db;

use super::*;
use crate::lowered::{FLOORS, assert_covers};

const RATE: SampleRate = SampleRate::HZ_44100;

fn controls(room: f64, damp: f64) -> FreeverbControls {
    FreeverbControls {
        room: Mix::clamped(room),
        damp: Mix::clamped(damp),
    }
}

/// `x` through `reverb` in blocks of `block`: `(left, right)`.
fn run<F: Float>(reverb: &mut Freeverb<F>, x: &[F], block: usize) -> (Vec<F>, Vec<F>) {
    let mut out = (vec![F::ZERO; x.len()], vec![F::ZERO; x.len()]);
    let mut at = 0;
    while at < x.len() {
        let end = (at + block).min(x.len());
        let mut planes = vec![F::ZERO; 2 * (end - at)];
        let mut b = Block::new(
            Planes::mono(&x[at..end]),
            PlanesMut::new(&mut planes, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
        reverb.process(&mut b).unwrap();
        let n = end - at;
        out.0[at..end].copy_from_slice(&planes[..n]);
        out.1[at..end].copy_from_slice(&planes[n..]);
        at = end;
    }
    out
}

fn at_target<F: Float>(rate: SampleRate, c: &FreeverbControls) -> Freeverb<F> {
    let mut reverb = Freeverb::new(rate);
    reverb.retarget(c);
    reverb.jump_to_target();
    reverb
}

/// Freeverb's structure written out from its definition, in plain arrays: eight damped combs summed
/// and four all-passes, on one channel, in `f64`.
fn reference(x: &[f64], combs: &[usize], all_passes: &[usize], g: f64, d: f64) -> Vec<f64> {
    let mut sum = vec![0.0; x.len()];
    for &l in combs {
        let (mut v, mut s) = (vec![0.0; x.len()], 0.0);
        for n in 0..x.len() {
            let y = if n >= l { v[n - l] } else { 0.0 };
            s = (1.0 - d) * y + d * s;
            v[n] = x[n] * Freeverb::<f64>::FIXED_GAIN.get() + g * s;
            sum[n] += y;
        }
    }
    for &l in all_passes {
        let mut buffer = vec![0.0; sum.len()];
        for n in 0..sum.len() {
            let old = if n >= l { buffer[n - l] } else { 0.0 };
            buffer[n] = sum[n] + 0.5 * old;
            sum[n] = old - sum[n];
        }
    }
    sum
}

/// The reverb is the structure of its definition with Freeverb's tunings (combs 1116 ... 1617 and
/// all-passes 556, 441, 341, 225 at 44.1 kHz; the right channel's 23 frames longer; at another rate
/// each is `round(rate / 44100 * tuning)`), the room's loop gain `0.84` and damping `0.2`: the whole
/// response to noise agrees with the plain recurrences to rounding, left and right, at 44.1 kHz and
/// at 48 kHz.
#[test]
fn the_reverb_is_freeverbs_structure_with_its_tunings() {
    let gm = FreeverbControls::DEFAULT;
    assert_eq!((gm.feedback().get(), gm.damping().get()), (0.84, 0.2));
    let x = noise(6_000, 5);
    for hz in [44_100.0, 48_000.0] {
        let rate = SampleRate::new(hz).unwrap();
        let scale = |t: usize| (hz / 44_100.0 * t as f64).round() as usize;
        let mut reverb = at_target::<f64>(rate, &gm);
        let (l, r) = run(&mut reverb, &x, 500);
        for (got, spread) in [(l, 0), (r, STEREO_SPREAD)] {
            let combs: Vec<usize> = COMBS.iter().map(|&t| scale(t + spread)).collect();
            let aps: Vec<usize> = ALL_PASSES.iter().map(|&t| scale(t + spread)).collect();
            let want = reference(&x, &combs, &aps, 0.84, 0.2);
            tutti_dsp_fixtures::assert_close(&got, &want, 1e-11);
        }
    }
}

/// An impulse sounds out of the left at the shortest comb, 1116 frames, as the input scaled by the
/// fixed gain (the all-passes' direct paths are `(-1)^4`), and out of the right 23 frames later,
/// with silence before each. In `f64` the first echoes of the combs at 1116, 1188 and 1277 are
/// exactly `0.015` and nothing sounds between.
#[test]
fn the_right_channel_sounds_23_frames_after_the_left_scaled_by_the_fixed_gain() {
    let mut reverb = at_target::<f64>(RATE, &FreeverbControls::DEFAULT);
    let (l, r) = run(&mut reverb, &impulse(1_300), 64);
    assert!(l[..1116].iter().all(|&s| s == 0.0));
    assert!(r[..1139].iter().all(|&s| s == 0.0));
    for at in [1116, 1188, 1277] {
        assert_eq!(l[at], 0.015, "{at}");
    }
    assert!((1117..1188).chain(1189..1277).all(|n| l[n] == 0.0));
    assert_eq!((r[1139], r[1211]), (0.015, 0.015));
}

/// The decay is the network's: eight combs of different lengths fall at their own rates, so the
/// Schroeder curve of the impulse response is the sum of the eight. The network's lines say each loop
/// gain `g`, damping pole `d` and length `L` ([`Freeverb::network`]); the echo `k` of a comb, at
/// `k L`, has been through `k - 1` passes of `g (1 - d) / (1 - d z^-1)` and has the energy
/// `g^(2 (k - 1))` times the mean of `|(1 - d) / (1 - d e^-jw)|^(2 (k - 1))` over the spectrum. The
/// energy left after frame `n` is the sum of the echoes from `n` on, and the slope of the rendered
/// curve between 45 and 65 dB down is the sum's within 3%, with and without damping.
#[test]
fn the_measured_decay_is_the_networks() {
    for (room, damp) in [(0.5, 0.0), (0.9, 0.0), (0.5, 0.5), (0.9, 1.0)] {
        let c = controls(room, damp);
        let mut reverb = at_target::<f64>(RATE, &c);
        let network = reverb.network();
        let [dc, _] = network.rt60().map(Option::unwrap);
        let len = (dc.get() * 3.0 * RATE.get()) as usize;
        let Stage::Fdn(fdn) = &network.stages[0] else {
            panic!("the combs")
        };
        // Each line's echo energies, echo 1 first, until they are 130 dB down; echo `k` spreads
        // evenly over the `L` frames that end at `k L`, as the all-passes smear it.
        let tables: Vec<(usize, Vec<f64>)> = fdn
            .lines
            .iter()
            .map(|l| {
                let (g, d) = (l.absorption.gain().get(), l.absorption.pole().get());
                let energy = |k: i32| -> f64 {
                    let spectrum = (0..512)
                        .map(|i| {
                            let w = core::f64::consts::PI * (f64::from(i) + 0.5) / 512.0;
                            ((1.0 - d) * (1.0 - d) / (1.0 - 2.0 * d * w.cos() + d * d)).powi(k - 1)
                        })
                        .sum::<f64>()
                        / 512.0;
                    g.powi(2 * (k - 1)) * spectrum
                };
                let mut suffix = vec![0.0; 2_002];
                for k in (1..=2_000).rev() {
                    suffix[k as usize - 1] = suffix[k as usize] + energy(k);
                }
                (l.length.get(), suffix)
            })
            .collect();
        // The energy left after frame `n`: the rest of the echo `n` is inside and all the later ones.
        let energy = |n: usize| -> f64 {
            tables
                .iter()
                .map(|(length, suffix)| {
                    let k = n / length; // the echo `k + 1` is the one `n` is inside
                    let whole = suffix[k + 1];
                    let own = suffix[k] - suffix[k + 1];
                    whole + own * ((k + 1) * length - n) as f64 / *length as f64
                })
                .sum()
        };
        let total = energy(0);
        let predicted: Vec<f64> = (0..len)
            .map(|n| 10.0 * (energy(n) / total).log10())
            .collect();
        let (l, _) = run(&mut reverb, &impulse(len), 512);
        let curve = schroeder_curve(&l);
        let (from, to) = (Db::new(-45.0), Db::new(-65.0));
        let measured = decay_time(&curve, RATE, from, to).unwrap();
        let want = decay_time(&predicted, RATE, from, to).unwrap();
        assert!(
            (measured / want - 1.0).abs() < 0.03,
            "room {room}, damping {damp}: measured {measured} s, the network's lines {want} s"
        );
        // The slowest comb is the network's decay, which no sum of combs falls slower than.
        assert!(want <= dc.get() * 1.0001, "{want} against {dc:?}");
    }
}

/// The network says what the reverb is: eight lines through the identity and four all-passes of one
/// half, and a tail of the slowest comb's echo train and the chain's, which the reverb reports once
/// its input gain is counted: the network has none.
#[test]
fn the_reverb_is_an_instance_of_the_network_model() {
    let reverb = at_target::<f32>(RATE, &FreeverbControls::DEFAULT);
    let network = reverb.network();
    let [Stage::Fdn(fdn), Stage::AllPass(chain)] = &network.stages[..] else {
        panic!("a feedback stage and a chain")
    };
    assert_eq!(fdn.matrix, Matrix::Identity);
    let lengths: Vec<usize> = fdn.lines.iter().map(|l| l.length.get()).collect();
    assert_eq!(lengths, [1139, 1211, 1300, 1379, 1445, 1514, 1580, 1640]);
    let chain: Vec<usize> = chain.iter().map(|a| a.delay.get()).collect();
    assert_eq!(chain, [579, 464, 364, 248]);
    let gain = Freeverb::<f32>::FIXED_GAIN.get();
    let at_the_input = Db::new(TAIL_FLOOR.get() - 20.0 * gain.log10());
    assert_eq!(network.tail(at_the_input), reverb.tail(TAIL_FLOOR));
    assert!(!network.is_lossless());
}

/// The tail is the combs' and the chain's, each to its share of the floor. With no damping the combs are
/// exact: the longest comb's first echo is at its length and its echoes past the `n`th sum to
/// `g^n / (1 - g)` of the first, so with the eight combs and the two stages sharing the floor
/// that is `n` lengths and one more less one; each of the chain's all-passes (the Freeverb form: `-1`
/// at once and `g^(k - 1)` at `k D`, an absolute sum of `1 + 1 / (1 - g)` and a remainder of
/// `g^n / (1 - g)`) rings `n` of its delays. Damping adds a bound for the one-pole's smear, so it rings
/// longer, and a larger room rings longer.
#[test]
fn the_tail_is_the_comb_echoes_plus_the_chain() {
    let mut reverb = at_target::<f32>(RATE, &controls(0.5, 0.0));
    let g = 0.84f64;
    let a = ALLPASS_GAIN;
    let all_pass = 1.0 + 1.0 / (1.0 - a);
    let bank = 8.0 / (1.0 - g);
    let tail_at = |floor: f64| -> (usize, usize) {
        let level = floor / (2.0 * all_pass.powi(4) * 8.0);
        let trips = ((level * (1.0 - g)).ln() / g.ln()).ceil() as usize;
        let level = floor / (2.0 * bank * 4.0 * all_pass.powi(3));
        let each = ((level * (1.0 - a)).ln() / a.ln()).ceil() as usize;
        let chain = [579, 464, 364, 248].iter().map(|d| each * d).sum();
        ((trips + 1) * 1_640 - 1, chain)
    };
    // The floor of -60 dB, seen from behind the input gain.
    let (comb, chain) = tail_at(1e-3 / Freeverb::<f32>::FIXED_GAIN.get());
    // The comb's gain is the room's `0.84` rounded to the float's.
    let tail = |reverb: &Freeverb<f32>| reverb.tail(TAIL_FLOOR).samples().unwrap().get();
    assert_eq!(tail(&reverb), comb + chain);
    let tail_with = |room: f64, damp: f64| {
        let r = at_target::<f32>(RATE, &controls(room, damp));
        tail(&r)
    };
    assert!(tail_with(0.9, 0.5) > tail_with(0.5, 0.5) && tail_with(0.5, 0.5) > tail_with(0.1, 0.5));
    assert!(tail_with(0.5, 0.0) < tail_with(0.5, 1.0));
    assert_eq!(
        reverb.tail_ceiling(TAIL_FLOOR),
        Tail::Finite(Samples::new(tail_with(1.0, 1.0)))
    );
    // At 120 dB the shares are a thousandth of those at 60 dB and each train takes more trips.
    let deep = Db::new(-120.0);
    let (deep_comb, deep_chain) = tail_at(1e-6 / Freeverb::<f32>::FIXED_GAIN.get());
    assert_eq!(
        reverb.tail(deep),
        Tail::Finite(Samples::new(deep_comb + deep_chain))
    );
    assert_eq!(reverb.tail_at(&controls(0.5, 0.0), deep), reverb.tail(deep));
    assert!(reverb.tail(deep).samples() > reverb.tail(TAIL_FLOOR).samples());
    // A room that falls is still ringing from the larger one until the ramp lands.
    reverb.retarget(&controls(0.0, 0.0));
    assert_eq!(tail(&reverb), comb + chain);
    reverb.jump_to_target();
    assert!(tail(&reverb) < comb + chain);
}

/// The declared tail covers the ring-out of the worst inputs (an impulse, a full-scale noise burst
/// and a full-scale step, over a loop longer than every comb) at the corners of both controls at
/// 8 kHz and at the middle of both controls at 44.1 and 48 kHz: past it no frame of either channel is above
/// the floor of the input's peak, and the worst input of each channel.
#[test]
fn the_declared_tail_covers_the_ring_out() {
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        let low = SampleRate::new(8_000.0).unwrap();
        let settings = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0), (0.5, 0.5)];
        let runs = settings
            .into_iter()
            .map(|s| (low, s))
            .chain([SampleRate::HZ_48000, SampleRate::HZ_44100].map(|r| (r, (0.5, 0.5))));
        for (rate, (room, damp)) in runs {
            let period = (1640.0f64 * rate.get() / 44_100.0).ceil() as usize;
            let c = controls(room, damp);
            let mut reverb = at_target::<f32>(rate, &c);
            let tail = reverb.tail(floor).samples().unwrap().get();
            for (name, input) in tail_stimuli(4 * period) {
                reverb.reset();
                let mut x = input.clone();
                x.resize(input.len() + tail + 2 * period, 0.0);
                let (l, r) = run(&mut reverb, &x, 480);
                let what = format!("{rate:?} room {room} damping {damp}, {name}");
                assert_tail_covers(&what, &input, tail, floor, &[&l, &r]);
            }
            let mut strike = |x: &[f32]| {
                reverb.reset();
                let (l, r) = run(&mut reverb, x, 480);
                vec![l, r]
            };
            let h = strike(&tutti_dsp_fixtures::impulse::<f32>(2 * tail + 1));
            tutti_dsp_fixtures::assert_tail_covers_worst_input(
                &format!("{rate:?} room {room} damping {damp} {floor:?}"),
                &[&h[0], &h[1]],
                tail,
                floor,
                tail,
                strike,
            );
        }
    }
}

/// A room that moves lands in 20 ms: an impulse rendered while the room moves from its start is the
/// response of the target's room bit for bit, since the first echo comes after the ramp has landed
/// (a comb is 25 ms or longer); one that moves while the first echoes circulate is between those of the
/// two rooms; and a value sent again every block does not stretch the ramp.
#[test]
fn a_moving_room_lands_in_twenty_milliseconds() {
    let (from, to) = (controls(0.1, 0.1), controls(0.9, 0.7));
    let x = impulse(9_000);
    let target = {
        let mut r = at_target::<f32>(RATE, &to);
        run(&mut r, &x, 512)
    };
    let mut moving = at_target::<f32>(RATE, &from);
    moving.retarget(&to);
    assert_eq!(run(&mut moving, &x, 512), target);

    let energy = |y: &[f32]| {
        y[2_300..]
            .iter()
            .map(|&s| f64::from(s).powi(2))
            .sum::<f64>()
    };
    let early = {
        let mut r = at_target::<f32>(RATE, &from);
        run(&mut r, &x, 512)
    };
    let mut mid = at_target::<f32>(RATE, &from);
    let mut y = run(&mut mid, &x[..300], 300).0;
    mid.retarget(&to);
    y.extend(run(&mut mid, &x[300..], 512).0);
    assert!(
        energy(&y) > energy(&early.0).min(energy(&target.0))
            && energy(&y) < energy(&early.0).max(energy(&target.0)),
        "{} not between {} and {}",
        energy(&y),
        energy(&early.0),
        energy(&target.0)
    );

    let mut once = at_target::<f32>(RATE, &from);
    let mut every = once.clone();
    once.retarget(&to);
    let a = run(&mut once, &x[..4_096], 64);
    let mut b = (vec![], vec![]);
    for chunk in x[..4_096].chunks(64) {
        every.retarget(&to);
        let (l, r) = run(&mut every, chunk, 64);
        b.0.extend(l);
        b.1.extend(r);
    }
    assert_eq!(a, b);
}

/// The chunks are counted from the last reset, not from a call's edge: any cut of the stream gives the
/// bits of one call, with the room moving through it.
#[test]
fn any_block_size_gives_the_same_bits() {
    let x: Vec<f32> = noise(3_000, 9).iter().map(|&v| v as f32).collect();
    let render = |block: usize| {
        let mut r = at_target::<f32>(RATE, &controls(0.2, 0.1));
        r.retarget(&controls(0.9, 0.7));
        run(&mut r, &x, block)
    };
    let whole = render(x.len());
    assert!(whole.0.iter().any(|&s| s != 0.0));
    for block in [1, 7, 31, 32, 33, 64, 100, 255] {
        assert_eq!(render(block), whole, "blocks of {block}");
    }
}

/// The reset after a non-finite input happens once, after the block, wherever the block's slices fall:
/// a NaN at frame 333 comes back out of the shortest comb one trip later (1116 frames) and goes on round
/// the all-passes to the end of the block, which is passed on as written, and the next block starts from
/// silence. A reset after each slice would have dropped the NaN within 32 frames of its entering.
#[test]
fn a_non_finite_input_is_passed_on_to_the_end_of_the_block_and_reset_after_it() {
    let mut reverb = at_target::<f32>(RATE, &FreeverbControls::DEFAULT);
    let mut x = vec![0.0f32; 3_000];
    x[333] = f32::NAN;
    let (left, _) = run(&mut reverb, &x, 3_000);
    assert!(left[..1_449].iter().all(|y| y.is_finite()));
    assert!(left[1_449].is_nan());
    let probe = impulse::<f32>(3_000);
    let after = run(&mut reverb, &probe, 3_000);
    let mut fresh = at_target::<f32>(RATE, &FreeverbControls::DEFAULT);
    assert_eq!(after, run(&mut fresh, &probe, 3_000));
}

/// A NaN or an infinity does not latch: after one at frame `k`, the next block from silence and
/// then an impulse is a fresh reverb's, bit for bit. Two input channels are averaged, and a block
/// whose output is not stereo is refused whole.
#[test]
fn a_non_finite_input_does_not_latch_and_the_block_shape_is_checked() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut reverb = at_target::<f32>(RATE, &FreeverbControls::DEFAULT);
        let mut x = vec![0.0f32; 700];
        x[333] = bad;
        run(&mut reverb, &x, 700);
        let probe = impulse::<f32>(3_000);
        let after = run(&mut reverb, &probe, 700);
        let mut fresh = at_target::<f32>(RATE, &FreeverbControls::DEFAULT);
        assert_eq!(after, run(&mut fresh, &probe, 700), "{bad}");
    }
    let mut reverb = at_target::<f64>(RATE, &FreeverbControls::DEFAULT);
    let (a, b) = (noise(500, 1), noise(500, 2));
    let both: Vec<f64> = a.iter().chain(&b).copied().collect();
    let mean: Vec<f64> = a.iter().zip(&b).map(|(a, b)| (a + b) / 2.0).collect();
    let mut out = vec![0.0; 1_000];
    reverb
        .process(
            &mut Block::new(
                Planes::new(&both, ChannelCount::STEREO).unwrap(),
                PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    let mut mono = at_target::<f64>(RATE, &FreeverbControls::DEFAULT);
    let want = run(&mut mono, &mean, 500);
    tutti_dsp_fixtures::assert_close(&out[..500], &want.0, 1e-12);
    let mut one = [0.0f64; 8];
    let err = reverb
        .process(&mut Block::new(Planes::mono(&both[..8]), PlanesMut::mono(&mut one)).unwrap())
        .unwrap_err();
    assert!(matches!(err, BlockMismatch::Output { .. }));
}

/// `tail_at(c)` is the `tail()` of a reverb that took `c` and jumped to its target, for every room and damping on a
/// grid and in both floats; it does not fall as either control rises; and asking it changes no
/// state: the render after the asks is the render without them.
#[test]
fn tail_at_is_the_tail_after_the_controls_converge() {
    let grid = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0];
    for room in grid {
        for damp in grid {
            let c = controls(room, damp);
            let a = Freeverb::<f32>::new(RATE).tail_at(&c, TAIL_FLOOR);
            assert_eq!(
                a,
                at_target::<f32>(RATE, &c).tail(TAIL_FLOOR),
                "f32 {room} {damp}"
            );
            let a = Freeverb::<f64>::new(RATE).tail_at(&c, TAIL_FLOOR);
            assert_eq!(
                a,
                at_target::<f64>(RATE, &c).tail(TAIL_FLOOR),
                "f64 {room} {damp}"
            );
        }
    }
    let reverb = Freeverb::<f32>::new(RATE);
    let tail = |room: f64, damp: f64| {
        reverb
            .tail_at(&controls(room, damp), TAIL_FLOOR)
            .samples()
            .unwrap()
    };
    for pair in grid.windows(2) {
        for fixed in grid {
            assert!(tail(pair[0], fixed) <= tail(pair[1], fixed), "room");
            assert!(tail(fixed, pair[0]) <= tail(fixed, pair[1]), "damp");
        }
    }
    assert!(tail(1.0, 1.0) <= reverb.tail_ceiling(TAIL_FLOOR).samples().unwrap());
}

/// Asking `tail_at` while a ramp moves changes nothing of what is rendered.
#[test]
fn asking_tail_at_leaves_the_render_unchanged() {
    let x: Vec<f32> = noise(4_000, 9).iter().map(|&v| v as f32).collect();
    let moving = |ask: bool| {
        let mut r = at_target::<f32>(RATE, &controls(0.3, 0.2));
        let mut out = (Vec::new(), Vec::new());
        for (i, chunk) in x.chunks(100).enumerate() {
            if i == 5 {
                r.retarget(&controls(0.9, 0.7));
            }
            if ask {
                let _ = r.tail_at(&controls(1.0, 1.0), TAIL_FLOOR);
                let _ = r.tail_at(&controls(0.0, 0.0), TAIL_FLOOR);
            }
            let (l, rr) = run(&mut r, chunk, 100);
            out.0.extend(l);
            out.1.extend(rr);
        }
        out
    };
    assert_eq!(moving(true), moving(false));
}

/// A frozen Freeverb keeps the energy of what was in its combs: a burst goes in, the reverb is frozen
/// with the input muted, and the energy of each of 100 windows of 16384 frames is within 7% of the mean
/// window's whatever the room and the damping were (a room of 0.3 and damping 1 would lose 60 dB in the
/// first windows), and the last ten windows' energy is within 3% of the first ten's, which a loop gain of
/// 0.9999 would break. The bound on a window is above the FDN's because the eight combs' periods (1116 to
/// 1617 frames) do not divide the window, so the cross terms between combs move the energy a few percent
/// from window to window, and the all-passes after them are not unit-magnitude.
#[test]
fn a_frozen_reverb_keeps_its_energy_whatever_the_room_and_damping_were() {
    let mut reverb = at_target::<f64>(RATE, &controls(0.3, 1.0));
    run(&mut reverb, &noise(2_000, 5), 500);
    reverb.set_frozen(true);
    reverb.jump_to_target();
    assert!(reverb.is_frozen());
    let window = 16_384;
    let (left, right) = run(&mut reverb, &vec![0.0; 100 * window], 4_096);
    let energy = |k: usize| -> f64 {
        [&left, &right]
            .iter()
            .flat_map(|c| &c[k * window..(k + 1) * window])
            .map(|y| y * y)
            .sum()
    };
    let mean = (0..100).map(energy).sum::<f64>() / 100.0;
    assert!(mean > 1e-6, "the frozen loop sounds: {mean}");
    for k in 0..100 {
        assert!(
            (energy(k) / mean - 1.0).abs() < 0.07,
            "window {k}: {}",
            energy(k) / mean
        );
    }
    let ten = |from: usize| (from..from + 10).map(energy).sum::<f64>();
    assert!(
        (ten(90) / ten(0) - 1.0).abs() < 0.03,
        "{}",
        ten(90) / ten(0)
    );
}

/// While frozen the input is muted (noise fed in after the freeze leaves the output as it was without
/// it, bit for bit), and a thaw restores the controls kept: the room taken while frozen is in force
/// after, and the input is heard again.
#[test]
fn a_frozen_reverb_mutes_its_input_and_a_thaw_restores_the_controls_kept() {
    let burst = noise(1_000, 2);
    let more = noise(8_000, 3);
    let prepare = || {
        let mut r = at_target::<f64>(RATE, &controls(0.5, 0.5));
        run(&mut r, &burst, 500);
        r.set_frozen(true);
        r.jump_to_target();
        r
    };
    assert_eq!(
        run(&mut prepare(), &more, 500),
        run(&mut prepare(), &vec![0.0; more.len()], 500)
    );
    let mut r = prepare();
    r.retarget(&controls(0.2, 0.9));
    assert_eq!(r.tail(TAIL_FLOOR), Tail::Unbounded, "still frozen");
    assert_eq!(r.tail_at(&controls(0.2, 0.9), TAIL_FLOOR), Tail::Unbounded);
    // The network is that of the controls taken, not the frozen loop.
    assert_eq!(
        r.network(),
        at_target::<f64>(RATE, &controls(0.2, 0.9)).network()
    );
    r.set_frozen(false);
    assert!(!r.is_frozen());
    r.jump_to_target();
    let thawed = at_target::<f64>(RATE, &controls(0.2, 0.9));
    // The combs still carry what was fed in the larger room; silenced, the figure is that of the
    // controls.
    assert!(r.tail(TAIL_FLOOR).samples() > thawed.tail(TAIL_FLOOR).samples());
    let mut silenced = r.clone();
    silenced.reset();
    assert_eq!(silenced.tail(TAIL_FLOOR), thawed.tail(TAIL_FLOOR));
    // The loop decays at the room taken while frozen: 60 dB down inside the tail it states.
    let ring = thawed.tail(TAIL_FLOOR).samples().unwrap().get();
    let (left, _) = run(&mut r, &vec![0.0; 2 * ring], 4_096);
    let energy = |from: usize, to: usize| -> f64 { left[from..to].iter().map(|y| y * y).sum() };
    assert!(energy(ring, 2 * ring) < 1e-6 * energy(0, 8_000));
    // The input is heard again.
    r.reset();
    let (heard, _) = run(&mut r, &impulse(2_000), 500);
    assert!(heard.iter().any(|&y| y != 0.0));
}

/// A freeze ramps in 20 ms and no sooner: right after the call the input is still passing at nearly
/// its gain, and after 20 ms it is muted.
#[test]
fn the_freeze_moves_on_a_twenty_millisecond_ramp() {
    let mut r = at_target::<f64>(RATE, &controls(0.5, 0.5));
    r.set_frozen(true);
    let ones = vec![1.0; 2_000];
    let (left, _) = run(&mut r, &ones, 100);
    // The shortest comb's first echo is at 1116 frames, carrying the input gain at frame 0.
    assert!(left[1116] > 0.9 * 0.015, "{}", left[1116]);
    r.jump_to_target();
    r.reset();
    let (left, _) = run(&mut r, &ones, 100);
    assert!(left.iter().all(|&y| y == 0.0));
}

/// The freeze takes 20 ms, then holds. Frozen with no jump, the loop gain climbs to one over 882 frames
/// and the loop lets go some of its energy meanwhile, so a later window holds less than a freeze that
/// jumped; the input is muted by the end of the ramp, so noise fed after it changes nothing, bit for bit;
/// and the energy afterwards is constant.
#[test]
fn a_freeze_that_ramps_lets_go_energy_while_it_climbs_and_then_keeps_the_rest() {
    let prepare = |jump: bool| {
        let mut r = at_target::<f64>(RATE, &controls(0.5, 0.5));
        run(&mut r, &noise(3_000, 4), 500);
        r.set_frozen(true);
        if jump {
            r.jump_to_target();
        }
        r
    };
    let window =
        |y: &[f64], from: usize| -> f64 { y[from..from + 8_192].iter().map(|v| v * v).sum() };
    let silence = vec![0.0; 40_000];
    let (jumped, _) = run(&mut prepare(true), &silence, 1_000);
    let (ramped, _) = run(&mut prepare(false), &silence, 1_000);
    assert!(
        window(&ramped, 4_000) < 0.98 * window(&jumped, 4_000),
        "{} against {}",
        window(&ramped, 4_000),
        window(&jumped, 4_000)
    );
    let (early, late) = (window(&ramped, 4_000), window(&ramped, 24_000));
    assert!((late / early - 1.0).abs() < 0.1, "{}", late / early);
    // Input after the ramp (882 frames) is muted.
    let mut more = silence.clone();
    more[1_500..].copy_from_slice(&noise(38_500, 6));
    assert_eq!(run(&mut prepare(false), &more, 1_000).0, ramped);
}

/// A render as bits, so that a NaN or a signed zero differs from another.
fn bits((l, r): &(Vec<f32>, Vec<f32>)) -> Vec<u32> {
    l.iter().chain(r).map(|y| y.to_bits()).collect()
}

/// `reverb` fed `burst` frames of noise and then silence in blocks of 480 frames: the frames of
/// silence until [`Freeverb::is_at_rest`], which it is not at the burst's end. `None` if it is not
/// within `limit`.
fn frames_to_rest(reverb: &mut Freeverb<f32>, burst: usize, limit: usize) -> Option<usize> {
    let x: Vec<f32> = noise(burst, 21).iter().map(|&v| v as f32).collect();
    run(reverb, &x, 480);
    assert!(!reverb.is_at_rest());
    let silence = vec![0.0f32; 480];
    for blocks in 0..=limit / 480 {
        if reverb.is_at_rest() {
            return Some(blocks * 480);
        }
        let (l, r) = run(reverb, &silence, 480);
        assert!(l.iter().chain(&r).all(|y| y.is_finite()));
    }
    None
}

/// At its largest room (the comb loop gain 0.98) with no damping, a Freeverb comes to rest after the
/// sound stops: a comb's echoes fall by 0.98 a trip, so from a full-scale burst to the level of
/// `negligible()` (1e-19) takes `ln(1e19) / -ln(0.98)` trips of the longest comb (1640 frames at
/// 44.1 kHz), and `ln(8 * 2 / (1 - 0.98))` more trips cover the 1/(1 - g) of an input of one sign, the
/// eight combs and the all-passes; the line is then empty. At 48 kHz that is 2,500 trips of 1785
/// frames, 93 s of silence; the figure is the same in seconds at any rate.
#[test]
fn a_freeverb_at_its_largest_room_comes_to_rest() {
    flush_denormals::with_no_denormals(|| {
        let rate = SampleRate::new(8_000.0).unwrap();
        let mut reverb = at_target::<f32>(rate, &controls(1.0, 0.0));
        assert!(reverb.is_at_rest(), "a new reverb");
        let longest = scale_tuning(rate, COMBS[7] + STEREO_SPREAD).get();
        let g: f64 = 0.98;
        let trips = ((1e19f64.ln() + (16.0 / (1.0 - g)).ln()) / -g.ln()).ceil() as usize;
        let limit = (trips + 1) * longest;
        let landed = frames_to_rest(&mut reverb, 2_000, limit);
        assert!(landed.is_some(), "not at rest in {limit} frames");
        // At rest silence stays silence, to the bit, and the state stays 0.
        let (l, r) = run(&mut reverb, &vec![0.0f32; 4_800], 480);
        assert!(l.iter().chain(&r).all(|y| y.to_bits() == 0));
        assert!(reverb.is_at_rest());
        // Sound makes it not at rest and reset makes it at rest again.
        run(&mut reverb, &[1.0f32; 64], 64);
        assert!(!reverb.is_at_rest());
        reverb.reset();
        assert!(reverb.is_at_rest());
    });
}

/// A frozen reverb with sound in its combs is never at rest, and one with none is: the freeze mutes
/// the input, so sound sent after it is never kept.
#[test]
fn a_frozen_freeverb_is_at_rest_only_while_it_holds_nothing() {
    flush_denormals::with_no_denormals(|| {
        let mut reverb = at_target::<f32>(RATE, &controls(0.5, 0.5));
        reverb.set_frozen(true);
        reverb.jump_to_target();
        run(&mut reverb, &[1.0f32; 64], 64);
        assert!(reverb.is_at_rest(), "the muted input is never kept");
        let mut reverb = at_target::<f32>(RATE, &controls(0.5, 0.5));
        run(&mut reverb, &[1.0f32; 64], 64);
        reverb.set_frozen(true);
        reverb.jump_to_target();
        run(&mut reverb, &vec![0.0f32; 30_000], 480);
        assert!(!reverb.is_at_rest(), "what the combs hold goes round");
    });
}

/// Each state the next frame reads, alone, makes a Freeverb not at rest: every comb (its line and its
/// damping filter) and every all-pass of both channels.
#[test]
fn any_one_comb_or_all_pass_with_sound_in_it_is_not_at_rest() {
    let at_rest = at_target::<f32>(RATE, &controls(0.5, 0.5));
    assert!(at_rest.is_at_rest());
    for side in 0..2 {
        for i in 0..COMBS.len() {
            let mut reverb = at_rest.clone();
            reverb.combs[side][i].tick(1.0);
            assert!(!reverb.is_at_rest(), "comb {i} of side {side}");
        }
        for i in 0..ALL_PASSES.len() {
            let mut reverb = at_rest.clone();
            reverb.all_passes[side][i].tick(1.0);
            assert!(!reverb.is_at_rest(), "all-pass {i} of side {side}");
        }
    }
}

/// A Freeverb that skipped the silence after it came to rest (`advance` by the frames, the combs and
/// all-passes untouched) renders a sound that returns to the bit what one that ran the silence renders,
/// with the controls moving (and a freeze and a thaw) through the silence it skipped, and the silence
/// not a whole count of chunks. At 200 Hz the combs are a few frames long, shorter than the chunk that
/// the skipped silence ends in, so the coefficients that chunk was begun with are heard.
#[test]
fn a_freeverb_that_skipped_its_rest_renders_the_bits_of_one_that_ran_it() {
    for hz in [8_000.0, 200.0] {
        assert_skipped_rest_matches_rendering_it(SampleRate::new(hz).unwrap());
    }
}

fn assert_skipped_rest_matches_rendering_it(rate: SampleRate) {
    flush_denormals::with_no_denormals(|| {
        let fresh_freeverb = || at_target::<f32>(rate, &controls(0.3, 0.5));
        let burst: Vec<f32> = noise(700, 5).iter().map(|&v| v as f32).collect();
        let again: Vec<f32> = noise(3_000, 6).iter().map(|&v| v as f32).collect();
        for (aim, freeze) in [(controls(0.1, 0.9), false), (controls(0.8, 0.1), true)] {
            let (mut ran, mut skipped) = (fresh_freeverb(), fresh_freeverb());
            for r in [&mut ran, &mut skipped] {
                run(r, &burst, 480);
            }
            let mut at_rest = None;
            for done in (0..300_000).step_by(32) {
                if skipped.is_at_rest() {
                    at_rest = Some(done);
                    break;
                }
                run(&mut skipped, &[0.0f32; 32], 32);
            }
            let at_rest = at_rest.expect("it comes to rest");
            run(&mut ran, &vec![0.0f32; at_rest], 480);
            assert!(ran.is_at_rest());
            // The controls and the freeze move at the start of the silence that is skipped, so their
            // ramps are in flight when it begins.
            let silence = 20_000 + 17;
            for r in [&mut ran, &mut skipped] {
                r.retarget(&aim);
                r.set_frozen(freeze);
            }
            run(&mut ran, &vec![0.0f32; silence], 480);
            skipped.advance(Samples::new(silence));
            for r in [&mut ran, &mut skipped] {
                r.set_frozen(false);
            }
            let want = bits(&run(&mut ran, &again, 480));
            assert_eq!(
                bits(&run(&mut skipped, &again, 480)),
                want,
                "freeze {freeze}"
            );
            assert!(want.iter().any(|&b| f32::from_bits(b) != 0.0), "it sounds");
        }
    });
}

/// `advance` takes constant time: half of every frame count there is comes back, which a walk of the
/// chunks would not.
#[test]
fn advance_of_any_count_returns() {
    let mut r = at_target::<f32>(RATE, &controls(0.3, 0.5));
    r.retarget(&controls(0.8, 0.1));
    r.advance(Samples::new(usize::MAX / 2));
    r.advance(Samples::new(usize::MAX / 2));
}

/// `reset` keeps the frames the chunks fall on: a reverb that ran sound, was reset and skipped is
/// one that ran as many frames of silence with its glides ended at the same frame, bit for bit,
/// wherever in a chunk the reset falls.
#[test]
fn reset_keeps_the_frames_the_chunks_fall_on() {
    let x: Vec<f64> = noise(3_000, 6).to_vec();
    for (sound, skipped) in [(17, 0), (61, 5), (17, 43), (61, 3_001)] {
        let moving = || {
            let mut r = at_target::<f64>(RATE, &controls(0.3, 0.5));
            r.retarget(&controls(0.8, 0.1));
            // The input's gain ramps over 20 ms, so the frames it is read on show what is stored.
            r.set_frozen(true);
            r
        };
        let mut ran = moving();
        run(&mut ran, &vec![0.0; sound], 480);
        // A reset ends the glides, so they end here too.
        ran.jump_to_target();
        run(&mut ran, &vec![0.0; skipped], 480);
        let mut reset = moving();
        run(&mut reset, &x[..sound], 480);
        reset.reset();
        reset.advance(Samples::new(skipped));
        for r in [&mut ran, &mut reset] {
            r.set_frozen(false);
        }
        assert_eq!(
            run(&mut reset, &x, 480),
            run(&mut ran, &x, 480),
            "{sound} {skipped}"
        );
    }
}

/// The combs filled in a large room, or a dull one, are still full when the room is made small, so
/// the figure after the ramp still counts from what they were fed at, until they are silent.
///
/// No input rings past the figure of the small room alone by measurement, the chain's share of the
/// floor leaving more room than the combs can store; the bound is over the controls of the frames
/// since the input, so the figure stays.
#[test]
fn the_tail_counts_what_an_earlier_larger_room_left_in_the_combs() {
    for (from, to) in [
        (controls(1.0, 0.2), controls(0.0, 0.2)),
        (controls(0.8, 0.5), controls(0.1, 0.0)),
    ] {
        let mut reverb = at_target::<f64>(RATE, &from);
        run(&mut reverb, &vec![1.0; 200_000], 512);
        let before = FLOORS.map(|floor| reverb.tail(floor));
        reverb.retarget(&to);
        assert_eq!(FLOORS.map(|floor| reverb.tail_at(&to, floor)), before);
        run(&mut reverb, &[1.0; 2_000], 512);
        let stated = FLOORS.map(|floor| reverb.tail(floor));
        assert_eq!(stated, before);
        assert_covers("room", stated, |x| {
            let (l, r) = run(&mut reverb, x, 512);
            vec![l, r]
        });
        // Fed in the large room again, then one block of silence at whose end the combs are at
        // rest; then input again.
        let fresh = at_target::<f64>(RATE, &to).tail(TAIL_FLOOR);
        reverb.retarget(&from);
        run(&mut reverb, &[1.0; 4_000], 512);
        reverb.retarget(&to);
        flush_denormals::with_no_denormals(|| {
            run(&mut reverb, &vec![0.0; 2_000_000], 2_000_000);
        });
        assert!(reverb.is_at_rest());
        assert_eq!(reverb.tail(TAIL_FLOOR), fresh);
        run(&mut reverb, &[1.0; 8], 8);
        assert_eq!(reverb.tail(TAIL_FLOOR), fresh);
    }
}

/// A thaw leaves in the combs what the freeze kept, which the figure counts at the largest gain a
/// comb runs.
#[test]
fn the_tail_after_a_thaw_covers_what_the_freeze_left() {
    let mut reverb = at_target::<f64>(RATE, &controls(1.0, 0.0));
    run(&mut reverb, &vec![1.0; 200_000], 512);
    reverb.set_frozen(true);
    run(&mut reverb, &vec![1.0; 50_000], 512);
    reverb.retarget(&controls(0.0, 0.0));
    reverb.set_frozen(false);
    run(&mut reverb, &vec![1.0; 2_000], 512);
    let stated = FLOORS.map(|floor| reverb.tail(floor));
    assert_covers("thaw", stated, |x| {
        let (l, r) = run(&mut reverb, x, 512);
        vec![l, r]
    });
}

#[test]
fn a_reset_ends_the_glide_under_way() {
    let changed = controls(0.9, 0.1);
    let mut glided = Freeverb::<f32>::new(RATE);
    glided.retarget(&changed);
    glided.reset();
    let mut there = Freeverb::<f32>::new(RATE);
    there.retarget(&changed);
    there.jump_to_target();
    let x: Vec<f32> = noise(4096, 3).iter().map(|&v| v as f32).collect();
    assert_eq!(run(&mut glided, &x, 128), run(&mut there, &x, 128));
}
