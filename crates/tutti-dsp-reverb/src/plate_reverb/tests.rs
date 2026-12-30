use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{
    assert_tail_covers, decay_time, impulse, noise, schroeder_curve, tail_stimuli,
};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::ring;
use tutti_units::Db;

use super::*;
use crate::lowered::{FLOORS, assert_covers};

/// The frames until the echoes of an impulse's first pass are under `floor` of the first: `ceil((1 +
/// trips)(trip + 2))`, `trips` the least count with `gain^trips` under the floor. It is what a loop
/// rings for an impulse, a figure an input of one sign can exceed.
fn first_echoes(trip: f64, gain: f64, floor: Db) -> Samples {
    let trips = ring(gain.abs(), floor).to_samples_ceil().get() as f64;
    Samples::new(((1.0 + trips) * (trip + 2.0)).ceil() as usize)
}

const RATE: SampleRate = SampleRate::HZ_48000;

fn controls(decay: f64, damping: f64, bandwidth: f64) -> PlateControls {
    PlateControls {
        decay: Some(Seconds::new(decay)),
        damping: Mix::new(damping).unwrap(),
        bandwidth: Hz::new(bandwidth),
        ..PlateControls::DEFAULT
    }
}

fn fresh_plate<F: Float>(rate: SampleRate, c: &PlateControls) -> PlateReverb<F> {
    let mut plate = PlateReverb::new(&PlateLayout::DEFAULT, rate);
    plate.retarget(c).unwrap();
    plate.jump_to_target();
    plate
}

/// `x` through `plate` in blocks of `block`: `(left, right)`.
fn run<F: Float>(plate: &mut PlateReverb<F>, x: &[F], block: usize) -> (Vec<F>, Vec<F>) {
    let mut out = (Vec::new(), Vec::new());
    for chunk in x.chunks(block) {
        let n = chunk.len();
        let mut planes = vec![F::ZERO; 2 * n];
        let mut b = Block::new(
            Planes::mono(chunk),
            PlanesMut::new(&mut planes, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
        plate.process(&mut b).unwrap();
        out.0.extend_from_slice(&planes[..n]);
        out.1.extend_from_slice(&planes[n..]);
    }
    out
}

/// The tank is the paper's: at 29761 Hz the eight delays of tables 1 sum to `T = 21589` frames, which
/// is the loop the network states, and the decay gain `c` makes `-3 T / (fs log10 c^4)` the decay
/// asked for (1.8 s is the paper's decay of 0.5 within the figure `c = 10^(-3 T / (4 T60 fs))` of
/// its own: `c = 0.5` at `T60 = 3 T / (4 fs log10 2)`).
#[test]
fn the_tank_is_the_papers_loop_and_the_decay_is_its_figure() {
    let paper = SampleRate::new(29_761.0).unwrap();
    let plate = fresh_plate::<f64>(paper, &controls(1.8, 0.0, 20_000.0));
    let network = plate.network();
    let Stage::Fdn(tank) = &network.stages[1] else {
        panic!("the tank")
    };
    assert_eq!(
        plate.loop_frames,
        672 + 4453 + 1800 + 3720 + 908 + 4217 + 2656 + 3163
    );
    assert_eq!(plate.loop_frames, 21_589);
    // The loop the network states is the longest trip any frequency takes: each lattice at its own
    // largest group delay `D (1 + |g|) / (1 - |g|)`, summed. Decay diffusion 1 is -0.7 and decay
    // diffusion 2 is `c + 0.15` clamped to 0.25..=0.5.
    let g2 = (plate.taken.gain + 0.15).clamp(0.25, 0.5);
    let peak = |d: f64, g: f64| d * (1.0 + g) / (1.0 - g);
    let bound = 4453.0
        + 3720.0
        + 4217.0
        + 3163.0
        + peak(672.0, 0.7)
        + peak(908.0, 0.7)
        + peak(1800.0, g2)
        + peak(2656.0, g2);
    assert_eq!(tank.lines[0].length.get(), bound.ceil() as usize);
    let Stage::AllPass(diffusers) = &network.stages[0] else {
        panic!("the input diffusers")
    };
    let lengths: Vec<usize> = diffusers.iter().map(|a| a.delay.get()).collect();
    assert_eq!(lengths, [142, 107, 379, 277]);
    let [dc, _] = network.rt60().map(Option::unwrap);
    // The paper's lattices stretch the trip to 1.75 of the loop of eight delays: `(15553 + 5.667 *
    // 1580 + 3 * 4456) / 21589` at the decay gain that makes decay diffusion 2 its largest, 0.5.
    let stretch = tank.lines[0].length.get() as f64 / 21_589.0;
    assert!((stretch - 1.754).abs() < 0.001, "{stretch}");
    assert!((dc.get() / (1.8 * stretch) - 1.0).abs() < 1e-3, "{dc:?}");
    // The paper's `decay = 0.5`: the control that makes `c = 0.5`.
    let t = 3.0 * 21_589.0 / (4.0 * 29_761.0 * 2.0f64.log10());
    let half = fresh_plate::<f64>(paper, &controls(t, 0.0, 20_000.0));
    assert!((half.taken.gain - 0.5).abs() < 1e-12, "{}", half.taken.gain);
}

/// A decay of `None` is the longest decay the layout takes, as the infinity it replaces was clamped
/// to: the same taken gain, the same network and the same tail as `Some(max_decay)`.
#[test]
fn a_decay_of_none_is_the_layouts_longest() {
    let with = |decay: Option<Seconds>| {
        fresh_plate::<f64>(
            RATE,
            &PlateControls {
                decay,
                ..PlateControls::DEFAULT
            },
        )
    };
    let none = with(None);
    let longest = with(Some(MaxDecay::DEFAULT.get()));
    assert_eq!(none.taken.gain, longest.taken.gain);
    assert_eq!(none.network(), longest.network());
    assert_eq!(none.tail(TAIL_FLOOR), longest.tail(TAIL_FLOOR));
    assert!(none.taken.gain > with(Some(Seconds::new(1.0))).taken.gain);
    let mut plate = with(None);
    assert!(matches!(
        plate.retarget(&PlateControls {
            decay: Some(Seconds::new(f64::INFINITY)),
            ..PlateControls::DEFAULT
        }),
        Err(PlateError::Decay(_))
    ));
}

/// The reverb is the network of its loop: with no damping, the Schroeder curve of the impulse
/// response falls at a rate between the asked-for loop's and the network's slowest frequency's: the
/// time between 5 and 35 dB down is at least 0.97 of the asked decay and at most 1.03 of the network's.
#[test]
fn the_measured_decay_is_the_networks() {
    for decay in [1.0, 2.5] {
        let mut plate = fresh_plate::<f64>(RATE, &controls(decay, 0.0, 20_000.0));
        let [dc, _] = plate.network().rt60().map(Option::unwrap);
        let len = (3.0 * dc.get() * RATE.get()) as usize;
        let (l, _) = run(&mut plate, &impulse(len), 480);
        let curve = schroeder_curve(&l);
        let t = decay_time(&curve, RATE, Db::new(-5.0), Db::new(-35.0)).unwrap();
        assert!(
            t > 0.97 * decay && t < 1.03 * dc.get(),
            "decay {decay}: measured {t} s, network {dc:?}"
        );
    }
}

/// The two outputs are different signals: the normalized cross-correlation of the left and right of an
/// impulse's response is under 0.3 at every lag from -64 to 64 frames.
#[test]
fn the_two_outputs_are_decorrelated() {
    let mut plate = fresh_plate::<f64>(RATE, &controls(1.8, 0.0, 20_000.0));
    let (l, r) = run(&mut plate, &impulse(48_000), 480);
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let norm = (dot(&l, &l) * dot(&r, &r)).sqrt();
    for lag in 0..=64usize {
        let forward = dot(&l[lag..], &r[..r.len() - lag]) / norm;
        let backward = dot(&l[..l.len() - lag], &r[lag..]) / norm;
        assert!(
            forward.abs() < 0.3 && backward.abs() < 0.3,
            "lag {lag}: {forward}, {backward}"
        );
    }
}

/// The declared tail covers the ring-out: an impulse, a full-scale noise burst and a full-scale step
/// (over the loop) at the corners of the decay and the bandwidth, at 8 kHz, and at the default controls
/// at 48 kHz, and at three short decays there where the exponential bound is the tail: past it no frame is
/// above the floor of the input's peak, at 60 and 120 dB.
#[test]
fn the_declared_tail_covers_the_ring_out() {
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        let low = SampleRate::new(8_000.0).unwrap();
        let runs = [
            (low, controls(0.3, 0.0, 20_000.0)),
            (low, controls(8.0, 0.0, 20_000.0)),
            (low, controls(2.0, 0.5, 100.0)),
            (low, controls(8.0, 0.9, 10.0)),
            (RATE, PlateControls::DEFAULT),
        ];
        for (rate, c) in runs {
            let mut plate = fresh_plate::<f32>(rate, &c);
            let Tail::Finite(tail) = plate.tail(floor) else {
                panic!("finite")
            };
            let burst = 6 * plate.loop_frames / 5;
            for (name, input) in tail_stimuli(burst) {
                plate.reset();
                let mut x = input.clone();
                x.resize(input.len() + tail.get() + 1_000, 0.0);
                let (l, r) = run(&mut plate, &x, 480);
                assert_tail_covers(
                    &format!("{rate:?} {c:?}, {name}"),
                    &input,
                    tail.get(),
                    floor,
                    &[&l, &r],
                );
            }
            assert!(
                plate.tail(floor).samples() <= plate.tail_ceiling(floor).samples(),
                "{rate:?} {c:?} {:?} {:?}",
                plate.tail(floor),
                plate.tail_ceiling(floor)
            );
        }
        // The ceiling is the longest decay, the highest damping, the lowest bandwidth, the full diffusion and the deepest modulation.
        let plate = fresh_plate::<f64>(
            RATE,
            &PlateControls {
                depth: Mix::WET,
                ..controls(8.0, 1.0, 10.0)
            },
        );
        assert_eq!(plate.tail(floor), plate.tail_ceiling(floor));
    }
}

/// Any cut of the stream renders the same bits, with the controls moving through it; a NaN or an
/// infinity does not latch; and the block shape and the controls are checked by name.
#[test]
fn blocks_nan_and_refusals() {
    let x: Vec<f32> = noise(5_000, 6).iter().map(|&v| v as f32).collect();
    let render = |block: usize| {
        let mut p = fresh_plate::<f32>(RATE, &controls(0.5, 0.1, 5_000.0));
        p.retarget(&controls(3.0, 0.6, 800.0)).unwrap();
        run(&mut p, &x, block)
    };
    let whole = render(x.len());
    assert!(whole.0.iter().any(|&s| s != 0.0));
    for block in [1, 31, 32, 33, 700] {
        assert_eq!(render(block), whole, "blocks of {block}");
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let c = controls(2.0, 0.2, 10_000.0);
        let mut plate = fresh_plate::<f32>(RATE, &c);
        let mut y = vec![0.0f32; 4_000];
        y[400] = bad;
        let (left, _) = run(&mut plate, &y, 4_000);
        assert!(
            left.iter().any(|s| !s.is_finite()),
            "{bad} is passed on in the block that wrote it"
        );
        let probe = impulse::<f32>(4_000);
        let mut fresh = fresh_plate::<f32>(RATE, &c);
        assert_eq!(
            run(&mut plate, &probe, 700),
            run(&mut fresh, &probe, 700),
            "{bad}"
        );
    }
    // A finite input large enough to overflow the tank to infinity is passed on like a non-finite one:
    // the block that wrote it is passed on and the next starts from silence.
    let c = controls(8.0, 0.0, 20_000.0);
    let mut plate = fresh_plate::<f32>(RATE, &c);
    let loud: Vec<f32> = (0..4_000)
        .map(|n| if n % 2 == 0 { 3.0e38 } else { -3.0e38 })
        .collect();
    let (left, _) = run(&mut plate, &loud, 4_000);
    assert!(
        left.iter().any(|y| !y.is_finite()),
        "the overflow is passed on"
    );
    let silence = vec![0.0f32; 4_000];
    let mut fresh = fresh_plate::<f32>(RATE, &c);
    assert_eq!(
        run(&mut plate, &silence, 700),
        run(&mut fresh, &silence, 700)
    );
    let mut plate = fresh_plate::<f32>(RATE, &PlateControls::DEFAULT);
    let before = plate.network();
    for bad in [0.0, -1.0, f64::NAN] {
        assert!(matches!(
            plate.retarget(&controls(bad, 0.0, 1_000.0)),
            Err(PlateError::Decay(AbsorptionError::Decay(_)))
        ));
    }
    assert!(matches!(
        plate.retarget(&controls(1.0, 0.0, f64::NAN)),
        Err(PlateError::Bandwidth(_))
    ));
    assert_eq!(plate.network(), before);
    // A decay past the longest is clamped to it.
    plate.retarget(&controls(100.0, 0.0, 1_000.0)).unwrap();
    let clamped = plate.network();
    let Stage::Fdn(tank) = &clamped.stages[1] else {
        panic!("the tank")
    };
    let stretch = tank.lines[0].length.get() as f64 / plate.loop_frames as f64;
    assert!((clamped.rt60()[0].unwrap().get() / (8.0 * stretch) - 1.0).abs() < 1e-3);
    let mut out = [0.0f32; 4];
    let err = plate
        .process(&mut Block::new(Planes::mono(&[0.0; 4]), PlanesMut::mono(&mut out)).unwrap())
        .unwrap_err();
    assert!(matches!(err, BlockMismatch::Output { .. }));
}

fn frames_of(tail: Tail) -> usize {
    tail.samples().map_or(usize::MAX, |s| s.get())
}

/// The group delay in frames of the four lattices of the tank in series at `w` radians a frame, from
/// `D (1 - g^2) / (1 + g^2 - 2 g cos(w D))` of each, for the plate's lengths and the decay gain `c` (decay
/// diffusion 1 is -0.7, decay diffusion 2 is `c + 0.15` clamped to 0.25..=0.5).
fn tank_group_delay(plate: &PlateReverb<f64>, c: f64, w: f64) -> f64 {
    let g2 = (c + 0.15).clamp(0.25, 0.5);
    plate
        .halves
        .iter()
        .flat_map(|h| [(h.lengths[0], DECAY_DIFFUSION_1), (h.lengths[2], g2)])
        .map(|(d, g)| {
            let d = d.get() as f64;
            d * (1.0 - g * g) / (1.0 + g * g - 2.0 * g * (w * d).cos())
        })
        .sum()
}

/// The frequency where the tank's four lattices together take longest, and that time, scanned at
/// 1e-5 radian.
fn slowest_frequency(plate: &PlateReverb<f64>, c: f64) -> (f64, f64) {
    (1..314_000)
        .map(|k| f64::from(k) * 1e-5)
        .map(|w| (w, tank_group_delay(plate, c, w)))
        .fold(
            (0.0, 0.0),
            |best, now| if now.1 > best.1 { now } else { best },
        )
}

/// The frames past the burst that the render rings until it is `floor` under the burst's peak, 1.
fn rings_past(
    plate: &mut PlateReverb<f64>,
    w: f64,
    burst: usize,
    silence: usize,
    floor: Db,
) -> usize {
    let mut x: Vec<f64> = (0..burst).map(|n| (w * n as f64).sin()).collect();
    x.resize(burst + silence, 0.0);
    let (l, r) = run(plate, &x, 4_800);
    let floor = floor.to_amplitude().get();
    let last = (0..x.len())
        .rev()
        .find(|&n| l[n].abs() > floor || r[n].abs() > floor)
        .unwrap();
    last.saturating_sub(burst)
}

/// The trip at the frequency where the four lattices take longest is longer than the larger of the two
/// ends (DC and Nyquist) the tail was built on, and a tone there rings past that figure: the
/// reviewer's burst at 0.4957 rad, 8 s decay, 48 kHz, 800000 frames, rang 657854 frames past it against
/// a tail of 640 thousand frames. The declared tail covers it, and a tone burst at the slowest frequency and
/// around it never rings past.
#[test]
fn a_tone_at_the_slowest_frequency_rings_inside_the_tail() {
    let mut plate = fresh_plate::<f64>(RATE, &controls(8.0, 0.0, 20_000.0));
    let c = plate.taken.gain;
    let (w, delay) = slowest_frequency(&plate, c);
    assert!((w - 0.4957).abs() < 1e-3, "the peak is at {w}");
    // The old figure, the larger of the DC and Nyquist sums, is what this stimulus beats.
    let g2 = (c + 0.15).clamp(0.25, 0.5);
    let ends = |dc: bool| -> f64 {
        plate
            .halves
            .iter()
            .flat_map(|h| [(h.lengths[0], DECAY_DIFFUSION_1), (h.lengths[2], g2)])
            .map(|(d, g)| {
                let d = d.get() as f64;
                if dc {
                    d * (1.0 + g) / (1.0 - g)
                } else {
                    d * (1.0 - g) / (1.0 + g)
                }
            })
            .sum()
    };
    let fixed: f64 = plate
        .halves
        .iter()
        .map(|h| (h.lengths[1].get() + h.lengths[3].get()) as f64)
        .sum();
    let old_loop = (fixed + ends(true).max(ends(false))).ceil() as usize;
    let new_loop = plate.effective_loop(c, 1.0, 0.0);
    assert!(delay > ends(true).max(ends(false)) && new_loop > old_loop);
    let Tail::Finite(tail) = plate.tail(TAIL_FLOOR) else {
        panic!("finite")
    };
    let burst = 800_000;
    let rang = rings_past(&mut plate, w, burst, tail.get() + 50_000, TAIL_FLOOR);
    let old = frames_of(Tail::Finite(
        first_echoes(old_loop as f64, c.powi(4), TAIL_FLOOR)
            + INPUT_DIFFUSERS
                .iter()
                .map(|&(n, g)| first_echoes(scaled(n, RATE).get() as f64, g, TAIL_FLOOR))
                .fold(Samples::ZERO, |s, t| s + t),
    ));
    assert!(
        rang > old,
        "the stimulus rings {rang}, past the old figure {old}"
    );
    assert!(
        rang <= tail.get(),
        "rings {rang} frames, the tail says {tail:?}"
    );
    // The same burst at 120 dB.
    let deep = Db::new(-120.0);
    let Tail::Finite(deep_tail) = plate.tail(deep) else {
        panic!("finite")
    };
    plate.reset();
    let rang = rings_past(&mut plate, w, burst, deep_tail.get() + 50_000, deep);
    assert!(
        rang <= deep_tail.get(),
        "rings {rang} frames to 120 dB, the tail says {deep_tail:?}"
    );
}

/// A sweep of tone bursts around the slowest frequency and across the band never rings past the tail,
/// at a shorter decay: the peak of the trip is a tenth of a milliradian wide, so the sweep includes
/// it to its precision and brackets it.
#[test]
fn tone_bursts_across_the_band_ring_inside_the_tail() {
    let mut plate = fresh_plate::<f64>(RATE, &controls(2.0, 0.0, 20_000.0));
    let (w, _) = slowest_frequency(&plate, plate.taken.gain);
    let tones = [
        0.02,
        0.1,
        0.3,
        w - 0.01,
        w - 1e-3,
        w - 1e-4,
        w,
        w + 1e-4,
        w + 1e-3,
        w + 0.01,
        0.8,
        1.4,
        2.2,
        3.0,
        3.1,
    ];
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        let Tail::Finite(tail) = plate.tail(floor) else {
            panic!("finite")
        };
        for w in tones {
            plate.reset();
            let rang = rings_past(&mut plate, w, 150_000, tail.get() + 20_000, floor);
            assert!(
                rang <= tail.get(),
                "tone at {w} to {floor:?}: rings {rang}, tail {tail:?}"
            );
        }
    }
}

/// `tail_at(c)` is the `tail()` of a plate that took `c` and reached steady state, in both floats, over the decay,
/// bandwidth, diffusion and depth; it does not fall as the decay, the diffusion or the depth rises or the
/// bandwidth falls; a control that `retarget` refuses answers the ceiling; no controls pass the
/// ceiling; and asking changes nothing that is rendered.
#[test]
fn tail_at_is_the_tail_after_the_controls_converge() {
    let controls_with = |decay: f64, bandwidth: f64, diffusion: f64, depth: f64| PlateControls {
        diffusion: Mix::new(diffusion).unwrap(),
        depth: Mix::new(depth).unwrap(),
        ..controls(decay, 0.2, bandwidth)
    };
    let decays = [0.05, 0.3, 1.8, 5.0, 8.0, 100.0];
    let bandwidths = [20_000.0, 5_000.0, 500.0, 50.0, 10.0, 1.0];
    let fractions = [0.0, 0.3, 0.7, 1.0];
    let reference = PlateReverb::<f32>::new(&PlateLayout::DEFAULT, RATE);
    let ceiling = frames_of(reference.tail_ceiling(TAIL_FLOOR));
    for (i, &decay) in decays.iter().enumerate() {
        for (j, &bandwidth) in bandwidths.iter().enumerate() {
            for (k, &diffusion) in fractions.iter().enumerate() {
                for (m, &depth) in fractions.iter().enumerate() {
                    let c = controls_with(decay, bandwidth, diffusion, depth);
                    let here = reference.tail_at(&c, TAIL_FLOOR);
                    assert_eq!(
                        here,
                        fresh_plate::<f32>(RATE, &c).tail(TAIL_FLOOR),
                        "f32 {c:?}"
                    );
                    assert_eq!(
                        PlateReverb::<f64>::new(&PlateLayout::DEFAULT, RATE)
                            .tail_at(&c, TAIL_FLOOR),
                        fresh_plate::<f64>(RATE, &c).tail(TAIL_FLOOR),
                        "f64 {c:?}"
                    );
                    let here = frames_of(here);
                    assert!(here <= ceiling, "{c:?}: {here} past {ceiling}");
                    for longer in [
                        decays
                            .get(i + 1)
                            .map(|&d| controls_with(d, bandwidth, diffusion, depth)),
                        bandwidths
                            .get(j + 1)
                            .map(|&b| controls_with(decay, b, diffusion, depth)),
                        fractions
                            .get(k + 1)
                            .map(|&d| controls_with(decay, bandwidth, d, depth)),
                        fractions
                            .get(m + 1)
                            .map(|&d| controls_with(decay, bandwidth, diffusion, d)),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        assert!(
                            here <= frames_of(reference.tail_at(&longer, TAIL_FLOOR)),
                            "{c:?} -> {longer:?}"
                        );
                    }
                }
            }
        }
    }
    for bad in [
        controls(0.0, 0.0, 1_000.0),
        controls(f64::NAN, 0.0, 1_000.0),
        controls(1.0, 0.0, f64::NAN),
        PlateControls {
            rate: Hz::new(f64::INFINITY),
            ..PlateControls::DEFAULT
        },
    ] {
        assert_eq!(
            reference.tail_at(&bad, TAIL_FLOOR),
            reference.tail_ceiling(TAIL_FLOOR),
            "{bad:?}"
        );
    }
    let x: Vec<f32> = noise(5_000, 11).iter().map(|&v| v as f32).collect();
    let render = |ask: bool| {
        let mut p = fresh_plate::<f32>(RATE, &controls(0.5, 0.1, 5_000.0));
        p.retarget(&controls_with(3.0, 800.0, 0.5, 1.0)).unwrap();
        if ask {
            let _ = p.tail_at(&controls_with(8.0, 10.0, 1.0, 1.0), TAIL_FLOOR);
        }
        run(&mut p, &x, 700)
    };
    assert_eq!(render(true), render(false));
}

/// Diffusion is the lattices' coefficient: every one of the four input diffusers and of the tank's
/// lattices has the paper's coefficient times it (decay diffusion 2 after its `c + 0.15` rule), seen
/// in its impulse response, `-g` at frame 0 and `(1 - g^2) g^(k - 1)` at `k D`; and the network says the
/// same, with the tank's loop at the delays alone when it is zero.
#[test]
fn the_diffusion_is_the_coefficient_of_every_lattice() {
    for diffusion in [0.0, 0.3, 1.0] {
        let plate = fresh_plate::<f64>(
            RATE,
            &PlateControls {
                diffusion: Mix::new(diffusion).unwrap(),
                ..controls(1.8, 0.0, 20_000.0)
            },
        );
        let g2 = diffusion * (plate.taken.gain + 0.15).clamp(0.25, 0.5);
        let mut lattices: Vec<(AllPassFilter<f64>, usize, f64)> = Vec::new();
        for (f, (_, g)) in plate.input.iter().zip(INPUT_DIFFUSERS) {
            lattices.push((f.clone(), f.delay().get(), diffusion * g));
        }
        for h in &plate.halves {
            lattices.push((h.lattice2.clone(), h.lengths[2].get(), g2));
        }
        for (mut filter, d, g) in lattices {
            let h: Vec<f64> = impulse::<f64>(12 * d)
                .into_iter()
                .map(|x| filter.tick(x))
                .collect();
            assert!(
                (h[0] + g).abs() < 1e-14,
                "diffusion {diffusion}, D {d}: {}",
                h[0]
            );
            for k in 1..12 {
                let want = (1.0 - g * g) * g.powi(k as i32 - 1);
                assert!(
                    (h[k * d] - want).abs() < 1e-14,
                    "diffusion {diffusion}, D {d}, k {k}"
                );
            }
        }
        let network = plate.network();
        let Stage::AllPass(diffusers) = &network.stages[0] else {
            panic!("the input diffusers")
        };
        for (a, (_, g)) in diffusers.iter().zip(INPUT_DIFFUSERS) {
            assert!((a.gain.get() - diffusion * g).abs() < 1e-15);
        }
        if diffusion == 0.0 {
            // With no lattice the tank is eight delays and the decay asked is the decay the loop has.
            let Stage::Fdn(tank) = &network.stages[1] else {
                panic!("the tank")
            };
            assert_eq!(tank.lines[0].length.get(), plate.loop_frames);
            assert!((network.rt60()[0].unwrap().get() / 1.8 - 1.0).abs() < 1e-9);
        }
    }
}

/// With no diffusion and no damping the tank is eight delays at the gain `c^4` a trip: the render decays
/// in the time asked, 1.8 s, to the Schroeder curve's own accuracy.
#[test]
fn a_plate_with_no_diffusion_decays_in_the_time_asked() {
    let mut plate = fresh_plate::<f64>(
        RATE,
        &PlateControls {
            diffusion: Mix::DRY,
            ..controls(1.8, 0.0, 20_000.0)
        },
    );
    let (l, _) = run(&mut plate, &impulse(4 * 48_000), 480);
    let t = decay_time(&schroeder_curve(&l), RATE, Db::new(-5.0), Db::new(-35.0)).unwrap();
    assert!((t / 1.8 - 1.0).abs() < 0.03, "{t}");
}

/// The modulation moves the two modulated lattices' delays by `depth` times the excursion, 16 frames at
/// 29761 Hz (25.8 at 48 kHz), in quadrature between the halves, linearly across a chunk; a depth of zero
/// is the unmodulated plate whatever the rate, bit for bit; and the modulation leaves the decay where the
/// network says it is.
#[test]
fn the_modulation_stays_inside_its_excursion_and_leaves_the_decay() {
    let swing = 16.0 * RATE.get() / 29_761.0;
    let mut plate = fresh_plate::<f64>(
        RATE,
        &PlateControls {
            depth: Mix::WET,
            rate: Hz::new(2.0),
            ..controls(1.8, 0.0, 20_000.0)
        },
    );
    let nominal = [
        plate.halves[0].lengths[0].get() as f64,
        plate.halves[1].lengths[0].get() as f64,
    ];
    let (mut peak, mut cross, mut energy) = ([0.0f64; 2], 0.0, 0.0);
    let silence = [0.0f64; CHUNK];
    // One period of the modulation is 0.5 s, 750 chunks at 48 kHz.
    for _ in 0..750 {
        run(&mut plate, &silence, CHUNK);
        let off = [0, 1].map(|h| plate.end[h] - nominal[h]);
        for h in 0..2 {
            assert!(off[h].abs() <= swing + 1e-9, "half {h}: {}", off[h]);
            peak[h] = peak[h].max(off[h].abs());
        }
        cross += off[0] * off[1];
        energy += off[0] * off[0];
    }
    assert!(
        peak.iter().all(|&p| p > 0.99 * swing),
        "{peak:?} of {swing}"
    );
    // A quarter of a turn apart: the product of the two sines has no mean over a period.
    assert!((cross / energy).abs() < 0.02, "{}", cross / energy);

    let x: Vec<f64> = noise(3_000, 14);
    let render = |c: &PlateControls| run(&mut fresh_plate::<f64>(RATE, c), &x, 700);
    let still = controls(1.8, 0.2, 8_000.0);
    assert_eq!(
        render(&still),
        render(&PlateControls {
            rate: Hz::new(4.0),
            ..still
        })
    );
    // The modulation does not touch the loop's gain: the render falls as the network says.
    let mut moving = fresh_plate::<f64>(
        RATE,
        &PlateControls {
            depth: Mix::WET,
            rate: Hz::new(2.0),
            ..controls(1.0, 0.0, 20_000.0)
        },
    );
    let [dc, _] = moving.network().rt60().map(Option::unwrap);
    let (l, _) = run(&mut moving, &impulse(3 * 48_000), 480);
    let t = decay_time(&schroeder_curve(&l), RATE, Db::new(-5.0), Db::new(-35.0)).unwrap();
    assert!(
        t > 0.97 && t < 1.03 * dc.get(),
        "measured {t}, network {dc:?}"
    );
}

/// A value sent every block does not stretch the ramps: the render with the same controls retargeted at
/// every block is the render of one retarget, bit for bit.
#[test]
fn a_value_sent_every_block_converges_as_one_sent_once() {
    let x: Vec<f32> = noise(6_000, 15).iter().map(|&v| v as f32).collect();
    let to = PlateControls {
        diffusion: Mix::new(0.4).unwrap(),
        depth: Mix::new(0.7).unwrap(),
        ..controls(3.0, 0.6, 900.0)
    };
    for block in [32, 96, 480] {
        let render = |every: bool| {
            let mut p = fresh_plate::<f32>(RATE, &controls(0.5, 0.1, 8_000.0));
            p.retarget(&to).unwrap();
            let mut out = (Vec::new(), Vec::new());
            for chunk in x.chunks(block) {
                if every {
                    p.retarget(&to).unwrap();
                }
                let (l, r) = run(&mut p, chunk, block);
                out.0.extend(l);
                out.1.extend(r);
            }
            out
        };
        assert_eq!(render(true), render(false), "blocks of {block}");
    }
}

/// The input's bandwidth low-pass rings on past the tank: a lower bandwidth lengthens the tail, by at
/// least the difference of the two filters' ring-outs to the floor.
#[test]
fn the_bandwidth_filter_adds_its_ring_out_to_the_tail() {
    let plate = fresh_plate::<f64>(RATE, &PlateControls::DEFAULT);
    let tail_at = |hz: f64| {
        let t = plate.tail_at(
            &PlateControls {
                bandwidth: Hz::new(hz),
                ..PlateControls::DEFAULT
            },
            TAIL_FLOOR,
        );
        t.samples().map(|s| s.get()).unwrap()
    };
    let ring_of = |hz: f64| {
        let pole = OnePole::<f64>::from_cutoff(Hz::new(hz), RATE).decay();
        tutti_dsp_section::ring(pole, tutti_dsp_lti::TAIL_FLOOR)
            .to_samples_ceil()
            .get()
    };
    let (open, closed) = (tail_at(20_000.0), tail_at(10.0));
    assert!(ring_of(10.0) > 1_000);
    assert!(closed > open && closed >= ring_of(10.0) - ring_of(20_000.0));
}

/// A frozen plate keeps the energy of what was in its tank: a burst goes in at a 0.3 s decay, the plate is
/// frozen with the input muted, and the tank's energy per window of 16384 frames (a lossless loop of
/// all-passes: the loop `c^4` is one) stays within 5% of the mean's over 60 windows (the render's own spread is 3.4%: the taps see the tank's
/// state through seven reads, which do not sum to its energy window by window); unfrozen, the same
/// plate loses 60 dB in the first window or two.
#[test]
fn a_frozen_tank_keeps_its_energy() {
    let mut plate = fresh_plate::<f64>(RATE, &controls(0.3, 0.4, 8_000.0));
    run(&mut plate, &noise(2_000, 5), 500);
    plate.set_frozen(true);
    plate.jump_to_target();
    assert!(plate.is_frozen());
    let window = 16_384;
    let (l, r) = run(&mut plate, &vec![0.0; 60 * window], 4_096);
    let energy = |k: usize| -> f64 {
        l[k * window..(k + 1) * window]
            .iter()
            .chain(&r[k * window..(k + 1) * window])
            .map(|y| y * y)
            .sum()
    };
    let mean = (0..60).map(energy).sum::<f64>() / 60.0;
    assert!(mean > 0.1, "the frozen tank sounds: {mean}");
    for k in 0..60 {
        assert!(
            (energy(k) / mean - 1.0).abs() < 0.05,
            "window {k}: {}",
            energy(k) / mean
        );
    }
}

/// While frozen the input is muted (noise fed in changes no bit), the tail is unbounded in `tail` and
/// `tail_at`, and a thaw returns the tail of the controls kept and lets the tank fall.
#[test]
fn a_frozen_plate_mutes_its_input_and_a_thaw_restores_it() {
    let prepare = || {
        let mut p = fresh_plate::<f64>(RATE, &controls(0.4, 0.2, 12_000.0));
        run(&mut p, &noise(1_000, 2), 500);
        p.set_frozen(true);
        p.jump_to_target();
        p
    };
    let more = noise(6_000, 3);
    assert_eq!(
        run(&mut prepare(), &more, 500),
        run(&mut prepare(), &vec![0.0; more.len()], 500)
    );
    let mut p = prepare();
    assert_eq!(p.tail(TAIL_FLOOR), Tail::Unbounded);
    assert_eq!(
        p.tail_at(&controls(0.4, 0.2, 12_000.0), TAIL_FLOOR),
        Tail::Unbounded
    );
    // A frame run frozen mixes what the tank holds.
    run(&mut p, &more[..500], 500);
    p.retarget(&controls(0.3, 0.2, 12_000.0)).unwrap();
    p.set_frozen(false);
    p.jump_to_target();
    // What the lossless tank mixed has no figure; silenced, the figure is that of the controls.
    assert_eq!(p.tail(TAIL_FLOOR), Tail::Unknown);
    let mut silenced = p.clone();
    silenced.reset();
    assert_eq!(
        silenced.tail(TAIL_FLOOR),
        fresh_plate::<f64>(RATE, &controls(0.3, 0.2, 12_000.0)).tail(TAIL_FLOOR)
    );
    let (l, r) = run(&mut p, &vec![0.0; 3 * 48_000], 4_800);
    let energy = |from: usize, to: usize| -> f64 {
        l[from..to].iter().chain(&r[from..to]).map(|y| y * y).sum()
    };
    assert!(energy(120_000, 132_000) < 1e-3 * energy(0, 12_000));
    p.reset();
    let (l, _) = run(&mut p, &impulse(4_000), 500);
    assert!(l.iter().any(|&y| y != 0.0), "the input is heard again");
}

/// A render as bits, so that a NaN or a signed zero differs from another.
fn bits((l, r): &(Vec<f32>, Vec<f32>)) -> Vec<u32> {
    l.iter().chain(r).map(|y| y.to_bits()).collect()
}

/// `advance(n)` leaves the plate where `n` frames of silent input leave it, bit for bit: the next
/// block is the same as after the silence, from every place in a chunk, with the controls moving (the
/// ramps and a modulation that is on), and two advances are one. A plate that is not advanced past
/// 4,000 frames renders differently.
#[test]
fn advance_is_running_silence_bit_for_bit() {
    let aim = PlateControls {
        diffusion: Mix::new(0.7).unwrap(),
        depth: Mix::new(0.9).unwrap(),
        rate: Hz::new(2.5),
        ..controls(0.6, 0.3, 4_000.0)
    };
    let x: Vec<f32> = noise(6_000, 5).iter().map(|&v| v as f32).collect();
    for lead in [0, 17, 32, 45] {
        for n in [0, 1, 31, 32, 33, 95, 96, 97, 640, 1_000, 4_000, 20_001] {
            let mut ran = fresh_plate::<f32>(RATE, &controls(1.5, 0.1, 20_000.0));
            ran.retarget(&aim).unwrap();
            run(&mut ran, &vec![0.0; lead], 480);
            let (mut jumped, mut split, mut idle) = (ran.clone(), ran.clone(), ran.clone());
            run(&mut ran, &vec![0.0; n], 480);
            jumped.advance(Samples::new(n));
            let part = n / 3;
            split.advance(Samples::new(part));
            split.advance(Samples::new(n - part));
            let want = bits(&run(&mut ran, &x, 480));
            let what = format!("lead {lead}, {n} frames");
            assert_eq!(bits(&run(&mut jumped, &x, 480)), want, "{what}");
            assert_eq!(bits(&run(&mut split, &x, 480)), want, "{what}, in two");
            if n >= 4_000 {
                assert_ne!(bits(&run(&mut idle, &x, 480)), want, "{what}: not advanced");
            }
        }
    }
}

/// `retarget_clamped` takes what `retarget` refuses as the controls the rules name: a decay at or under
/// zero, `-inf` or NaN is 50 ms, one past the layout's `MaxDecay` or `+inf` is that; a bandwidth that
/// is NaN is 0.9 of Nyquist and one at infinity is clamped as any other; a rate that is NaN is 0.05 Hz.
/// What `retarget` takes is taken as it does.
#[test]
fn retarget_clamped_moves_what_retarget_refuses_into_range() {
    let top = MaxDecay::DEFAULT.get().get();
    let say = |c: &PlateControls| {
        let mut p = fresh_plate::<f32>(RATE, &PlateControls::DEFAULT);
        p.retarget_clamped(c);
        format!("{:?} {:?} {:?}", p.taken, p.decay, p.band)
    };
    let valid = |c: &PlateControls| {
        let mut p = fresh_plate::<f32>(RATE, &PlateControls::DEFAULT);
        p.retarget(c).unwrap();
        format!("{:?} {:?} {:?}", p.taken, p.decay, p.band)
    };
    let with = |decay: f64, bandwidth: f64, rate: f64| PlateControls {
        decay: Some(Seconds::new(decay)),
        bandwidth: Hz::new(bandwidth),
        rate: Hz::new(rate),
        ..PlateControls::DEFAULT
    };
    let base = PlateControls::DEFAULT;
    let (band, rate) = (base.bandwidth.get(), base.rate.get());
    for (asked, taken) in [
        (with(0.0, band, rate), with(0.05, band, rate)),
        (with(-3.0, band, rate), with(0.05, band, rate)),
        (with(f64::NEG_INFINITY, band, rate), with(0.05, band, rate)),
        (with(f64::NAN, band, rate), with(0.05, band, rate)),
        (with(f64::INFINITY, band, rate), with(top, band, rate)),
        (with(1.0, f64::NAN, rate), with(1.0, 1e9, rate)),
        (with(1.0, f64::INFINITY, rate), with(1.0, 1e9, rate)),
        (with(1.0, f64::NEG_INFINITY, rate), with(1.0, 10.0, rate)),
        (with(1.0, band, f64::NAN), with(1.0, band, 0.05)),
        (with(1.0, band, f64::INFINITY), with(1.0, band, 5.0)),
        (with(1.0, band, f64::NEG_INFINITY), with(1.0, band, 0.05)),
    ] {
        let mut checked = fresh_plate::<f32>(RATE, &PlateControls::DEFAULT);
        assert!(checked.retarget(&asked).is_err(), "{asked:?} is refused");
        assert_eq!(say(&asked), valid(&taken), "{asked:?}");
    }
    assert_eq!(say(&with(1e9, band, rate)), valid(&with(top, band, rate)));
    for c in [
        PlateControls::DEFAULT,
        PlateControls {
            decay: None,
            ..PlateControls::DEFAULT
        },
        controls(3.0, 0.6, 800.0),
    ] {
        assert_eq!(say(&c), valid(&c), "{c:?}");
    }
}

/// A floor twice as deep takes more frames, and the tail follows the decay: a plate of a short decay
/// states a shorter tail than one of a long decay, none of the tails falls as the decay or the
/// damping rises, and a short decay's is under the figure of the trips of the group delay, which
/// ignored the decay.
#[test]
fn the_tail_follows_the_decay_and_the_floor() {
    let deep = Db::new(-120.0);
    for floor in [TAIL_FLOOR, deep] {
        let tail = |decay: f64, damping: f64| {
            frames_of(fresh_plate::<f32>(RATE, &controls(decay, damping, 20_000.0)).tail(floor))
        };
        for damping in [0.0, 0.3, 1.0] {
            let tails = [0.05, 0.3, 0.6, 1.0, 2.0, 4.0, 8.0].map(|d| tail(d, damping));
            assert!(tails.windows(2).all(|w| w[0] <= w[1]), "{tails:?}");
            // The tail of 50 ms is under a fifth of the longest, where a plate that ignored the decay
            // would be nearly the same.
            assert!(tails[0] * 5 < tails[6], "{floor:?}: {tails:?}");
        }
        for decay in [0.05, 0.6, 8.0] {
            let tails = [0.0, 0.2, 0.6, 1.0].map(|d| tail(decay, d));
            assert!(tails.windows(2).all(|w| w[0] <= w[1]), "{tails:?}");
        }
        // The input diffusers, the tank's trips of the group delay and the bandwidth's ring: the figure
        // that ignored the decay, which the bound is under by a fifth for a decay of 50 ms.
        let plate = fresh_plate::<f32>(RATE, &controls(0.05, 0.0, 20_000.0));
        let c = plate.taken.gain;
        let chain: usize = INPUT_DIFFUSERS
            .iter()
            .map(|&(n, g)| first_echoes(scaled(n, RATE).get() as f64, g, floor).get())
            .sum();
        let tank = first_echoes(plate.effective_loop(c, 1.0, 0.0) as f64, c.powi(4), floor);
        let input = ring(plate.taken.band, floor).to_samples_ceil().get();
        let trips = chain + tank.get() + input;
        assert!(
            5 * tail(0.05, 0.0) < 4 * trips,
            "{floor:?}: {} of {trips}",
            tail(0.05, 0.0)
        );
    }
    let plate = fresh_plate::<f32>(RATE, &PlateControls::DEFAULT);
    let (shallow, long) = (
        frames_of(plate.tail(TAIL_FLOOR)),
        frames_of(plate.tail(deep)),
    );
    assert!(shallow < long && long < 2 * shallow, "{shallow} {long}");
    assert_eq!(
        plate.tail_at(&PlateControls::DEFAULT, deep),
        plate.tail(deep)
    );
    assert!(frames_of(plate.tail_ceiling(deep)) >= long);
}

/// The frames past `input` that `plate` rings until each of `floors` under the input's peak, rendered
/// with `silence` frames of silence after it.
fn ring_out(
    plate: &mut PlateReverb<f64>,
    input: &[f64],
    silence: usize,
    floors: [Db; 2],
) -> [usize; 2] {
    plate.reset();
    let mut x = input.to_vec();
    x.resize(input.len() + silence, 0.0);
    let (l, r) = run(plate, &x, 4_800);
    let peak = input.iter().fold(0.0f64, |m, y| m.max(y.abs()));
    floors.map(|floor| {
        let above = peak * floor.to_amplitude().get();
        let last = (0..x.len())
            .rev()
            .find(|&n| l[n].abs() > above || r[n].abs() > above);
        last.map_or(0, |n| (n + 1).saturating_sub(input.len()))
    })
}

/// The longest ring-out of an impulse, a noise burst and a step, to each of `floors`; `silence` is
/// how long to render after each.
fn longest_ring(plate: &mut PlateReverb<f64>, silence: usize, floors: [Db; 2]) -> [usize; 2] {
    let burst = 6 * plate.loop_frames / 5;
    [impulse(1), noise(burst, 0x7a11), vec![1.0; burst]]
        .iter()
        .map(|input| ring_out(plate, input, silence, floors))
        .fold([0, 0], |a, b| [a[0].max(b[0]), a[1].max(b[1])])
}

/// The declared tail to `-60` and `-120` dB covers the longest ring-out of an impulse, a noise burst and a
/// step, measured from the input's peak, and is near it for a short decay: the three rates (the
/// lengths scale with the rate) at a decay of 50 ms, undamped and fully damped, state under 2.55 times
/// the measured ring-out at -60 dB and under 1.9 times at -120 dB. The first pass through the diffusers
/// and the tank is that ring-out; the bound is a sum over each tap's path, and the sum of the
/// absolute values of the factors' impulse responses is as far down as a bound that multiplies the
/// factors goes (the figure is 2.45 and 1.84 at most), so 1.5 times is out of its reach. The longer
/// decays are the sign-matched test's, and the tone tests'.
#[test]
fn the_declared_tail_covers_the_ring_out_and_is_near_it() {
    let floors = [TAIL_FLOOR, Db::new(-120.0)];
    for rate in [44_100.0, 48_000.0, 96_000.0] {
        let rate = SampleRate::new(rate).unwrap();
        for damping in [0.0, 1.0] {
            let c = controls(0.05, damping, 20_000.0);
            let mut plate = fresh_plate::<f64>(rate, &c);
            let stated = floors.map(|floor| frames_of(plate.tail(floor)));
            let measured = longest_ring(&mut plate, stated[1] + 4_800, floors);
            for k in 0..2 {
                let ratio = stated[k] as f64 / measured[k] as f64;
                let what = format!(
                    "{rate:?} damping {damping} {:?}: stated {} measured {}",
                    floors[k], stated[k], measured[k]
                );
                assert!(ratio >= 1.0, "{what}: the tail is short");
                assert!(ratio < [2.55, 1.9][k], "{what}: ratio {ratio}");
            }
        }
    }
}

/// The input that rings longest past the tail is the one whose sign follows the response backwards:
/// each frame of it adds to the output at one frame, so that frame holds the whole sum of the
/// response's absolute values past the tail. With the input's peak at 1 that frame is under the floor
/// for every decay, at both floors, with and without the modulation.
#[test]
fn the_declared_tail_covers_an_input_signed_to_ring_longest() {
    let floors = [TAIL_FLOOR, Db::new(-120.0)];
    let rate = SampleRate::new(8_000.0).unwrap();
    for (decay, damping, depth) in [
        (2.0, 0.0, 0.0),
        (4.0, 0.5, 0.0),
        (8.0, 0.0, 0.0),
        (2.0, 0.0, 1.0),
    ] {
        let c = PlateControls {
            depth: Mix::new(depth).unwrap(),
            ..controls(decay, damping, 20_000.0)
        };
        let mut plate = fresh_plate::<f64>(rate, &c);
        let stated = floors.map(|floor| frames_of(plate.tail(floor)));
        let mut impulse_in = vec![0.0; 2 * stated[1] + 1];
        impulse_in[0] = 1.0;
        let h = run(&mut plate, &impulse_in, 4_800);
        let h = [h.0, h.1];
        for k in 0..2 {
            let past = |h: &[f64]| h[stated[k] + 1..].iter().map(|v| v.abs()).sum::<f64>();
            let side = usize::from(past(&h[1]) > past(&h[0]));
            // The input of `stated` frames, signed as the response reversed.
            let length = stated[k];
            let x: Vec<f64> = (0..length)
                .map(|j| h[side][length + stated[k] - j].signum())
                .collect();
            plate.reset();
            let mut x_out = x.clone();
            x_out.resize(length + stated[k] + 2_000, 0.0);
            let (l, r) = run(&mut plate, &x_out, 4_800);
            assert_tail_covers(
                &format!(
                    "decay {decay} damping {damping} depth {depth} {:?}",
                    floors[k]
                ),
                &x,
                stated[k],
                floors[k],
                &[&l, &r],
            );
        }
    }
}

/// The tail never falls as the decay or the damping rises, at each rate and floor, over a fine grid of
/// both.
#[test]
fn the_tail_never_falls_as_the_decay_or_the_damping_rises() {
    let decays = [0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 4.0, 8.0];
    let dampings = [0.0, 0.2, 0.5, 0.8, 1.0];
    for rate in [44_100.0, 48_000.0, 96_000.0] {
        let rate = SampleRate::new(rate).unwrap();
        for floor in [TAIL_FLOOR, Db::new(-120.0)] {
            let tail = |decay: f64, damping: f64| {
                frames_of(fresh_plate::<f32>(rate, &controls(decay, damping, 20_000.0)).tail(floor))
            };
            for damping in dampings {
                let tails = decays.map(|d| tail(d, damping));
                assert!(
                    tails.windows(2).all(|w| w[0] <= w[1]),
                    "{rate:?} {floor:?} {damping}: {tails:?}"
                );
            }
            for decay in decays {
                let tails = dampings.map(|d| tail(decay, d));
                assert!(
                    tails.windows(2).all(|w| w[0] <= w[1]),
                    "{rate:?} {floor:?} {decay}: {tails:?}"
                );
            }
        }
    }
}

/// The path bound computed so far on this thread.
fn bound_computations() -> usize {
    PATH_BOUND_COMPUTATIONS.with(Cell::get)
}

/// What `tail` answers with nothing remembered; the count of bound computations does not see it.
fn fresh_tail<F: Float>(plate: &PlateReverb<F>, floor: Db) -> Tail {
    let fresh = plate.clone();
    fresh.memo.set(None);
    let computations = bound_computations();
    let tail = fresh.tail(floor);
    PATH_BOUND_COMPUTATIONS.with(|count| count.set(computations));
    tail
}

/// A repeated `tail` over the same controls, ramps and floor computes the path bound once, a
/// changed floor or control computes it again, and a ramp that moves toward a fixed target does not
/// change what is asked until it arrives. The memo changes no answer: each is the one a plate with
/// nothing remembered gives, bit for bit.
#[test]
fn a_tail_asked_again_computes_the_bound_once() {
    let mut plate = fresh_plate::<f64>(RATE, &controls(3.0, 0.6, 2000.0));
    let before = bound_computations();
    let first = plate.tail(TAIL_FLOOR);
    for _ in 0..1_000 {
        assert_eq!(plate.tail(TAIL_FLOOR), first);
    }
    assert_eq!(bound_computations() - before, 1);
    assert_eq!(first, fresh_tail(&plate, TAIL_FLOOR));

    // Another floor is another question.
    let before = bound_computations();
    for floor in [Db::new(-60.0), Db::new(-90.0), Db::new(-60.0)] {
        assert_eq!(plate.tail(floor), fresh_tail(&plate, floor));
    }
    assert!(bound_computations() - before >= 2);

    // Every control moves to a shorter tail (the decay and the damping fall, the bandwidth rises): the ramps take 20 ms, and the tail is what the plate left until they arrive.
    let before_ramp = plate.tail(TAIL_FLOOR);
    plate.retarget(&controls(1.0, 0.3, 8000.0)).unwrap();
    let before = bound_computations();
    let silence = vec![0.0f64; 64];
    let mut moving = 0;
    while plate.decay.is_moving() || plate.damping.is_moving() || plate.band.is_moving() {
        moving += 1;
        assert_eq!(plate.tail(TAIL_FLOOR), before_ramp);
        assert_eq!(plate.tail(TAIL_FLOOR), fresh_tail(&plate, TAIL_FLOOR));
        run(&mut plate, &silence, 64);
        assert!(moving < 10_000);
    }
    assert!(moving > 1);
    assert_eq!(
        bound_computations() - before,
        0,
        "the ramp moved and the bound did not run"
    );
    let arrived = plate.tail(TAIL_FLOOR);
    assert_eq!(arrived, fresh_tail(&plate, TAIL_FLOOR));
    assert_eq!(
        bound_computations() - before,
        1,
        "the arrival is one more question"
    );
    assert!(frames_of(arrived) < frames_of(before_ramp));
    assert_eq!(
        arrived,
        fresh_plate::<f64>(RATE, &controls(1.0, 0.3, 8000.0)).tail(TAIL_FLOOR)
    );

    // Every control moves to a longer tail: the target is what counts from the first frame.
    plate.retarget(&controls(4.0, 0.5, 1000.0)).unwrap();
    let rising = plate.tail(TAIL_FLOOR);
    assert_eq!(rising, fresh_tail(&plate, TAIL_FLOOR));
    run(&mut plate, &silence, 64);
    assert_eq!(plate.tail(TAIL_FLOOR), rising);
    plate.set_frozen(true);
    assert_eq!(plate.tail(TAIL_FLOOR), Tail::Unbounded);
    plate.set_frozen(false);
    plate.jump_to_target();
    assert_eq!(
        plate.tail(TAIL_FLOOR),
        fresh_plate::<f64>(RATE, &controls(4.0, 0.5, 1000.0)).tail(TAIL_FLOOR)
    );
}

/// `plate` fed `burst` frames of noise and then silence in blocks of 480 frames: the frames of silence
/// until [`PlateReverb::is_at_rest`], which it is not at the burst's end. `None` if it is not within
/// `limit`.
fn frames_to_rest(plate: &mut PlateReverb<f32>, burst: usize, limit: usize) -> Option<usize> {
    let x: Vec<f32> = noise(burst, 21).iter().map(|&v| v as f32).collect();
    run(plate, &x, 480);
    assert!(!plate.is_at_rest());
    let silence = vec![0.0f32; 480];
    for blocks in 0..=limit / 480 {
        if plate.is_at_rest() {
            return Some(blocks * 480);
        }
        let (l, r) = run(plate, &silence, 480);
        assert!(l.iter().chain(&r).all(|y| y.is_finite()));
    }
    None
}

/// The layout's longest decay, 2 s, with the damping at 0 (the slowest loop) and both lattices
/// modulated at the fastest rate and the full depth.
fn longest_decay_modulated() -> (PlateLayout, PlateControls) {
    let top = MaxDecay::new(Seconds::new(2.0)).unwrap();
    let aim = PlateControls {
        depth: Mix::new(1.0).unwrap(),
        rate: Hz::new(5.0),
        ..controls(top.get().get(), 0.0, 20_000.0)
    };
    (PlateLayout::new(top), aim)
}

/// At its longest decay with the lattices modulated at 5 Hz and a depth of 1, a plate comes to rest
/// after the sound stops: the slowest frequency falls 60 dB in 1.75 decay times, so from a full-scale
/// burst to the level of `negligible()` (1e-19, 380 dB under full scale) takes 380 / 60 * 1.75 decay
/// times, a quarter more for the loop's own gain over the input's and the burst's, and the loop to
/// empty. At 8 kHz with the decay of 2 s that is 6.33 * 1.75 * 2 * 1.25 * 8000 + 2 loop frames (about
/// 27.7 s of silence); the figure is the same in decay times at 48 kHz.
#[test]
fn a_plate_at_its_longest_decay_with_modulation_comes_to_rest() {
    flush_denormals::with_no_denormals(|| {
        let rate = SampleRate::new(8_000.0).unwrap();
        let (layout, aim) = longest_decay_modulated();
        let mut plate = PlateReverb::<f32>::new(&layout, rate);
        plate.retarget(&aim).unwrap();
        plate.jump_to_target();
        assert!(plate.is_at_rest(), "a new plate");
        let limit =
            (380.0 / 60.0 * 1.75 * 2.0 * 1.25 * rate.get()) as usize + 2 * plate.loop_frames;
        let landed = frames_to_rest(&mut plate, 2_000, limit);
        assert!(landed.is_some(), "not at rest in {limit} frames");
        // At rest silence stays silence, to the bit, and the state stays 0.
        let (l, r) = run(&mut plate, &vec![0.0f32; 4_800], 480);
        assert!(l.iter().chain(&r).all(|y| y.to_bits() == 0));
        assert!(plate.is_at_rest());
        // Sound makes it not at rest and reset makes it at rest again.
        run(&mut plate, &[1.0f32; 64], 64);
        assert!(!plate.is_at_rest());
        plate.reset();
        assert!(plate.is_at_rest());
    });
}

/// A plate that skipped the silence after it came to rest (`advance` by the frames, the lines and
/// filters untouched) renders a sound that returns to the bit what one that ran the silence renders,
/// with the lattices modulated, the controls moving and the silence not a whole count of chunks.
#[test]
fn a_plate_that_skipped_its_rest_renders_the_bits_of_one_that_ran_it() {
    flush_denormals::with_no_denormals(|| {
        let rate = SampleRate::new(8_000.0).unwrap();
        let top = MaxDecay::new(Seconds::new(0.5)).unwrap();
        let layout = PlateLayout::new(top);
        let aim = PlateControls {
            depth: Mix::new(1.0).unwrap(),
            rate: Hz::new(3.0),
            ..controls(0.5, 0.2, 3_000.0)
        };
        let fresh_plate = || {
            let mut p = PlateReverb::<f32>::new(&layout, rate);
            p.retarget(&aim).unwrap();
            p.jump_to_target();
            p
        };
        let burst: Vec<f32> = noise(700, 5).iter().map(|&v| v as f32).collect();
        let again: Vec<f32> = noise(3_000, 6).iter().map(|&v| v as f32).collect();
        // A new control reaches the skipped one as it reaches the other.
        let c2 = PlateControls {
            depth: Mix::new(0.5).unwrap(),
            ..controls(0.3, 0.6, 1_000.0)
        };
        let (mut ran, mut skipped) = (fresh_plate(), fresh_plate());
        for p in [&mut ran, &mut skipped] {
            run(p, &burst, 480);
        }
        let silence = 100_000 + 17;
        let mut at_rest = None;
        for done in (0..silence).step_by(32) {
            if skipped.is_at_rest() {
                at_rest = Some(done);
                break;
            }
            run(&mut skipped, &[0.0f32; 32], 32);
        }
        let at_rest = at_rest.expect("it comes to rest");
        assert!(at_rest < silence);
        run(&mut ran, &vec![0.0f32; silence], 480);
        assert!(ran.is_at_rest());
        skipped.advance(Samples::new(silence - at_rest));
        for p in [&mut ran, &mut skipped] {
            p.retarget(&c2).unwrap();
        }
        let want = bits(&run(&mut ran, &again, 480));
        assert_eq!(bits(&run(&mut skipped, &again, 480)), want);
        assert!(want.iter().any(|&b| f32::from_bits(b) != 0.0), "it sounds");
    });
}

/// Each state the next frame reads, alone, makes a plate not at rest: the bandwidth filter, the four
/// input diffusers, and each half's two lattices, two delays and damping.
#[test]
fn any_one_state_of_a_plate_with_sound_in_it_is_not_at_rest() {
    let at_rest = fresh_plate::<f32>(RATE, &controls(1.0, 0.2, 10_000.0));
    assert!(at_rest.is_at_rest());
    let mut p = at_rest.clone();
    p.bandwidth = OnePoleState::new(1e-3);
    assert!(!p.is_at_rest(), "the bandwidth filter");
    for i in 0..at_rest.input.len() {
        let mut p = at_rest.clone();
        p.input[i].tick(1.0);
        assert!(!p.is_at_rest(), "input diffuser {i}");
    }
    for h in 0..2 {
        let mut p = at_rest.clone();
        p.halves[h].lattice1.tick(1.0);
        assert!(!p.is_at_rest(), "lattice 1 of half {h}");
        let mut p = at_rest.clone();
        p.halves[h].lattice2.tick(1.0);
        assert!(!p.is_at_rest(), "lattice 2 of half {h}");
        let mut p = at_rest.clone();
        p.halves[h].delay1.push(1.0);
        assert!(!p.is_at_rest(), "delay 1 of half {h}");
        let mut p = at_rest.clone();
        p.halves[h].delay2.push(1.0);
        assert!(!p.is_at_rest(), "delay 2 of half {h}");
        let mut p = at_rest.clone();
        p.halves[h].damped = OnePoleState::new(1e-3);
        assert!(!p.is_at_rest(), "damping of half {h}");
    }
}

/// The fraction of a cycle a modulation of `ten_thousandths / 10_000` Hz at `rate` frames a second
/// is at after `chunks` chunks of 32 frames, in integers, so with no rounding but the last division.
fn exact_phase(chunks: u64, ten_thousandths: u64, rate: u64) -> f64 {
    let cycle = u128::from(rate) * 10_000;
    let into = u128::from(chunks) * u128::from(ten_thousandths) * 32 % cycle;
    into as f64 / cycle as f64
}

/// How far apart two places in a cycle are, in cycles.
fn apart(a: f64, b: f64) -> f64 {
    let d = (a - b).abs();
    d.min(1.0 - d)
}

/// A plate at `rate`, modulated at `sweep` Hz to the full depth.
fn swept(rate: u64, sweep: f64) -> PlateReverb<f64> {
    let c = PlateControls {
        depth: Mix::new(1.0).unwrap(),
        rate: Hz::new(sweep),
        ..controls(1.5, 0.3, 8_000.0)
    };
    fresh_plate(SampleRate::new(rate as f64).unwrap(), &c)
}

/// The words of a plate that the frames move by themselves, as bits.
fn places(p: &PlateReverb<f64>) -> (u64, [u64; 4]) {
    let [a, b] = p.start;
    let [c, d] = p.end;
    (p.phase.get(), [a, b, c, d].map(f64::to_bits))
}

/// Over 2^20 + 7 frames, with the controls' ramps and the modulation in flight, one `advance` leaves the
/// phase, the read spans and the next block with the bits that running the silence leaves.
#[test]
fn advance_is_running_a_long_silence_bit_for_bit() {
    let aim = PlateControls {
        diffusion: Mix::new(0.7).unwrap(),
        depth: Mix::new(0.9).unwrap(),
        rate: Hz::new(1.2345),
        ..controls(0.6, 0.3, 4_000.0)
    };
    let mut ran = swept(48_000, 0.7);
    ran.retarget(&aim).unwrap();
    let mut jumped = ran.clone();
    let n = (1 << 20) + 7;
    run(&mut ran, &vec![0.0; n], 4_096);
    jumped.advance(Samples::new(n));
    assert_eq!(places(&jumped), places(&ran));
    let x = noise(6_000, 5);
    let word = |(l, r): (Vec<f64>, Vec<f64>)| -> Vec<u64> {
        l.iter().chain(&r).map(|y| y.to_bits()).collect()
    };
    assert_eq!(
        word(run(&mut jumped, &x, 480)),
        word(run(&mut ran, &x, 480))
    );
}

/// An hour and 2^40 chunks on, `advance` leaves the phase where the chunks taken one at a time leave it,
/// bit for bit, and within the stated `1e-5` cycles of the exact one.
#[test]
fn advance_places_the_modulation_by_the_count_of_chunks() {
    for (rate, sweep) in [(48_000, 12_345_u64), (8_000, 47_000)] {
        let hz = sweep as f64 / 10_000.0;
        let n = 172_800_000;
        let mut jumped = swept(rate, hz);
        let mut stepped = jumped.clone();
        jumped.advance(Samples::new(n));
        for _ in 0..n / CHUNK {
            stepped.drift(1);
        }
        assert_eq!(jumped.phase, stepped.phase, "{rate}");
        for chunks in [(n / CHUNK) as u64, 1 << 40] {
            let mut p = swept(rate, hz);
            p.advance(Samples::new(chunks as usize * CHUNK));
            let at = <f64 as Real>::from_phase(p.phase);
            let far = apart(at, exact_phase(chunks, sweep, rate));
            assert!(far < 1e-5, "{rate}, {chunks} chunks: {far} cycles");
        }
    }
}

/// A new modulation rate goes on from the phase the old one reached: the chunks after it add its
/// step, run or skipped.
#[test]
fn a_new_modulation_rate_keeps_the_phase() {
    let mut p = swept(48_000, 0.7);
    p.advance(Samples::new(1_000 * CHUNK));
    let turns = |from: RunningPhase, to: RunningPhase| {
        to.get().wrapping_sub(from.get()) as f64 / 18_446_744_073_709_551_616.0
    };
    let before = p.phase;
    p.retarget(&PlateControls {
        rate: Hz::new(4.0),
        ..PlateControls::DEFAULT
    })
    .unwrap();
    assert_eq!(p.phase, before);
    run(&mut p, &[0.0; CHUNK], CHUNK);
    assert!((turns(before, p.phase) - 4.0 * 32.0 / 48_000.0).abs() < 1e-15);
    let before = p.phase;
    p.advance(Samples::new(100 * CHUNK));
    assert!((turns(before, p.phase) - 100.0 * 4.0 * 32.0 / 48_000.0).abs() < 1e-13);
}

/// `advance` takes constant time: half of every frame count there is comes back, which a walk of the
/// chunks would not.
#[test]
fn advance_of_any_count_returns() {
    let mut p = swept(48_000, 1.0);
    p.retarget(&controls(0.4, 0.2, 4_000.0)).unwrap();
    p.advance(Samples::new(usize::MAX / 2));
    p.advance(Samples::new(usize::MAX / 2));
}

/// `reset` clears the signal and ends the ramps: a reverb that ran sound, was reset and skipped is
/// one that ran as many frames of silence and jumped to its target where the reset fell, bit for
/// bit, wherever in a chunk that is.
#[test]
fn reset_keeps_the_frames_the_chunks_fall_on() {
    let x: Vec<f64> = noise(3_000, 6).to_vec();
    for (sound, skipped) in [(17, 0), (61, 5), (17, 43), (61, 3_001)] {
        let modulated = |decay, damping, bandwidth| PlateControls {
            depth: Mix::WET,
            rate: Hz::new(2.0),
            ..controls(decay, damping, bandwidth)
        };
        let moving = || {
            let mut r = fresh_plate::<f64>(RATE, &modulated(2.0, 0.2, 10_000.0));
            r.retarget(&modulated(0.5, 0.6, 4_000.0))
                .unwrap_or_else(|_| panic!("the controls"));
            r
        };
        let mut ran = moving();
        run(&mut ran, &vec![0.0; sound], 480);
        ran.jump_to_target();
        run(&mut ran, &vec![0.0; skipped], 480);
        let mut reset = moving();
        run(&mut reset, &x[..sound], 480);
        reset.reset();
        reset.advance(Samples::new(skipped));
        assert_eq!(
            run(&mut reset, &x, 480),
            run(&mut ran, &x, 480),
            "{sound} {skipped}"
        );
    }
}

/// The tank filled at a long decay is still full when the decay is made short, so the figure after
/// the ramp still counts from the long one, until it is silent. With no diffusion the figure of 0.3
/// s alone is a quarter short of the ring-out of what 60 s left.
#[test]
fn the_tail_counts_what_an_earlier_longer_decay_left_in_the_tank() {
    let layout = PlateLayout::new(MaxDecay::new(Seconds::new(60.0)).unwrap());
    let with = |decay: f64, damping: f64| PlateControls {
        diffusion: Mix::DRY,
        depth: Mix::DRY,
        ..controls(decay, damping, 20_000.0)
    };
    for (from, to) in [
        (with(60.0, 0.0), with(0.3, 0.0)),
        (with(3.0, 0.8), with(0.3, 0.0)),
    ] {
        let mut plate = PlateReverb::<f64>::new(&layout, RATE);
        plate.retarget(&from).unwrap();
        plate.jump_to_target();
        run(&mut plate, &vec![1.0; 2_800_000], 512);
        let before = FLOORS.map(|floor| plate.tail(floor));
        plate.retarget(&to).unwrap();
        run(&mut plate, &[1.0; 2_000], 512);
        let stated = FLOORS.map(|floor| plate.tail(floor));
        assert_covers("decay", stated, |x| {
            let (l, r) = run(&mut plate, x, 512);
            vec![l, r]
        });
        assert_eq!(stated, before);
        let mut fresh = PlateReverb::<f64>::new(&layout, RATE);
        fresh.retarget(&to).unwrap();
        fresh.jump_to_target();
        // Fed at the long decay again, then one block of silence at whose end the tank is at
        // rest; then input again.
        plate.retarget(&from).unwrap();
        run(&mut plate, &[1.0; 4_000], 512);
        plate.retarget(&to).unwrap();
        flush_denormals::with_no_denormals(|| {
            run(&mut plate, &vec![0.0; 2_000_000], 2_000_000);
        });
        assert!(plate.is_at_rest());
        assert_eq!(plate.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
        run(&mut plate, &[1.0; 8], 8);
        assert_eq!(plate.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
    }
}

/// The rms of the left output in the first and the last five seconds of thirty of silence, after a
/// second of a full-scale 440 Hz sine, with the diffusion switched between 0 and 1 every `every`
/// blocks of 256 frames.
fn rms_with_the_diffusion_switching(every: usize, frozen: bool) -> (f64, f64) {
    const BLOCK: usize = 256;
    let base = PlateControls {
        depth: Mix::DRY,
        ..controls(60.0, 0.0, 20_000.0)
    };
    let layout = PlateLayout::new(MaxDecay::new(Seconds::new(60.0)).unwrap());
    let mut plate = PlateReverb::<f32>::new(&layout, RATE);
    plate.retarget(&base).unwrap();
    plate.jump_to_target();
    let feed: Vec<f32> = (0..48_000)
        .map(|n| (std::f64::consts::TAU * 440.0 * f64::from(n) / 48_000.0).sin() as f32)
        .collect();
    run(&mut plate, &feed, BLOCK);
    plate.set_frozen(frozen);
    let window = 5 * 48_000 / BLOCK;
    let silence = vec![0.0f32; BLOCK];
    let mut sums = [0.0f64; 6];
    for block in 0..6 * window {
        let diffusion = if (block / every).is_multiple_of(2) {
            Mix::DRY
        } else {
            Mix::WET
        };
        plate
            .retarget(&PlateControls { diffusion, ..base })
            .unwrap();
        let (left, _) = run(&mut plate, &silence, BLOCK);
        sums[block / window] += left.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    }
    let rms = |sum: f64| (sum / (window * BLOCK) as f64).sqrt();
    (rms(sums[0]), rms(sums[5]))
}

/// Moving the diffusion moves the coefficient of every lattice, and passive lattices make no energy
/// of it: the tank of a long decay still falls, and a frozen tank stays at its level.
#[test]
fn switching_the_diffusion_does_not_make_the_tank_grow() {
    let (first, last) = rms_with_the_diffusion_switching(8, false);
    assert!(last < first, "decaying: {first} then {last}");
    let (first, last) = rms_with_the_diffusion_switching(40, true);
    assert!(
        last < 1.5 * first && last > 0.5 * first,
        "frozen: {first} then {last}"
    );
}
