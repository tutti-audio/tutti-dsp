use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{
    assert_tail_covers, decay_time, impulse, noise, schroeder_curve, tail_stimuli,
};
use tutti_units::Db;

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;

fn controls(decay: f64, damping: f64, bandwidth: f64) -> PlateControls {
    PlateControls {
        decay: Seconds::new(decay),
        damping: Mix::new(damping).unwrap(),
        bandwidth: Hz::new(bandwidth),
    }
}

fn build<F: Float + Lerp>(rate: SampleRate, c: &PlateControls) -> PlateReverb<F> {
    let mut plate = PlateReverb::new(rate, MaxDecay::DEFAULT);
    plate.retarget(c).unwrap();
    plate.jump_to_target();
    plate
}

/// `x` through `plate` in blocks of `block`: `(left, right)`.
fn run<F: Float + Lerp>(plate: &mut PlateReverb<F>, x: &[F], block: usize) -> (Vec<F>, Vec<F>) {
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

/// A lattice of `D` frames and coefficient `g` has the transfer function `(z^-D - g) / (1 - g z^-D)`:
/// its impulse response is `-g` at frame 0 and `(1 - g^2) g^(k - 1)` at frame `k D`, zero between,
/// and unit energy (it is an all-pass).
#[test]
fn a_lattice_is_the_all_pass_equation() {
    let (d, g) = (7usize, 0.7f64);
    let mut line = DelayLine::<f64>::new(Samples::new(d));
    let h: Vec<f64> = impulse(40 * d)
        .into_iter()
        .map(|x| lattice(&mut line, x, g, ReadPosition::from_samples(Samples::new(d))))
        .collect();
    assert!((h[0] + g).abs() < 1e-15);
    for k in 1..40 {
        let want = (1.0 - g * g) * g.powi(k as i32 - 1);
        assert!(
            (h[k * d] - want).abs() < 1e-14,
            "k = {k}: {} against {want}",
            h[k * d]
        );
    }
    assert!((0..h.len()).filter(|n| n % d != 0).all(|n| h[n] == 0.0));
    let energy: f64 = h.iter().map(|x| x * x).sum();
    assert!((energy - 1.0).abs() < 1e-12, "{energy}");
}

/// The tank is the paper's: at 29761 Hz the eight delays of tables 1 sum to `T = 21589` frames, which
/// is the loop the network states, and the decay gain `c` makes `-3 T / (fs log10 c^4)` the decay
/// asked for (1.8 s is the paper's decay of 0.5 within the figure `c = 10^(-3 T / (4 T60 fs))` of
/// its own: `c = 0.5` at `T60 = 3 T / (4 fs log10 2)`).
#[test]
fn the_tank_is_the_papers_loop_and_the_decay_is_its_figure() {
    let paper = SampleRate::new(29_761.0).unwrap();
    let plate = build::<f64>(paper, &controls(1.8, 0.0, 20_000.0));
    let network = plate.network();
    let Stage::Fdn(tank) = &network.stages[1] else {
        panic!("the tank")
    };
    assert_eq!(
        plate.loop_frames,
        672 + 4453 + 1800 + 3720 + 908 + 4217 + 2656 + 3163
    );
    assert_eq!(plate.loop_frames, 21_589);
    // The loop the network states is the longest trip: the lattices add their group delay (decay
    // diffusion 2 is `c + 0.15` held to 0.25..=0.5, and DC is the longer sum).
    let g2 = (plate.aimed_gain + 0.15).clamp(0.25, 0.5);
    let dc = 4453.0
        + 3720.0
        + 4217.0
        + 3163.0
        + (672.0 + 908.0) * (1.0 - 0.7) / (1.0 + 0.7)
        + (1800.0 + 2656.0) * (1.0 + g2) / (1.0 - g2);
    assert_eq!(tank.lines[0].length.get(), dc.ceil() as usize);
    let Stage::AllPass(diffusers) = &network.stages[0] else {
        panic!("the input diffusers")
    };
    let lengths: Vec<usize> = diffusers.iter().map(|a| a.delay.get()).collect();
    assert_eq!(lengths, [142, 107, 379, 277]);
    let [dc, _] = network.rt60();
    let stretch = tank.lines[0].length.get() as f64 / 21_589.0;
    assert!(stretch > 1.0 && stretch < 1.4, "{stretch}");
    assert!((dc.get() / (1.8 * stretch) - 1.0).abs() < 1e-3, "{dc:?}");
    // The paper's `decay = 0.5`: the control that makes `c = 0.5`.
    let t = 3.0 * 21_589.0 / (4.0 * 29_761.0 * 2.0f64.log10());
    let half = build::<f64>(paper, &controls(t, 0.0, 20_000.0));
    assert!((half.aimed_gain - 0.5).abs() < 1e-12, "{}", half.aimed_gain);
}

/// The reverb is the network of its loop: with no damping, the Schroeder curve of the impulse
/// response falls at a rate between the asked-for loop's and the network's slowest frequency's: the
/// time between 5 and 35 dB down is at least 0.97 of the asked decay and at most 1.03 of the network's.
#[test]
fn the_measured_decay_is_the_networks() {
    for decay in [1.0, 2.5] {
        let mut plate = build::<f64>(RATE, &controls(decay, 0.0, 20_000.0));
        let [dc, _] = plate.network().rt60();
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
    let mut plate = build::<f64>(RATE, &controls(1.8, 0.0, 20_000.0));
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
/// at 48 kHz: past it no frame is above the floor of the render's own peak.
#[test]
fn the_declared_tail_covers_the_ring_out() {
    let low = SampleRate::new(8_000.0).unwrap();
    let runs = [
        (low, controls(0.3, 0.0, 20_000.0)),
        (low, controls(8.0, 0.0, 20_000.0)),
        (low, controls(2.0, 0.5, 100.0)),
        (low, controls(8.0, 0.9, 10.0)),
        (RATE, PlateControls::DEFAULT),
    ];
    for (rate, c) in runs {
        let mut plate = build::<f32>(rate, &c);
        let Tail::Finite(tail) = plate.tail() else {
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
                input.len(),
                tail.get(),
                TAIL_FLOOR,
                &[&l, &r],
            );
        }
        assert!(plate.tail().samples() <= plate.tail_ceiling().samples());
    }
    let plate = build::<f32>(RATE, &controls(8.0, 0.0, 10.0));
    assert_eq!(plate.tail(), plate.tail_ceiling());
}

/// Any cut of the stream renders the same bits, with the controls moving through it; a NaN or an
/// infinity does not latch; and the block shape and the controls are checked by name.
#[test]
fn blocks_nan_and_refusals() {
    let x: Vec<f32> = noise(5_000, 6).iter().map(|&v| v as f32).collect();
    let render = |block: usize| {
        let mut p = build::<f32>(RATE, &controls(0.5, 0.1, 5_000.0));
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
        let mut plate = build::<f32>(RATE, &c);
        let mut y = vec![0.0f32; 900];
        y[400] = bad;
        run(&mut plate, &y, 900);
        let probe = impulse::<f32>(4_000);
        let mut fresh = build::<f32>(RATE, &c);
        assert_eq!(
            run(&mut plate, &probe, 700),
            run(&mut fresh, &probe, 700),
            "{bad}"
        );
    }
    let mut plate = build::<f32>(RATE, &PlateControls::DEFAULT);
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
    // A decay past the longest is held to it.
    plate.retarget(&controls(100.0, 0.0, 1_000.0)).unwrap();
    let held = plate.network();
    let Stage::Fdn(tank) = &held.stages[1] else {
        panic!("the tank")
    };
    let stretch = tank.lines[0].length.get() as f64 / plate.loop_frames as f64;
    assert!((held.rt60()[0].get() / (8.0 * stretch) - 1.0).abs() < 1e-3);
    let mut out = [0.0f32; 4];
    let err = plate
        .process(&mut Block::new(Planes::mono(&[0.0; 4]), PlanesMut::mono(&mut out)).unwrap())
        .unwrap_err();
    assert!(matches!(err, BlockMismatch::Output { .. }));
}
