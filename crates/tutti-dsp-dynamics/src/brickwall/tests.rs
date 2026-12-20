use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::noise;

use super::*;
use crate::testing::{CUTS, amp, render};

fn wall<F: Float>(width: ChannelCount, ceiling: f64) -> Brickwall<F> {
    let mut w = Brickwall::new(width);
    w.retarget(&BrickwallControls {
        ceiling: Db::new(ceiling),
    })
    .unwrap();
    w
}

/// A sample under the ceiling passes untouched and one over it is clamped to it, either sign, at every
/// ceiling from -24 to +6 dB (the amplitude of a ceiling over full scale is over 1).
#[test]
fn samples_over_the_ceiling_are_clamped_and_the_rest_pass() {
    for ceiling in [-24.0, -6.0, -0.3, 0.0, 6.0] {
        let w = wall::<f64>(ChannelCount::STEREO, ceiling);
        let input: Vec<f64> = noise(2 * 1_000, 9).iter().map(|&x| 3.0 * x).collect();
        let out = render(ChannelCount::STEREO, &input, usize::MAX, |_, block| {
            w.process(BrickwallSignals::default(), block).unwrap();
        });
        let limit = amp(ceiling);
        for (&x, &y) in input.iter().zip(&out) {
            assert_eq!(y, x.clamp(-limit, limit), "{ceiling} dB");
            assert!(y.abs() <= limit);
        }
        assert!(input.iter().any(|x| x.abs() > limit) && input.iter().any(|x| x.abs() < limit));
    }
}

/// The ceiling is a power of ten: -6.0206 dB is a half, so 0.75 comes out at 0.5.
#[test]
fn the_ceiling_is_the_amplitude_of_its_decibels() {
    let w = wall::<f64>(ChannelCount::MONO, -20.0 * 2f64.log10());
    let mut out = [0.0f64; 3];
    let input = [0.75, -0.75, 0.25];
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut out)).unwrap();
    w.process(BrickwallSignals::default(), &mut block).unwrap();
    assert!((out[0] - 0.5).abs() < 1e-12 && (out[1] + 0.5).abs() < 1e-12 && out[2] == 0.25);
}

/// A ceiling driven per frame is the ceiling of that frame; a frame past the signal's end or that is
/// not finite reads the set one.
#[test]
fn a_driven_ceiling_is_read_per_frame() {
    let w = wall::<f64>(ChannelCount::MONO, 0.0);
    let input = vec![2.0; 6];
    let ceiling = [-6.0206, -20.0, f64::NAN, -6.0206];
    let out = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        let signals = BrickwallSignals {
            ceiling: Some(&ceiling),
        };
        w.process(signals, block).unwrap();
    });
    let want = [0.5, 0.1, 1.0, 0.5, 1.0, 1.0];
    for (i, (&y, w)) in out.iter().zip(want).enumerate() {
        assert!((y - w).abs() < 1e-4, "frame {i}: {out:?}");
    }
}

/// A NaN passes as NaN, an infinity is clamped to the ceiling, a ceiling past the float passes everything,
/// and a ceiling that is not finite is refused.
#[test]
fn the_edges() {
    let w = wall::<f32>(ChannelCount::MONO, -6.0206);
    let input = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.1];
    let mut out = [0.0f32; 4];
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut out)).unwrap();
    w.process(BrickwallSignals::default(), &mut block).unwrap();
    assert!(out[0].is_nan());
    assert!((out[1] - 0.5).abs() < 1e-4 && (out[2] + 0.5).abs() < 1e-4 && out[3] == 0.1);

    let open = wall::<f32>(ChannelCount::MONO, 1_000.0);
    assert_eq!(open.ceiling, f32::INFINITY);
    let mut w = wall::<f32>(ChannelCount::MONO, 0.0);
    assert!(
        w.retarget(&BrickwallControls {
            ceiling: Db::new(f64::NAN)
        })
        .is_err()
    );
    assert!(
        w.retarget(&BrickwallControls {
            ceiling: Db::new(f64::INFINITY)
        })
        .is_err()
    );
    assert_eq!(w.ceiling, 1.0);
}

/// The clip has no memory: any cut renders the same bits; another width is refused; no latency, no tail.
#[test]
fn it_has_no_memory_and_refuses_another_width() {
    let w = wall::<f32>(ChannelCount::STEREO, -3.0);
    let input: Vec<f32> = noise(2 * 500, 4).iter().map(|&x| 2.0 * x as f32).collect();
    let whole = render(ChannelCount::STEREO, &input, usize::MAX, |_, b| {
        w.process(BrickwallSignals::default(), b).unwrap();
    });
    for cut in CUTS {
        let got = render(ChannelCount::STEREO, &input, cut, |_, b| {
            w.process(BrickwallSignals::default(), b).unwrap();
        });
        assert_eq!(got, whole, "cut {cut}");
    }
    let mono = [0.0f32; 4];
    let mut out = [7.0f32; 4];
    let mut block = Block::new(Planes::mono(&mono), PlanesMut::mono(&mut out)).unwrap();
    assert!(w.process(BrickwallSignals::default(), &mut block).is_err());
    assert_eq!(out, [7.0; 4]);
    assert_eq!(w.latency(), Latency::ZERO);
}

/// `retarget_clamped` takes a ceiling `retarget` accepts exactly as it does; a NaN reads as 0 dB, an
/// infinite ceiling over the float passes everything and one under it clips everything to 0.
#[test]
fn retarget_clamped_is_retarget_for_a_finite_ceiling_and_takes_the_rest() {
    let at = |db: f64| BrickwallControls {
        ceiling: Db::new(db),
    };
    for db in [-6.0206, 0.0, 6.0, -400.0, 1_000.0, -1_000.0] {
        let mut checked = wall::<f32>(ChannelCount::MONO, 3.0);
        checked.retarget(&at(db)).unwrap();
        let mut clamped = wall::<f32>(ChannelCount::MONO, 3.0);
        clamped.retarget_clamped(&at(db));
        assert_eq!(checked, clamped, "{db}");
    }
    let mut w = wall::<f32>(ChannelCount::MONO, 3.0);
    w.retarget_clamped(&at(f64::NAN));
    assert_eq!(w.ceiling, 1.0);
    w.retarget_clamped(&at(f64::INFINITY));
    assert_eq!(w.ceiling, f32::INFINITY);
    w.retarget_clamped(&at(f64::NEG_INFINITY));
    assert_eq!(w.ceiling, 0.0);
}

/// A clip's tail is none at any floor, and its output after a loud input stops is silent at once: the
/// frames after the last input are exactly 0, so no floor finds a ring-out.
#[test]
fn the_tail_is_none_at_every_floor_and_the_output_stops_with_the_input() {
    let w = wall::<f64>(ChannelCount::MONO, -6.0);
    let mut input: Vec<f64> = noise(400, 5).iter().map(|&x| 4.0 * x).collect();
    input.resize(1_000, 0.0);
    let out = render(ChannelCount::MONO, &input, usize::MAX, |_, b| {
        w.process(BrickwallSignals::default(), b).unwrap();
    });
    assert!(out[..400].iter().any(|&y| y != 0.0));
    assert!(out[400..].iter().all(|&y| y == 0.0));
    for floor in [Db::new(-60.0), Db::new(-120.0)] {
        assert_eq!(w.tail(floor), Tail::None);
    }
}
