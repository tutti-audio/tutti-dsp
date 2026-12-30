use tutti_dsp_fixtures::{assert_close, assert_tail_covers, dtft, noise, render};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::Db;

use super::*;

fn canceller<F: Float>(d: usize, g: f64) -> ShadowCanceller<F> {
    ShadowCanceller::new(ShadowSetting {
        delay: Samples::new(d),
        gain: ShadowGain::new(g).unwrap(),
    })
    .unwrap()
}

fn run<F: Float>(c: &mut ShadowCanceller<F>, input: &[F], cut: usize) -> Vec<F> {
    render(
        ChannelCount::STEREO,
        ChannelCount::STEREO,
        input,
        cut,
        |_, b| c.process(b).unwrap(),
    )
}

/// The plant `C`: each ear hears its own speaker and the other's `g` as loud, `d` frames late.
fn plant(v: &[f64], d: usize, g: f64) -> Vec<f64> {
    let n = v.len() / 2;
    let mut w = vec![0.0; 2 * n];
    for i in 0..n {
        let late = |c: usize| if i >= d { v[c * n + i - d] } else { 0.0 };
        w[i] = v[i] + g * late(1);
        w[n + i] = v[n + i] + g * late(0);
    }
    w
}

/// The canceller times the plant is the identity: the feeds through the plant are the input, for
/// several delays and gains, down to the rounding of the loop.
#[test]
fn the_canceller_followed_by_the_plant_is_the_identity() {
    for (d, g) in [(1, 0.5), (3, 0.6), (17, 0.9), (30, 0.99), (4, 0.0)] {
        let x = noise(2 * 4000, 40 + d as u64);
        let mut c = canceller::<f64>(d, g);
        let v = run(&mut c, &x, 4000);
        assert_close(&plant(&v, d, g), &x, 1e-9);
    }
}

/// The feeds of an impulse in the left ear are the train `v_L[2kd] = g^2k`, `v_R[(2k+1)d] =
/// -g^(2k+1)` and nothing else: the series of `1 / (1 - g² z^-2d)` times `[1, -g z^-d]`.
#[test]
fn an_impulse_makes_the_pulse_train_of_the_geometric_series() {
    let (d, g, n) = (5usize, 0.7f64, 200usize);
    let mut x = vec![0.0f64; 2 * n];
    x[0] = 1.0;
    let v = run(&mut canceller(d, g), &x, n);
    let mut want = vec![0.0; 2 * n];
    for k in 0..n {
        if 2 * k * d < n {
            want[2 * k * d] = g.powi(2 * k as i32);
        }
        if (2 * k + 1) * d < n {
            want[n + (2 * k + 1) * d] = -g.powi(2 * k as i32 + 1);
        }
    }
    assert_close(&v, &want, 1e-14);
}

/// At several frequencies the response of the canceller, from its impulse response, times the plant's
/// closed form `[1, g e^-jwd; g e^-jwd, 1]` is the identity (column of the left input).
#[test]
fn the_response_times_the_closed_form_plant_is_the_identity_at_each_frequency() {
    let (d, g, n) = (6usize, 0.6f64, 600usize);
    let mut x = vec![0.0f64; 2 * n];
    x[0] = 1.0;
    let v = run(&mut canceller(d, g), &x, n);
    for w in [0.0, 0.3, 1.0, 1.9, 2.8, core::f64::consts::PI] {
        let kll = dtft(&v[..n], w);
        let krl = dtft(&v[n..], w);
        let far = (g * (w * d as f64).cos(), -g * (w * d as f64).sin()); // g e^-jwd
        let mul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
        let first = mul(far, krl);
        assert!(
            (kll.0 + first.0 - 1.0).abs() < 1e-12 && (kll.1 + first.1).abs() < 1e-12,
            "w {w}"
        );
        let second = mul(far, kll);
        assert!(
            (second.0 + krl.0).abs() < 1e-12 && (second.1 + krl.1).abs() < 1e-12,
            "w {w}"
        );
    }
}

/// Any cut of the stream renders the same bits, f32 and f64.
#[test]
fn any_cut_renders_the_same_bits() {
    let x = noise(2 * 300, 3);
    let whole = run(&mut canceller::<f64>(7, 0.8), &x, 300);
    for cut in [1, 6, 7, 64, 299] {
        assert_eq!(
            run(&mut canceller::<f64>(7, 0.8), &x, cut),
            whole,
            "cut {cut}"
        );
    }
    let x32: Vec<f32> = x.iter().map(|&s| s as f32).collect();
    let whole32 = run(&mut canceller::<f32>(7, 0.8), &x32, 300);
    assert_eq!(run(&mut canceller::<f32>(7, 0.8), &x32, 13), whole32);
}

/// The ring-out covers the loop's decay to the floor, for an impulse and for noise.
#[test]
fn the_tail_covers_the_ring_out() {
    for (d, g) in [(4usize, 0.5f64), (9, 0.9)] {
        let c = canceller::<f32>(d, g);
        let Tail::Finite(tail) = c.tail(tutti_units::Db::new(-60.0)) else {
            panic!("a finite tail")
        };
        let frames = 2 * (tail.get() + 40);
        let mut x = vec![0.0f32; 2 * frames];
        x[0] = 1.0;
        x[frames] = -0.5;
        let y = run(&mut canceller::<f32>(d, g), &x, frames);
        assert_tail_covers(
            "a shadow canceller",
            &[1.0],
            tail.get(),
            Db::new(-60.0),
            &[&y[..frames], &y[frames..]],
        );
        // The worst input of each output: both inputs signed as the response of that output to
        // them, reversed, so the output at the first frame past the tail holds the whole mass.
        let n = 2 * tail.get() + 1;
        let responses: Vec<Vec<f32>> = (0..2)
            .map(|ear| {
                let mut x = vec![0.0f32; 2 * n];
                x[ear * n] = 1.0;
                run(&mut canceller::<f32>(d, g), &x, n)
            })
            .collect();
        for output in 0..2 {
            let length = tail.get();
            let mut x = vec![0.0f32; 2 * (2 * length + tail.get())];
            let total = x.len() / 2;
            for input in 0..2 {
                let h = &responses[input][output * n..(output + 1) * n];
                let worst = tutti_dsp_fixtures::ring_longest_input(h, tail.get(), length);
                x[input * total..input * total + length].copy_from_slice(&worst);
            }
            let y = run(&mut canceller::<f32>(d, g), &x, total);
            assert_tail_covers(
                "a shadow canceller, the worst input",
                &x[..length],
                tail.get(),
                Db::new(-60.0),
                &[&y[..total], &y[total..]],
            );
        }
    }
}

/// A NaN gives a non-finite block and then the canceller starts over: the next block is the fresh one.
#[test]
fn a_nan_clears_the_loop_at_the_end_of_its_block() {
    let x = noise(2 * 64, 11);
    let mut dirty = x.clone();
    dirty[10] = f64::NAN;
    let mut c = canceller::<f64>(5, 0.9);
    let bad = run(&mut c, &dirty, 64);
    assert!(bad.iter().any(|v| v.is_nan()));
    let after = run(&mut c, &x, 64);
    assert_eq!(after, run(&mut canceller::<f64>(5, 0.9), &x, 64));
}

#[test]
fn a_delay_it_cannot_run_and_a_wrong_width_are_refused() {
    let setting = |delay| ShadowSetting {
        delay: Samples::new(delay),
        gain: ShadowGain::new(0.5).unwrap(),
    };
    assert_eq!(
        ShadowCanceller::<f64>::new(setting(0)).unwrap_err().delay,
        Samples::new(0)
    );
    assert!(
        ShadowCanceller::<f64>::new(setting(ShadowCanceller::<f64>::MAX_DELAY.get() + 1)).is_err()
    );
    assert!(ShadowCanceller::<f64>::new(setting(ShadowCanceller::<f64>::MAX_DELAY.get())).is_ok());
    let mut c = canceller::<f64>(3, 0.5);
    let x = [0.0f64; 3 * 4];
    let mut y = [0.0f64; 3 * 4];
    let width = ChannelCount::clamped(3);
    let mut block = Block::new(
        tutti_buffers::Planes::new(&x, width).unwrap(),
        tutti_buffers::PlanesMut::new(&mut y, width).unwrap(),
    )
    .unwrap();
    assert!(c.process(&mut block).is_err());
}

#[test]
fn a_shadow_gain_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: ShadowGain::new,
        get: ShadowGain::get,
        valid: &[0.0, 0.5, 0.999999],
        invalid: &[1.0, 1.5, -0.001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
}

/// A gain under 1 that rounds to 1 in `f32` still decays: an impulse comes back smaller.
#[test]
fn a_gain_that_rounds_to_one_still_decays() {
    let mut c = canceller::<f32>(1, 1.0 - 1e-9);
    let mut x = vec![0.0f32; 2 * 4096];
    x[0] = 1.0;
    let y = run(&mut c, &x, 4096);
    let last = y[4095].abs().max(y[8191].abs());
    assert!(last < 1.0, "{last}");
}

/// Each ear has its own delay line: what is left in either keeps the canceller from rest.
#[test]
fn what_is_left_in_either_line_keeps_it_from_rest() {
    for heard in 0..2 {
        let mut c = canceller::<f32>(9, 0.5);
        assert!(c.is_at_rest());
        // One frame of sound and a few of silence: it is still on its way round the loop.
        let mut x = vec![0.0; 2 * 4];
        x[heard * 4] = 1.0;
        run(&mut c, &x, 4);
        assert!(!c.is_at_rest(), "ear {heard}");
    }
}
