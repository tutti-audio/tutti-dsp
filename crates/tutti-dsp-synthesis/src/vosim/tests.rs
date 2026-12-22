use tutti_dsp_fixtures::dtft_magnitude;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;

fn controls(formant: f64, pulses: u8, decay: f64) -> VosimControls {
    VosimControls {
        formant: Hz::new(formant),
        pulses: PulseCount::new(pulses).unwrap(),
        decay: Normalized::new(decay).unwrap(),
    }
}

fn render(vosim: &mut Vosim, fundamental: f64, frames: usize) -> Vec<f64> {
    (0..frames)
        .map(|_| vosim.tick::<f64>(Hz::new(fundamental)))
        .collect()
}

/// **One event is the pulses of the definition.** At a 100 Hz fundamental (480 frames) and a 1 kHz
/// formant (`T` = 48 frames), five pulses of ratio 0.8 are `b^k sin^2(pi (n - k T) / T)` for
/// `n < 5 T` and silence to the end of the 480-frame period; the next event is the same, bit for bit.
#[test]
fn an_event_is_the_squared_sine_pulses_of_the_definition() {
    let mut vosim = Vosim::new(RATE, &controls(1_000.0, 5, 0.8));
    let got = render(&mut vosim, 100.0, 960);
    let t = 48.0;
    for (n, &y) in got.iter().take(480).enumerate() {
        let want = if n < 240 {
            let k = (n / 48) as i32;
            0.8f64.powi(k)
                * (std::f64::consts::PI * (n as f64 - f64::from(k) * t) / t)
                    .sin()
                    .powi(2)
        } else {
            0.0
        };
        assert!((y - want).abs() < 1e-12, "{n}: {y} {want}");
    }
    assert_eq!(
        got[..480],
        got[480..],
        "the period is rate / fundamental frames"
    );
}

/// **The energy of an event is `(3 T / 8) sum b^(2k)`.** The integral of `sin^4` over a pulse is
/// `3 T / 8`, and a sum over a whole number of frames per pulse is exact for `T > 2`.
#[test]
fn the_energy_of_an_event_is_three_eighths_t_times_the_squared_decays() {
    for (pulses, b) in [(1u8, 1.0), (4, 0.9), (7, 0.5)] {
        let mut vosim = Vosim::new(RATE, &controls(1_200.0, pulses, b));
        let event = render(&mut vosim, 50.0, 960);
        let energy: f64 = event[..960].iter().map(|y| y * y).sum();
        let t = 40.0;
        let want = 3.0 * t / 8.0 * (0..pulses).map(|k| b.powi(2 * i32::from(k))).sum::<f64>();
        assert!(
            (energy - want).abs() < 1e-9,
            "{pulses} {b}: {energy} {want}"
        );
    }
}

/// **The spectrum peaks at the formant.** The magnitude of one event's transform, searched above
/// 500 Hz (the squared sine carries a direct component whose lobe ends below that), is largest
/// within 20 Hz of the 1 kHz formant, for two pulse counts.
#[test]
fn the_spectrum_peaks_at_the_formant() {
    for (pulses, b) in [(5u8, 0.9), (8, 1.0)] {
        let mut vosim = Vosim::new(RATE, &controls(1_000.0, pulses, b));
        let event = render(&mut vosim, 50.0, 960);
        let peak = (500..2_500)
            .map(f64::from)
            .max_by(|&a, &c| {
                let magnitude_of =
                    |hz: f64| dtft_magnitude(&event, std::f64::consts::TAU * hz / RATE.get());
                magnitude_of(a).total_cmp(&magnitude_of(c))
            })
            .unwrap();
        assert!((peak - 1_000.0).abs() < 20.0, "{pulses}: {peak}");
    }
}

/// With one pulse and the fundamental equal to the formant there is no gap: the output is the train
/// `sin^2(pi n / T) = (1 - cos(2 pi n / T)) / 2`.
#[test]
fn one_pulse_at_the_formant_is_a_squared_sine_train() {
    let mut vosim = Vosim::new(RATE, &controls(1_500.0, 1, 0.5));
    let got = render(&mut vosim, 1_500.0, 400);
    for (n, y) in got.iter().enumerate() {
        let want = 0.5 * (1.0 - (std::f64::consts::TAU * 1_500.0 * n as f64 / RATE.get()).cos());
        assert!((y - want).abs() < 1e-9, "{n}: {y} {want}");
    }
}

/// An event shorter than its burst is cut where the next one starts: at a 2 kHz fundamental
/// (24 frames) and a 1 kHz formant (48 frames) every event is the first half of a pulse.
#[test]
fn an_event_shorter_than_its_burst_is_cut() {
    let mut vosim = Vosim::new(RATE, &controls(1_000.0, 3, 1.0));
    let got = render(&mut vosim, 2_000.0, 96);
    for (n, &y) in got.iter().enumerate() {
        let want = (std::f64::consts::PI * (n % 24) as f64 / 48.0)
            .sin()
            .powi(2);
        assert!((y - want).abs() < 1e-12, "{n}");
    }
}

/// A fundamental that is not usable gives silence and restarts the event, so the output after it is
/// a fresh oscillator's; controls that are refused leave the formant as it was; controls refused at
/// the start leave it silent.
#[test]
fn bad_input_gives_silence_and_does_not_latch() {
    let c = controls(1_000.0, 4, 0.8);
    let mut vosim = Vosim::new(RATE, &c);
    let _ = render(&mut vosim, 100.0, 100);
    for bad in [f64::NAN, f64::INFINITY, 0.0, -5.0, 96_000.0] {
        assert_eq!(vosim.tick::<f64>(Hz::new(bad)), 0.0, "{bad}");
    }
    assert_eq!(
        render(&mut vosim, 100.0, 300),
        render(&mut Vosim::new(RATE, &c), 100.0, 300)
    );

    for bad in [f64::NAN, 0.0, -1.0, 24_000.0] {
        let mut kept = Vosim::new(RATE, &c);
        kept.retarget(&controls(bad, 2, 0.1));
        assert_eq!(
            render(&mut kept, 100.0, 300),
            render(&mut Vosim::new(RATE, &c), 100.0, 300)
        );
        let mut silent = Vosim::new(RATE, &controls(bad, 2, 0.1));
        assert!(render(&mut silent, 100.0, 300).iter().all(|&y| y == 0.0));
    }
}

/// The `f32` output is the `f64` one to the single float's precision.
#[test]
fn f32_matches_f64() {
    let c = controls(900.0, 6, 0.85);
    let (mut a, mut b) = (Vosim::new(RATE, &c), Vosim::new(RATE, &c));
    for _ in 0..2_000 {
        let wide = a.tick::<f64>(Hz::new(117.0));
        let narrow = b.tick::<f32>(Hz::new(117.0));
        assert!((wide - f64::from(narrow)).abs() < 1e-6);
    }
}

#[test]
fn the_pulse_count_is_range_checked() {
    check_range_contract(&RangeContract {
        new: PulseCount::new,
        get: PulseCount::get,
        valid: &[1, 2, 63, 64],
        invalid: &[0, 65, u8::MAX],
    });
}
