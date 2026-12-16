use super::*;
use core::f64::consts::TAU;
use tutti_dsp_delay_line::{AllPassForm, DelayFilter};
use tutti_dsp_fixtures::dtft;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

/// `LowestPitch` keeps the range-checked shape: `new` refuses a pitch under 1 Hz, a negative one
/// and one that is not finite, and never clamps.
#[test]
fn a_lowest_pitch_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: LowestPitch::new,
        get: LowestPitch::get,
        valid: &[Hz::new(1.0), Hz::new(20.0), Hz::new(440.0), Hz::new(1e9)],
        invalid: &[
            Hz::ZERO,
            Hz::new(0.999),
            Hz::new(-20.0),
            Hz::new(f64::NAN),
            Hz::new(f64::INFINITY),
            Hz::new(f64::NEG_INFINITY),
        ],
    });
}

/// A loop of the lowest pitch is `rate / lowest` frames while that fits a line, and the longest
/// line, `MAX_CAPACITY`, when it does not: no pair of a rate and a lowest pitch asks for more.
#[test]
fn the_longest_period_is_the_rate_over_the_lowest_pitch_and_never_past_the_capacity() {
    let max = MAX_CAPACITY.get() as f64;
    for lowest in [1.0, 20.0, 55.0, 1_000.0, 1e6] {
        for rate in [1_000.0, 44_100.0, 48_000.0, 192_000.0, 1e7, 4e9, 1e300] {
            let want = rate / lowest;
            let got = LowestPitch::new(Hz::new(lowest))
                .unwrap()
                .longest_period(SampleRate::new(rate).unwrap())
                .get();
            assert!(got <= max, "{lowest} Hz at {rate}: {got} past the capacity");
            if want <= max {
                assert_eq!(got, want, "{lowest} Hz at {rate}");
            } else {
                assert_eq!(got, max, "{lowest} Hz at {rate}");
            }
        }
    }
}

/// The phase delay of `H(z) = (z^-1 - g) / (1 - g z^-1)` at `w`, from its closed form.
fn allpass_phase_delay(g: f64, w: f64) -> f64 {
    1.0 + 2.0 / w * (g * w.sin()).atan2(1.0 - g * w.cos())
}

/// The tuning splits a period `P` into `whole + fixed + d` exactly, with `whole` a multiple of the
/// step, `d` in `[1, 1 + step)`, the all-pass of coefficient `g` in `[0, 1)` and its phase delay
/// at `w0 = 2 pi / P` equal to `d` (the closed form of the all-pass), from the shortest period the
/// tuning designs to a loop of a hundred thousand frames.
#[test]
fn the_tuning_closes_the_loop_to_the_period_at_the_fundamental() {
    for step in [1, 2] {
        let shortest = shortest_period(step);
        assert_eq!(shortest, 2.0 * (2.0 + step as f64));
        let mut period = shortest;
        while period < 120_000.0 {
            for fixed in [AVERAGE_DELAY, 1.0] {
                let tuning = StringTuning::design(period, fixed, step);
                let whole = tuning.whole().get();
                let d = tuning.allpass_delay().get();
                let g = tuning.coefficient().get();
                assert_eq!(whole % step, 0, "P {period}");
                assert!((1.0..1.0 + step as f64).contains(&d), "P {period}: d {d}");
                assert!((0.0..1.0).contains(&g), "P {period}: g {g}");
                assert!(
                    (whole as f64 + fixed + d - period).abs() < 1e-9,
                    "P {period}: {whole} + {fixed} + {d}"
                );
                let w0 = TAU / period;
                assert!(
                    (allpass_phase_delay(g, w0) - d).abs() < 1e-9 * d,
                    "P {period} step {step}: the all-pass's delay {} against {d}",
                    allpass_phase_delay(g, w0)
                );
            }
            period = period * 1.37 + 0.123;
        }
    }
}

/// The all-pass the strings run, `DelayFilter::allpass(Lattice, 1, g)`, has the phase delay `d` at
/// the fundamental: its impulse response's DTFT has the angle `-w0 d`. The strings' tuning is
/// right only if this filter is the `H(z)` the closed form is of.
#[test]
fn the_delay_filter_all_pass_has_the_designed_phase_delay_at_the_fundamental() {
    for period in [6.0, 7.3, 11.9, 48.0, 218.18, 1_000.7] {
        let tuning = StringTuning::design(period, AVERAGE_DELAY, 1);
        let mut filter = DelayFilter::<f64>::allpass(
            AllPassForm::Lattice,
            NonZeroUsize::MIN,
            tuning.coefficient(),
        );
        let mut h = vec![0.0; 4_000];
        h[0] = 1.0;
        filter.process(&mut h);
        let w0 = TAU / period;
        let (re, im) = dtft(&h, w0);
        let delay = -im.atan2(re) / w0;
        assert!(
            (delay - tuning.allpass_delay().get()).abs() < 1e-9,
            "P {period}: {delay} against {}",
            tuning.allpass_delay().get()
        );
        assert!((re.hypot(im) - 1.0).abs() < 1e-9, "unit magnitude");
    }
}

/// The period is the rate over the frequency, held between the longest the lowest pitch allows and
/// the shortest the tuning designs; a frequency that is not finite and above zero reads as the
/// lowest.
#[test]
fn the_period_is_held_and_a_bad_frequency_reads_as_the_lowest() {
    let lowest = LowestPitch::new(Hz::new(50.0)).unwrap();
    let rate = SampleRate::HZ_48000;
    assert_eq!(period(Hz::new(480.0), lowest, rate, 1), 100.0);
    assert_eq!(period(Hz::new(8_000.0), lowest, rate, 1), 6.0);
    assert_eq!(period(Hz::new(20_000.0), lowest, rate, 1), 6.0);
    assert_eq!(period(Hz::new(6_000.0), lowest, rate, 2), 8.0);
    assert_eq!(period(Hz::new(10.0), lowest, rate, 1), 960.0);
    for bad in [
        Hz::ZERO,
        Hz::new(-5.0),
        Hz::new(f64::NAN),
        Hz::new(f64::INFINITY),
    ] {
        assert_eq!(period(bad, lowest, rate, 1), 960.0, "{bad:?}");
    }
}

/// A decay time is the loop gain `exp(-ln(1000) trip / T60)`: after `T60 / trip` trips the loop has
/// fallen 60 dB. A time that is not above zero, or NaN, is a loop that does not ring; an infinite
/// one is the slowest decay there is, still below one.
#[test]
fn a_decay_time_is_the_loop_gain_that_falls_60_db_in_it() {
    for (trip, t60) in [(0.001, 2.0), (0.02, 0.5), (0.0001, 30.0), (0.5, 0.5)] {
        let rho = loop_gain(Seconds::new(trip), Seconds::new(t60)).get();
        let after = rho.powf(t60 / trip);
        assert!(
            (after - 1e-3).abs() < 1e-12,
            "{trip} s trips, T60 {t60}: {after}"
        );
    }
    for bad in [0.0, -1.0, f64::NAN] {
        assert_eq!(
            loop_gain(Seconds::new(0.01), Seconds::new(bad)),
            PerTripDecay::SILENT,
            "{bad}"
        );
    }
    assert_eq!(
        loop_gain(Seconds::new(0.01), Seconds::new(f64::INFINITY)),
        PerTripDecay::LONGEST
    );
}

/// The two-point average has the magnitude `cos(w / 2)` and the phase delay of half a frame at
/// every frequency: the loss filter of Karplus and Strong.
#[test]
fn the_two_point_average_is_cos_half_w_and_half_a_frame() {
    let average = two_point_average::<f64>();
    let rate = SampleRate::HZ_48000;
    for hz in [10.0, 440.0, 3_000.0, 9_000.0, 20_000.0] {
        let h = average.response(Hz::new(hz), rate);
        let w = TAU * hz / 48_000.0;
        assert!(
            (h.re.hypot(h.im) - (w / 2.0).cos()).abs() < 1e-12,
            "{hz} Hz"
        );
        assert!(
            (-h.im.atan2(h.re) / w - AVERAGE_DELAY).abs() < 1e-12,
            "{hz} Hz"
        );
    }
}
