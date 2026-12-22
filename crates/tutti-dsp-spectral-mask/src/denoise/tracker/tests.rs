use tutti_units::Seconds;

use super::*;

const BINS: usize = 64;

/// The paper's frame period: R = 128 samples at 8 kHz.
const PERIOD: Seconds = Seconds::new(0.016);

/// An inline xorshift64* generator: the tests' draws are fixed.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        (bits as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// The magnitude of a complex Gaussian bin of mean power `power`: its power is exponential.
    fn magnitude(&mut self, power: f64) -> f64 {
        libm::sqrt(-power * libm::log(self.uniform()))
    }
}

fn tracker() -> MinimumStatistics<f64> {
    MinimumStatistics::new(ColumnCount::new(BINS), SearchWindow::default(), PERIOD)
}

/// Feeds one frame of white noise of mean power `power` and returns the mean estimated power
/// over the bins.
fn step(tracker: &mut MinimumStatistics<f64>, rng: &mut Rng, power: f64) -> f64 {
    let frame: Vec<f64> = (0..BINS).map(|_| rng.magnitude(power)).collect();
    tracker.observe(Spectrum::new(&frame)).unwrap();
    mean_power(tracker)
}

fn mean_power(tracker: &MinimumStatistics<f64>) -> f64 {
    let p = tracker.profile().as_spectrum();
    p.iter().map(|m| m * m).sum::<f64>() / BINS as f64
}

fn decibels(ratio: f64) -> f64 {
    10.0 * libm::log10(ratio)
}

/// A frame of `BINS` bins all at mean power `power`, with no noise on it.
fn constant(power: f64) -> Vec<f64> {
    vec![libm::sqrt(power); BINS]
}

fn first_bin_power(tracker: &MinimumStatistics<f64>) -> f64 {
    let m = tracker.profile().as_spectrum().as_slice()[0];
    m * m
}

fn window(sub_windows: usize, frames: usize) -> SearchWindow {
    SearchWindow::new(sub_windows, frames).unwrap()
}

/// The bias of a minimum of `D` frames at `Q_eq = 2`, the unsmoothed periodogram, is `D`: the mean
/// of the minimum of `D` independent exponentials of mean 1 is `1 / D` (the order statistic of
/// the exponential distribution), whatever `M(D)` is. As `Q_eq` grows the bias goes to 1.
#[test]
fn the_minimum_bias_is_d_for_an_exponential_periodogram() {
    for (u, v) in [(2, 1), (8, 12), (4, 5), (10, 30)] {
        let w = window(u, v);
        let d = (u * v) as f64;
        assert!(
            (minimum_bias(w.frames().get(), 0.5) - d).abs() < 1e-9 * d,
            "{u} x {v}"
        );
        assert!(
            (minimum_bias(w.frames().get(), 1e-9) - 1.0).abs() < 1e-6,
            "{u} x {v}"
        );
    }
}

/// The bias falls as the periodogram is smoothed more (`1/Q_eq` falls) and rises with `D`.
#[test]
fn the_minimum_bias_falls_with_smoothing_and_rises_with_the_window() {
    let w = SearchWindow::default();
    let mut previous = f64::INFINITY;
    for inverse in [0.5, 0.2, 0.1, 0.05, 0.02, 0.005] {
        let bias = minimum_bias(w.frames().get(), inverse);
        assert!(bias < previous, "{inverse}");
        previous = bias;
    }
    assert!(minimum_bias(192, 0.05) > minimum_bias(96, 0.05));
}

/// `M(D)` is the table's value at a row and the line between two rows between them; by hand, `D = 96`
/// lies a 16/40 of the way from the row at 80 (0.865) to the one at 120 (0.89): 0.875.
#[test]
fn the_table_of_m_is_read_by_linear_interpolation() {
    assert_eq!(table_m(1.0), 0.0);
    assert_eq!(table_m(10.0), 0.61);
    assert_eq!(table_m(160.0), 0.91);
    assert_eq!(table_m(1000.0), 0.91);
    assert!((table_m(96.0) - 0.875).abs() < 1e-12);
    assert!((table_m(7.0) - (0.48 + 0.1 * 2.0 / 3.0)).abs() < 1e-12);
}

#[test]
fn the_search_window_refuses_what_it_cannot_search() {
    assert_eq!(
        SearchWindow::new(1, 12),
        Err(SearchWindowError::TooFewSubWindows(1))
    );
    assert_eq!(
        SearchWindow::new(8, 0),
        Err(SearchWindowError::EmptySubWindow)
    );
    let w = SearchWindow::default();
    assert_eq!(
        (w.sub_windows(), w.sub_window_frames(), w.frames().get()),
        (8, 12, 96)
    );
}

/// Stationary white noise: the power of each bin is exponential (a complex Gaussian bin). The
/// estimate converges to the true power, within 0.5 dB (a missing `B_min` costs about 8 dB, a
/// missing `B_c` about 1.3 dB), averaged over the bins and 3000 frames; it is 0.18 dB low.
#[test]
fn the_estimate_of_white_noise_converges_to_its_power() {
    for power in [1.0, 0.04, 25.0] {
        let mut t = tracker();
        let mut rng = Rng(7);
        let (mut sum, mut count) = (0.0, 0.0);
        for i in 0..4000 {
            let p = step(&mut t, &mut rng, power);
            if i >= 1000 {
                sum += p;
                count += 1.0;
            }
        }
        let error = decibels(sum / count / power);
        assert!(error.abs() < 0.5, "power {power}: {error} dB");
    }
}

/// The estimate of frames of one steady power: the smaller of the sub-window's and the overall
/// minimum, which is the sub-window's, `P B_min_sub B_c`. With `1/Q_eq` at its lower limit 0.001:
/// `B_c = 1 + 2.12 sqrt(0.001)`, and `B_min_sub` of `V = 12` frames from `M(12) = 0.61 + 0.4
/// (0.668 - 0.61)` is `1 + 2 * 11 / ((1000 - 2 M) / (1 - M))`. By hand 1.0670 x 1.0081.
fn steady_factor() -> f64 {
    let m = 0.61 + 0.4 * (0.668 - 0.61);
    let sub = 1.0 + 2.0 * 11.0 / ((1000.0 - 2.0 * m) / (1.0 - m));
    sub * (1.0 + 2.12 * libm::sqrt(0.001))
}

/// A step up in the noise level, with no randomness: the estimate stays at the old level while
/// an old sub-window minimum is stored, and the new level (times the steady factor) is reached
/// by `D + V` frames after the step, the delay of Sec. VI. At the earliest it is `D - 1` frames:
/// each of the `U` stored minima is of `V` frames, and one that holds a frame from before the step
/// holds the old minimum.
#[test]
fn the_estimate_follows_a_step_up_within_the_window() {
    let w = SearchWindow::default();
    let (d, v) = (w.frames().get(), w.sub_window_frames());
    let mut t = tracker();
    for _ in 0..300 {
        t.observe(Spectrum::new(&constant(1.0))).unwrap();
    }
    let factor = steady_factor();
    assert!((factor - 1.0757).abs() < 1e-4, "{factor}");
    let before = first_bin_power(&t);
    assert!((before - factor).abs() < 1e-9, "{before}");
    for i in 0..2 * d {
        t.observe(Spectrum::new(&constant(100.0))).unwrap();
        let estimate = first_bin_power(&t);
        if (5..d - 1).contains(&i) {
            assert!(estimate < 2.0, "{i}: {estimate} before the old frames left");
        }
        if i >= d + v - 1 {
            assert!((estimate - 100.0 * factor).abs() < 1e-6, "{i}: {estimate}");
        }
    }
}

/// A step down is followed in a fraction of the window: the minimum takes the new, lower power as
/// soon as the smoothing reaches it.
#[test]
fn the_estimate_follows_a_step_down_faster_than_a_step_up() {
    let w = SearchWindow::default();
    let mut t = tracker();
    for _ in 0..300 {
        t.observe(Spectrum::new(&constant(100.0))).unwrap();
    }
    for i in 0..w.frames().get() {
        t.observe(Spectrum::new(&constant(1.0))).unwrap();
        if i >= w.sub_window_frames() + 2 {
            let estimate = first_bin_power(&t);
            assert!(estimate < 2.0, "{i}: {estimate}");
        }
    }
    assert!((first_bin_power(&t) - steady_factor()).abs() < 0.05);
}

/// The same steps in noise: the estimate of a noise that rises tenfold is above the old level
/// from the window on and within 2 times of the new one; one that falls is within 2 times of the
/// new level in under a window.
#[test]
fn the_estimate_follows_steps_in_noise() {
    let mut t = tracker();
    let mut rng = Rng(5);
    for _ in 0..1500 {
        step(&mut t, &mut rng, 1.0);
    }
    let d = t.window().frames().get();
    for _ in 0..d {
        step(&mut t, &mut rng, 10.0);
    }
    let (mut sum, n) = (0.0, d);
    for _ in 0..n {
        sum += step(&mut t, &mut rng, 10.0);
    }
    let level = sum / n as f64;
    assert!((5.0..20.0).contains(&level), "after a step up: {level}");
    for _ in 0..d {
        step(&mut t, &mut rng, 1.0);
    }
    let level = mean_power(&t);
    assert!((0.5..2.0).contains(&level), "after a step down: {level}");
}

/// A tone in noise lifts the estimate of its own bin only: a stationary tone is not noise to a
/// minimum, and the estimate in its bin reaches the bin's mean power (it is 1.12 times it) but not
/// 1.25 times it; a tone that is on for 40 of every 100 frames (a pause longer than the search
/// window) is lifted to under a tenth of the bin's mean power (it is 0.03 times it). The other
/// bins stay within 0.5 dB of the noise's.
#[test]
fn a_sine_in_noise_lifts_the_estimate_of_its_bin_within_a_bound() {
    let amplitude = 10.0;
    for (duty, bound) in [(100, 1.25), (40, 0.1)] {
        let mut rng = Rng(11);
        let mut t = tracker();
        let (mut tone, mut other, mut count) = (0.0, 0.0, 0.0);
        for i in 0..4000 {
            let frame: Vec<f64> = (0..BINS)
                .map(|k| {
                    let r = libm::sqrt(-libm::log(rng.uniform()));
                    let angle = core::f64::consts::TAU * rng.uniform();
                    let on = k == 5 && i % 100 < duty;
                    let re = if on { amplitude } else { 0.0 } + r * libm::cos(angle);
                    libm::hypot(re, r * libm::sin(angle))
                })
                .collect();
            t.observe(Spectrum::new(&frame)).unwrap();
            if i >= 1000 {
                let est = t.profile().as_spectrum();
                tone += est.as_slice()[5].powi(2);
                other +=
                    est.as_slice()[20..].iter().map(|m| m * m).sum::<f64>() / (BINS - 20) as f64;
                count += 1.0;
            }
        }
        let mean_power = amplitude * amplitude * duty as f64 / 100.0 + 1.0;
        let (tone, other) = (tone / count, other / count);
        assert!(
            tone < bound * mean_power,
            "duty {duty}: {tone} against {mean_power}"
        );
        assert!(
            tone > 1.0,
            "duty {duty}: the tone's bin is not below the noise: {tone}"
        );
        assert!(
            decibels(other).abs() < 0.5,
            "duty {duty}: the other bins: {other}"
        );
    }
}

/// A negative, non-finite or overflowing bin is refused by name, and the tracker starts again:
/// the profile is silent and the next frame is the first.
#[test]
fn a_bad_frame_is_refused_and_resets_the_tracker() {
    let bad = [f64::NAN, f64::INFINITY, -1.0, 1e200];
    for value in bad {
        let mut t = tracker();
        let mut rng = Rng(2);
        for _ in 0..200 {
            step(&mut t, &mut rng, 4.0);
        }
        let mut frame = constant(4.0);
        frame[9] = value;
        assert_eq!(
            t.observe(Spectrum::new(&frame)),
            Err(MaskError::NotAMagnitude { frame: 0, bin: 9 })
        );
        assert!(
            t.profile().as_spectrum().iter().all(|&m| m == 0.0),
            "{value}"
        );
        // The next frame starts it: its magnitude is the profile.
        t.observe(Spectrum::new(&constant(9.0))).unwrap();
        assert!(
            t.profile().as_spectrum().iter().all(|&m| m == 3.0),
            "{value}"
        );
        // And nothing of the old frames is left: a step down is followed at once.
        for _ in 0..30 {
            t.observe(Spectrum::new(&constant(1.0))).unwrap();
        }
        assert!(first_bin_power(&t) < 1.5, "{value}");
    }
}

#[test]
fn a_frame_of_another_width_is_refused_whole() {
    let mut t = tracker();
    t.observe(Spectrum::new(&constant(4.0))).unwrap();
    let before = t.profile().clone();
    assert!(matches!(
        t.observe(Spectrum::new(&[1.0; BINS - 1])),
        Err(MaskError::Shape(_))
    ));
    assert_eq!(t.profile(), &before);
}

#[test]
fn reset_forgets_every_frame() {
    let mut t = tracker();
    let mut rng = Rng(8);
    for _ in 0..300 {
        step(&mut t, &mut rng, 4.0);
    }
    t.reset();
    assert!(t.profile().as_spectrum().iter().all(|&m| m == 0.0));
    let mut fresh = tracker();
    let mut other = Rng(9);
    let mut same = Rng(9);
    for _ in 0..200 {
        let a = step(&mut t, &mut other, 1.0);
        let b = step(&mut fresh, &mut same, 1.0);
        assert_eq!(a, b);
    }
}

/// The tracker in `f32` converges to the power of white noise as it does in `f64`.
#[test]
fn the_tracker_runs_in_f32() {
    let mut t =
        MinimumStatistics::<f32>::new(ColumnCount::new(BINS), SearchWindow::default(), PERIOD);
    let mut rng = Rng(4);
    let (mut sum, mut count) = (0.0, 0.0);
    for i in 0..4000 {
        let frame: Vec<f32> = (0..BINS).map(|_| rng.magnitude(2.0) as f32).collect();
        t.observe(Spectrum::new(&frame)).unwrap();
        if i >= 1000 {
            let p = t.profile().as_spectrum();
            sum += p.iter().map(|&m| f64::from(m).powi(2)).sum::<f64>() / BINS as f64;
            count += 1.0;
        }
    }
    let error = decibels(sum / count / 2.0);
    assert!(error.abs() < 0.5, "{error} dB");
}

/// `noise_slope_max` of Fig. 5: 8, 4, 2 and 1.2 as the mean `1/Q_eq` is under 0.03, 0.05, 0.06 or
/// above, and each bound belongs to the range above it.
#[test]
fn the_search_range_for_local_minima_is_figure_5s() {
    for (mean, want) in [
        (0.001, 8.0),
        (0.0299, 8.0),
        (0.03, 4.0),
        (0.0499, 4.0),
        (0.05, 2.0),
        (0.0599, 2.0),
        (0.06, 1.2),
        (0.5, 1.2),
    ] {
        assert_eq!(noise_slope_max(mean), want, "{mean}");
    }
}

/// A rise of the noise that is within `noise_slope_max = 8` times the minimum is followed by a
/// local minimum before the window has passed: steady frames have `1/Q_eq` at its floor, so the
/// range is 8 and a step from power 1 to 4 reaches the new level within 3 sub-windows, where a
/// step to 100 (past the range) waits the `D + V` frames of the test above.
#[test]
fn a_rise_within_the_search_range_is_followed_by_a_local_minimum() {
    let w = SearchWindow::default();
    let mut t = tracker();
    for _ in 0..300 {
        t.observe(Spectrum::new(&constant(1.0))).unwrap();
    }
    let mut at = None;
    for i in 0..w.frames().get() {
        t.observe(Spectrum::new(&constant(4.0))).unwrap();
        if at.is_none() && first_bin_power(&t) > 4.0 {
            at = Some(i);
        }
    }
    let at = at.expect("the estimate reaches the new level");
    assert!(at <= 3 * w.sub_window_frames(), "reached at {at}");
    // The bias factors are still moving to their steady values: within 2%.
    assert!((first_bin_power(&t) / (4.0 * steady_factor()) - 1.0).abs() < 0.02);
}

/// The lower limit of the smoothing parameter, eq. 12: `alpha_min = min(0.3, SNR^(-R / (0.064
/// f_s)))`. After a steady noise, a frame 100 times the power and then another: the second frame
/// is far from the smoothed power, so the optimal `alpha` is under any limit and the limit is the
/// `alpha` used. With the frame period 0.016 s the exponent is 1/4 and the limit is 0.3; with
/// 0.064 s the exponent is 1 and the limit is 1/SNR, which is lower for an SNR above 3.33.
#[test]
fn the_smoothing_is_limited_below_by_eq_12() {
    for (period, snr_dependent) in [(0.016, false), (0.064, true)] {
        let mut t = MinimumStatistics::<f64>::new(
            ColumnCount::new(BINS),
            SearchWindow::default(),
            Seconds::new(period),
        );
        for _ in 0..300 {
            t.observe(Spectrum::new(&constant(1.0))).unwrap();
        }
        t.observe(Spectrum::new(&constant(100.0))).unwrap();
        let (p1, noise) = (t.smoothed[0], t.noise_power[0]);
        let snr = p1 / noise;
        let limit = if snr_dependent { 1.0 / snr } else { 0.3 };
        assert!(snr > 3.34, "{snr}");
        t.observe(Spectrum::new(&constant(100.0))).unwrap();
        let want = limit * p1 + (1.0 - limit) * 100.0;
        assert!(
            (t.smoothed[0] - want).abs() < 1e-9,
            "{period}: {} {want}",
            t.smoothed[0]
        );
    }
}

/// A sub-window whose minimum is reached at its last frame is not a local minimum (Fig. 5,
/// `k_mod` and `lmin_flag`): the power falls through the whole sub-window, and the estimate stays
/// under 1.2 (the old level times the bias factors, 1.09) until the old frames leave, where a
/// falling minimum taken for local would lift it to the sub-window's, above 2.
#[test]
fn a_minimum_at_the_last_frame_of_a_sub_window_is_not_a_local_minimum() {
    let mut t = tracker();
    // Frame 1 starts the tracker and a sub-window ends at frames 2, 14, ..., 302 (the sub-window
    // of the first frame after it is 1 frame, then every V = 12).
    for _ in 0..302 {
        t.observe(Spectrum::new(&constant(1.0))).unwrap();
    }
    // The next sub-window, frames 303 to 314: a power that falls, so each frame's smoothed power
    // is a new minimum of the sub-window and the last one is the smallest.
    for power in [4.0, 4.0, 4.0, 4.0, 3.0, 2.5, 2.2, 2.0, 1.8, 1.7, 1.6, 1.5] {
        t.observe(Spectrum::new(&constant(power))).unwrap();
    }
    for _ in 0..10 {
        t.observe(Spectrum::new(&constant(2.5))).unwrap();
        assert!(first_bin_power(&t) < 1.2, "{}", first_bin_power(&t));
    }
}

/// The longest search is `MAX_FRAMES` and one frame more is refused, however the product splits,
/// and a pair whose product overflows a `usize` is refused instead of wrapping.
#[test]
fn the_search_window_is_bounded_and_its_frames_never_overflow() {
    const MAX: usize = SearchWindow::MAX_FRAMES;
    for (u, v) in [(2, MAX / 2), (MAX, 1), (256, 256), (MAX / 2, 2)] {
        let w = SearchWindow::new(u, v).unwrap();
        assert_eq!(w.frames().get(), MAX, "{u} x {v}");
    }
    for (u, v) in [(2, MAX / 2 + 1), (MAX + 1, 1), (257, 256), (3, MAX / 3 + 1)] {
        assert_eq!(
            SearchWindow::new(u, v),
            Err(SearchWindowError::TooLong {
                sub_windows: u,
                sub_window_frames: v
            }),
            "{u} x {v}"
        );
    }
    for (u, v) in [
        (usize::MAX, 2),
        (2, usize::MAX),
        (1 << 40, 1 << 40),
        (usize::MAX, usize::MAX),
    ] {
        assert!(matches!(
            SearchWindow::new(u, v),
            Err(SearchWindowError::TooLong { .. })
        ));
    }
}
