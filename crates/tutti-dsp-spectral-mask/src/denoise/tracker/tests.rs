use super::*;

const BINS: usize = 64;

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
    MinimumStatistics::new(ColumnCount::new(BINS), SearchWindow::default())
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

fn db(ratio: f64) -> f64 {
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
        assert!((minimum_bias(w, 0.5) - d).abs() < 1e-9 * d, "{u} x {v}");
        assert!((minimum_bias(w, 1e-9) - 1.0).abs() < 1e-6, "{u} x {v}");
    }
}

/// The bias falls as the periodogram is smoothed more (`1/Q_eq` falls) and rises with `D`.
#[test]
fn the_minimum_bias_falls_with_smoothing_and_rises_with_the_window() {
    let w = SearchWindow::default();
    let mut previous = f64::INFINITY;
    for inverse in [0.5, 0.2, 0.1, 0.05, 0.02, 0.005] {
        let bias = minimum_bias(w, inverse);
        assert!(bias < previous, "{inverse}");
        previous = bias;
    }
    assert!(minimum_bias(window(8, 24), 0.05) > minimum_bias(window(8, 12), 0.05));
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
    assert_eq!(SearchWindow::new(1, 12), None);
    assert_eq!(SearchWindow::new(8, 0), None);
    let w = SearchWindow::default();
    assert_eq!(
        (w.sub_windows(), w.sub_window_frames(), w.frames().get()),
        (8, 12, 96)
    );
}

/// Stationary white noise: the power of each bin is exponential (a complex Gaussian bin). The
/// estimate converges to the true power, within 0.75 dB (a quarter of the 3 dB a missing `B_min`
/// or `B_c` would cost, which are about 8 and 1.3 dB), averaged over the bins and 3000 frames.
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
        let error = db(sum / count / power);
        assert!(error.abs() < 0.75, "power {power}: {error} dB");
    }
}

/// A step up in the noise level, with no randomness: the estimate stays at the old level while
/// an old frame is in the window, and from the `D`-th frame after the step it is the new level
/// (times the bias factors of a steady frame, 1.09). The window is `(U - 1) V` frames just after a
/// sub-window ends and `D - 1` just before, so the last old frame leaves at frame `(U - 1) V - 1`
/// at the soonest (the 84th) and at frame `D - 1` at the latest.
#[test]
fn the_estimate_follows_a_step_up_within_the_window() {
    let w = SearchWindow::default();
    let d = w.frames().get();
    let mut t = tracker();
    for _ in 0..300 {
        t.observe(Spectrum::new(&constant(1.0))).unwrap();
    }
    let before = first_bin_power(&t);
    assert!((before - 1.09).abs() < 0.01, "{before}");
    for i in 0..2 * d {
        t.observe(Spectrum::new(&constant(100.0))).unwrap();
        let estimate = first_bin_power(&t);
        if (5..(w.sub_windows() - 1) * w.sub_window_frames() - 1).contains(&i) {
            assert!(estimate < 2.0, "{i}: {estimate} before the old frames left");
        }
        if i >= d - 1 {
            assert!((estimate - 109.0).abs() < 1.0, "{i}: {estimate}");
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
    assert!((first_bin_power(&t) - 1.09).abs() < 0.05);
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
/// minimum, and the estimate in its bin reaches the bin's mean power but not 1.5 times it;
/// a tone that is on for 40 of every 100 frames (a pause longer than the search of the minimum
/// windows) is lifted to under half the bin's mean power. The other bins stay on the noise's.
#[test]
fn a_sine_in_noise_lifts_the_estimate_of_its_bin_within_a_bound() {
    let amplitude = 10.0;
    for (duty, bound) in [(100, 1.5), (40, 0.5)] {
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
            db(other).abs() < 0.75,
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
    let mut t = MinimumStatistics::<f32>::new(ColumnCount::new(BINS), SearchWindow::default());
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
    let error = db(sum / count / 2.0);
    assert!(error.abs() < 0.75, "{error} dB");
}
