use tutti_dsp_fixtures::dtft_magnitude;

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;

fn controls(formant: f64, bandwidth: f64, rise: f64, duration: f64) -> FofControls {
    FofControls {
        formant: Hz::new(formant),
        bandwidth: Hz::new(bandwidth),
        rise: Seconds::new(rise),
        duration: Seconds::new(duration),
    }
}

fn fof(max: u16, c: &FofControls) -> Fof {
    Fof::new(RATE, MaxGrains::new(max).unwrap(), c)
}

fn render(fof: &mut Fof, fundamental: f64, frames: usize) -> Vec<f64> {
    (0..frames)
        .map(|_| fof.tick::<f64>(Hz::new(fundamental)))
        .collect()
}

/// The grain of the module docs at age `n` frames, from the formant, the bandwidth and the rise in
/// Hz and seconds: `(1 - cos(pi t / beta)) / 2 e^(-pi B t) sin(2 pi f t)` under the rise, the
/// damped sinusoid after.
fn closed_form(c: &FofControls, n: usize) -> f64 {
    closed_form_at(c, n as f64)
}

/// [`closed_form`] at a fractional age in frames.
fn closed_form_at(c: &FofControls, age: f64) -> f64 {
    let t = age / RATE.get();
    let beta = c.rise.get();
    let onset = if t < beta {
        0.5 * (1.0 - (std::f64::consts::PI * t / beta).cos())
    } else {
        1.0
    };
    onset
        * (-std::f64::consts::PI * c.bandwidth.get() * t).exp()
        * (std::f64::consts::TAU * c.formant.get() * t).sin()
}

/// **One grain is the closed form.** At a fundamental so low that the second grain is far off, the
/// output is the raised-cosine onset times `e^(-pi B t) sin(2 pi f t)` over the 960 frames of the
/// duration, and silence after it.
#[test]
fn one_grain_is_the_closed_form() {
    let c = controls(1_234.0, 90.0, 0.002, 0.02);
    let got = render(&mut fof(4, &c), 1.0, 2_000);
    for (n, &y) in got.iter().enumerate() {
        let want = if n < 960 { closed_form(&c, n) } else { 0.0 };
        assert!((y - want).abs() < 1e-12, "{n}: {y} {want}");
    }
}

/// **The envelope is the onset and the exponential.** At a formant of a quarter of the rate the
/// sinusoid is `0, 1, 0, -1`, so every fourth sample from frame 1 reads the envelope itself: it
/// rises as `(1 - cos(pi n / beta_frames)) / 2 e^(-alpha n)` under the 96-frame rise and falls as
/// `e^(-alpha n)` after, with `alpha = pi B / rate`.
#[test]
fn the_envelope_rises_as_a_raised_cosine_and_decays_exponentially() {
    let c = controls(12_000.0, 200.0, 0.002, 0.02);
    let got = render(&mut fof(4, &c), 1.0, 960);
    let alpha = std::f64::consts::PI * 200.0 / RATE.get();
    for n in (1..960).step_by(4) {
        let sign = if n % 4 == 1 { 1.0 } else { -1.0 };
        let onset = if n < 96 {
            0.5 * (1.0 - (std::f64::consts::PI * n as f64 / 96.0).cos())
        } else {
            1.0
        };
        let want = onset * (-alpha * n as f64).exp();
        assert!((sign * got[n] - want).abs() < 1e-12, "{n}");
    }
}

/// The distance between the two points either side of the peak of `mag` (sampled at `grid`) where
/// it falls to `level` of the peak, each interpolated linearly between its grid points.
fn crossing_width(grid: &[f64], magnitudes: &[f64], level: f64) -> f64 {
    let (top, &peak) = magnitudes
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let target = level * peak;
    let mut left = top;
    while magnitudes[left] >= target {
        left -= 1;
    }
    let mut right = top;
    while magnitudes[right] >= target {
        right += 1;
    }
    let low = grid[left]
        + (target - magnitudes[left]) / (magnitudes[left + 1] - magnitudes[left])
            * (grid[left + 1] - grid[left]);
    let high = grid[right - 1]
        + (magnitudes[right - 1] - target) / (magnitudes[right - 1] - magnitudes[right])
            * (grid[right] - grid[right - 1]);
    high - low
}

/// **The bandwidth is `alpha / pi`.** The magnitude of one grain's transform peaks at the formant
/// and falls to half-power (`1/sqrt 2`) a width `B` apart and to half amplitude a width `sqrt(3) B`
/// apart: the closed forms of the damped sinusoid's transform, `1 / (alpha + j (w - w0))`, whose
/// magnitude is `1/sqrt 2` of its peak at `|w - w0| = alpha` and `1/2` at `sqrt(3) alpha`. Within 3%
/// (the short onset and the other sideband of the real sinusoid bend it a little).
#[test]
fn the_bandwidth_is_the_decay_over_pi() {
    let (f, b) = (2_000.0, 60.0);
    let c = controls(f, b, 0.0002, 0.12);
    let grain = render(&mut fof(1, &c), 1.0, 5_760);
    let grid: Vec<f64> = (0..1_200).map(|k| 1_850.0 + 0.25 * f64::from(k)).collect();
    let magnitudes: Vec<f64> = grid
        .iter()
        .map(|&hz| dtft_magnitude(&grain, std::f64::consts::TAU * hz / RATE.get()))
        .collect();
    let top = magnitudes
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert!((grid[top] - f).abs() < 1.0, "peak at {}", grid[top]);
    let half_power = crossing_width(&grid, &magnitudes, std::f64::consts::FRAC_1_SQRT_2);
    let half_amplitude = crossing_width(&grid, &magnitudes, 0.5);
    assert!((half_power / b - 1.0).abs() < 0.03, "{half_power}");
    assert!(
        (half_amplitude / (3f64.sqrt() * b) - 1.0).abs() < 0.03,
        "{half_amplitude}"
    );
}

/// **Grains add.** At 100 Hz (480 frames) and a 960-frame duration two grains overlap: the output
/// is the sum of the grain of the closed form at each onset, and from the first full overlap on it
/// repeats every 480 frames bit for bit.
#[test]
fn overlapping_grains_sum_and_the_output_is_periodic() {
    let c = controls(900.0, 120.0, 0.001, 0.02);
    let got = render(&mut fof(4, &c), 100.0, 2_400);
    for (n, &y) in got.iter().enumerate() {
        let want: f64 = (0..=n / 480)
            .filter(|k| n - k * 480 < 960)
            .map(|k| closed_form(&c, n - k * 480))
            .sum();
        assert!((y - want).abs() < 1e-12, "{n}");
    }
    assert_eq!(got[960..1_920], got[1_440..2_400]);
}

/// **A period that is not whole frames puts each grain at its own fractional onset.** At 110 Hz the
/// period is 436.36... frames: the grain `k` starts at `k * 48000 / 110`, so the frame `n` sees it at
/// age `n - k * 48000 / 110`, and the output is the closed form summed at those ages.
#[test]
fn a_fractional_period_keeps_each_onset_exact() {
    let c = controls(1_500.0, 150.0, 0.0005, 0.01);
    let got = render(&mut fof(4, &c), 110.0, 3_000);
    let period = RATE.get() / 110.0;
    for (n, &y) in got.iter().enumerate() {
        let want: f64 = (0..8)
            .map(|k| n as f64 - f64::from(k) * period)
            .filter(|&age| (0.0..480.0).contains(&age))
            .map(|age| closed_form_at(&c, age))
            .sum();
        assert!((y - want).abs() < 1e-9, "{n}: {y} {want}");
    }
}

/// **The grains alive never exceed the cap and a refusal is counted.** Three grains overlap at
/// 150 Hz and a 960-frame duration: two slots drop one grain per period and sound at most two; four
/// slots drop none. `restart` clears the count.
#[test]
fn the_cap_refuses_and_counts() {
    let c = controls(900.0, 120.0, 0.001, 0.02);
    let mut small = fof(2, &c);
    let mut most = 0;
    for _ in 0..6_400 {
        let _ = small.tick::<f64>(Hz::new(150.0));
        most = most.max(small.active());
    }
    assert_eq!(most, 2);
    // A grain starts every 320 frames and lives 960, so a third one finds both slots busy.
    assert!(small.losses().refused > 0);
    let mut roomy = fof(4, &c);
    let mut most = 0;
    for _ in 0..6_400 {
        let _ = roomy.tick::<f64>(Hz::new(150.0));
        most = most.max(roomy.active());
    }
    assert_eq!((roomy.losses(), most), (Losses::ZERO, 3));
    small.restart();
    assert_eq!((small.losses(), small.active()), (Losses::ZERO, 0));
}

/// A grain keeps the design it started with: a retarget in the middle of the first grain leaves
/// its remaining frames as they were, and the next grain is the new design's.
#[test]
fn a_grain_finishes_as_it_began() {
    let old = controls(1_000.0, 100.0, 0.001, 0.02);
    let new = controls(3_000.0, 400.0, 0.003, 0.01);
    let mut moved = fof(4, &old);
    let mut head = render(&mut moved, 100.0, 300);
    moved.retarget(&new);
    head.extend(render(&mut moved, 100.0, 180));
    assert_eq!(head, render(&mut fof(4, &old), 100.0, 480));
    // The grain that starts at frame 480 is the new design's, here alone after the old one ended.
    let next = render(&mut moved, 100.0, 960);
    let alone = render(&mut fof(4, &new), 1.0, 960);
    for n in 480..960 {
        let tail = closed_form(&old, n);
        assert!(
            (next[n - 480] - (alone[n - 480] + tail)).abs() < 1e-12,
            "{n}"
        );
    }
}

/// A fundamental that is not usable gives silence, ends the grains and restarts the period, so
/// the output after it is a fresh oscillator's; refused controls keep the design, and controls
/// refused at the start leave it silent.
#[test]
fn bad_input_gives_silence_and_does_not_latch() {
    let c = controls(1_000.0, 100.0, 0.001, 0.02);
    let mut f = fof(4, &c);
    let _ = render(&mut f, 100.0, 700);
    for bad in [f64::NAN, f64::INFINITY, 0.0, -5.0, 96_000.0] {
        assert_eq!(f.tick::<f64>(Hz::new(bad)), 0.0, "{bad}");
    }
    assert_eq!(f.active(), 0);
    assert_eq!(
        render(&mut f, 100.0, 1_000),
        render(&mut fof(4, &c), 100.0, 1_000)
    );

    let refused = [
        controls(f64::NAN, 100.0, 0.001, 0.02),
        controls(24_000.0, 100.0, 0.001, 0.02),
        controls(1_000.0, 0.0, 0.001, 0.02),
        controls(1_000.0, 100.0, f64::NAN, 0.02),
        controls(1_000.0, 100.0, 0.001, -1.0),
    ];
    for bad in refused {
        let mut kept = fof(4, &c);
        kept.retarget(&bad);
        assert_eq!(
            render(&mut kept, 100.0, 1_000),
            render(&mut fof(4, &c), 100.0, 1_000)
        );
        assert!(
            render(&mut fof(4, &bad), 100.0, 1_000)
                .iter()
                .all(|&y| y == 0.0)
        );
    }
}

/// The `f32` output is the `f64` one to the single float's precision.
#[test]
fn f32_matches_f64() {
    let c = controls(900.0, 80.0, 0.002, 0.03);
    let (mut a, mut b) = (fof(8, &c), fof(8, &c));
    for _ in 0..4_000 {
        let wide = a.tick::<f64>(Hz::new(97.0));
        let narrow = b.tick::<f32>(Hz::new(97.0));
        assert!((wide - f64::from(narrow)).abs() < 1e-5);
    }
}

/// A formant so wide that its grain is over within a frame is silent, at any width: the decay per
/// frame is past the range of `f64` at the widest.
#[test]
fn the_widest_formant_is_silent() {
    for bandwidth in [1e9, f64::MAX] {
        let c = controls(1_000.0, bandwidth, 0.002, 0.02);
        let got = render(&mut fof(4, &c), 100.0, 1_000);
        for (n, y) in got.iter().enumerate() {
            assert_eq!(*y, 0.0, "{bandwidth:e}, frame {n}");
        }
    }
}
