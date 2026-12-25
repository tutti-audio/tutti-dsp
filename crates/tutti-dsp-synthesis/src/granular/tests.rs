use tutti_dsp_window::{CosineWindow, Window};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;

fn source<F: Float>(rate: SampleRate, samples: &[F]) -> GrainSource<F> {
    GrainSource::new(Arc::new(PlanesBuf::from_mono(samples)), rate)
}

fn render<F: Float>(cloud: &mut Granular<F>, settings: &GrainSettings, frames: usize) -> Vec<F> {
    let mut out = vec![F::ZERO; frames];
    cloud.process(settings, &mut PlanesMut::mono(&mut out));
    out
}

fn normalized(x: f64) -> Normalized {
    Normalized::new(x).unwrap()
}

/// The periodic Hann window of a grain of `length` frames at frame `n`.
fn hann(n: usize, length: usize) -> f64 {
    CosineWindow::HANN.value_at(n as f64 / length as f64)
}

/// The window's derived bound: the table of 4096 points read by cubic Hermite is within
/// `0.5 E(1)` of the Hann at `w = 2 pi / 4096`, and the float's own epsilon.
fn window_bound<F: Float>() -> f64 {
    let w = core::f64::consts::TAU / WINDOW_POINTS as f64;
    0.5 * (4.0 / 81.0 * w.powi(3) + w.powi(4) / 384.0) + 4.0 * Into::<f64>::into(F::EPSILON)
}

/// One grain of a constant `c` is `c w[n]` with the periodic Hann `w`, and silence after it.
#[test]
fn one_grain_of_a_constant_is_the_window_times_the_constant() {
    let source = source(RATE, &[0.5_f64; 64]);
    let mut cloud = Granular::new(source, RATE, MaxGrains::new(4).unwrap(), 0);
    // One onset a second: the next is 48000 frames on.
    let settings = GrainSettings::new(Hz::new(1.0), Seconds::new(8.0 / 48_000.0));
    let out = render(&mut cloud, &settings, 16);
    for (n, &y) in out.iter().enumerate() {
        let want = if n < 8 { 0.5 * hann(n, 8) } else { 0.0 };
        assert!(
            (y - want).abs() <= 0.5 * window_bound::<f64>(),
            "frame {n}: {y} against {want}"
        );
    }
}

/// A grain at rate `r` over a tone of `omega` radians a source frame is the tone at `r omega`
/// under the window. The cubic's error is within `omega^3 / 4` (it is exact on quadratics), and
/// a phase that drifts with a wrong ratio is far outside it by frame 2000.
#[test]
fn a_grain_of_a_sine_at_rate_r_is_the_sine_at_r_times_the_frequency() {
    let omega = 2.0 * core::f64::consts::PI * 0.01;
    let tone: Vec<f64> = (0..8192).map(|n| (omega * n as f64).sin()).collect();
    let cents = Cents::new(700.0);
    let ratio = cents.to_pitch_ratio();
    let length = 4096;
    let mut cloud = Granular::new(source(RATE, &tone), RATE, MaxGrains::new(2).unwrap(), 0);
    let settings = GrainSettings {
        pitch: cents,
        ..GrainSettings::new(Hz::new(1.0), Seconds::new(length as f64 / 48_000.0))
    };
    let out = render(&mut cloud, &settings, length);
    let bound = (omega * ratio).powi(3) / 4.0 + window_bound::<f64>();
    for (n, &y) in out.iter().enumerate() {
        let want = hann(n, length) * (omega * ratio * n as f64).sin();
        assert!((y - want).abs() <= bound, "frame {n}: {y} against {want}");
    }
}

/// A ramp recorded at half the output rate, started 10 source frames in, is read half a source
/// frame an output frame: `w[n] (10 + n / 2) / 1000`. A cubic is exact on a line.
#[test]
fn a_source_at_half_the_rate_is_read_at_half_a_frame_a_frame_from_its_position() {
    let source_rate = SampleRate::new(24_000.0).unwrap();
    let ramp: Vec<f64> = (0..256).map(|n| n as f64 / 1000.0).collect();
    let source = source(source_rate, &ramp);
    let mut cloud = Granular::new(source, RATE, MaxGrains::new(1).unwrap(), 0);
    let settings = GrainSettings {
        position: normalized(10.0 / 256.0),
        ..GrainSettings::new(Hz::new(1.0), Seconds::new(32.0 / 48_000.0))
    };
    let out = render(&mut cloud, &settings, 32);
    for (n, &y) in out.iter().enumerate() {
        let want = hann(n, 32) * (10.0 + n as f64 / 2.0) / 1000.0;
        assert!((y - want).abs() <= 1e-9, "frame {n}: {y} against {want}");
    }
}

/// Periodic Hann grains of 64 frames every 32 sum to 1 wherever two overlap: from frame 32 to
/// the last onset's start plus 32. Whole-frame intervals: 32768 Hz over 1024 Hz.
#[test]
fn hann_grains_at_half_overlap_of_a_constant_sum_to_the_constant() {
    let rate = SampleRate::new(32_768.0).unwrap();
    let mut cloud = Granular::new(
        source(rate, &[0.75_f64; 4096]),
        rate,
        MaxGrains::new(4).unwrap(),
        0,
    );
    let settings = GrainSettings::new(Hz::new(1024.0), Seconds::new(64.0 / 32_768.0));
    let out = render(&mut cloud, &settings, 512);
    for (n, &y) in out.iter().enumerate().take(480).skip(32) {
        assert!(
            (y - 0.75).abs() <= 2.0 * 0.75 * window_bound::<f64>(),
            "frame {n}: {y}"
        );
    }
}

/// Blocks of any size make the same cloud: the scheduler places onsets by frame, not by block.
#[test]
fn a_block_split_does_not_move_a_grain() {
    let rate = SampleRate::new(32_768.0).unwrap();
    let source = source(rate, &[0.75_f64; 4096]);
    let settings = GrainSettings::new(Hz::new(1024.0), Seconds::new(64.0 / 32_768.0));
    let mut cloud = Granular::new(source, rate, MaxGrains::new(4).unwrap(), 0);
    let mut out = Vec::new();
    for size in [1, 31, 33, 100, 347] {
        out.extend(render(&mut cloud, &settings, size));
    }
    // The grains started at frames 0, 32, 64, ...: the first 512 frames of the same sum.
    for (n, &y) in out.iter().enumerate().take(480).skip(32) {
        assert!(
            (y - 0.75).abs() <= 2.0 * 0.75 * window_bound::<f64>(),
            "frame {n}: {y}"
        );
    }
}

/// With one slot, a grain of 100 frames every 10 over 200 frames: onsets at 0, 10, .. 190 are 20;
/// the grains started are those at 0 and 100, so 18 are dropped, and none waits.
#[test]
fn an_onset_that_finds_no_free_slot_is_counted_and_not_started() {
    let source = source(RATE, &[1.0_f64; 1024]);
    let mut cloud = Granular::new(source, RATE, MaxGrains::new(1).unwrap(), 0);
    let settings = GrainSettings::new(Hz::new(4_800.0), Seconds::new(100.0 / 48_000.0));
    render(&mut cloud, &settings, 200);
    assert_eq!(cloud.losses(), Losses::refused(18));
    cloud.restart();
    assert_eq!((cloud.losses(), cloud.active()), (Losses::ZERO, 0));
}

/// A density past the sample rate is limited to it, so a block starts at most one onset a frame:
/// at one onset a frame over 128 frames and four slots, 128 onsets come, 4 start and 124 are
/// dropped, however far past the rate the density is (a density of `1e30` once never returned).
#[test]
fn a_density_past_the_rate_is_one_onset_a_frame() {
    for density in [48_000.0, 1e9, 1e30, f64::MAX] {
        let source = source(RATE, &[1.0_f64; 1024]);
        let mut cloud = Granular::new(source, RATE, MaxGrains::new(4).unwrap(), 0);
        let settings = GrainSettings::new(Hz::new(density), Seconds::new(1.0));
        render(&mut cloud, &settings, 128);
        assert_eq!(
            (cloud.active(), cloud.losses()),
            (4, Losses::refused(124)),
            "density {density}"
        );
    }
}

/// The limit is the scheduler's: onsets of a density past the rate are the frames one apart.
#[test]
fn the_scheduler_limits_its_density_to_the_rate() {
    let settings = GrainSettings::new(Hz::new(1e12), Seconds::new(0.01));
    let list = onsets(0, &settings, 8);
    let frames: Vec<usize> = list.iter().map(|o| o.frame.get()).collect();
    assert_eq!(frames, [0, 1, 2, 3, 4, 5, 6, 7]);
}

fn onsets(seed: u64, settings: &GrainSettings, count: usize) -> Vec<GrainStart> {
    let mut scheduler = GrainScheduler::new(seed);
    let mut list = vec![scheduler.restart(Samples::ZERO, settings, RATE).unwrap()];
    while list.len() < count {
        list.push(scheduler.next(settings, RATE).unwrap());
    }
    list
}

fn jittered() -> GrainSettings {
    GrainSettings {
        position: normalized(0.5),
        position_jitter: normalized(0.25),
        timing_jitter: normalized(0.5),
        ..GrainSettings::new(Hz::new(50.0), Seconds::new(0.02))
    }
}

/// A seed names one stream of onset frames and positions; another seed names another.
#[test]
fn the_same_seed_gives_the_same_onsets_and_another_seed_others() {
    let a = onsets(7, &jittered(), 64);
    assert_eq!(a, onsets(7, &jittered(), 64));
    assert_ne!(a, onsets(8, &jittered(), 64));
    let mut scheduler = GrainScheduler::new(7);
    scheduler.restart(Samples::ZERO, &jittered(), RATE);
    scheduler.next(&jittered(), RATE);
    scheduler.reseed();
    assert_eq!(
        scheduler.restart(Samples::ZERO, &jittered(), RATE),
        Some(a[0])
    );
}

/// Onset `k` is the whole frame of `k T + j T u` with `u` in `[-1, 1)`, `T = 960`: its distance
/// from `k T` is within `j T` and a frame, its position within `0.25` of `0.5`, and the
/// displacements average to zero (`n` uniform draws of variance `(j T)^2 / 3`, checked to 5
/// standard deviations, and the floor's half frame).
#[test]
fn jittered_onsets_stay_within_their_spread_and_keep_the_mean_density() {
    let n = 20_000;
    let list = onsets(3, &jittered(), n);
    let (t, j) = (960.0, 0.5);
    let (mut sum, mut sum_abs, mut widest) = (0.0, 0.0, 0.0f64);
    let (mut low, mut high) = (1.0f64, 0.0f64);
    for (k, o) in list.iter().enumerate() {
        let displacement = o.frame.get() as f64 - k as f64 * t;
        sum_abs += displacement.abs();
        widest = widest.max(displacement.abs());
        (low, high) = (low.min(o.position.get()), high.max(o.position.get()));
        assert!(
            displacement.abs() <= t * j + 1.0,
            "onset {k}: {displacement}"
        );
        assert!((o.position.get() - 0.5).abs() <= 0.25);
        sum += displacement;
    }
    let sigma = t * j / (3.0 * n as f64).sqrt();
    assert!(
        (sum / n as f64 + 0.5).abs() < 5.0 * sigma,
        "mean {}",
        sum / n as f64
    );
    // The draws are uniform in `[-1, 1)`, so the displacement is uniform on `+-j t`: its extreme
    // reaches the spread and its mean magnitude is half of it (a standard deviation of
    // `j t / sqrt(12 n)`, checked to 5), which a smaller jitter does not.
    assert!(widest > 0.99 * t * j, "the widest displacement {widest}");
    let mean_abs = sum_abs / n as f64;
    assert!(
        (mean_abs - t * j / 2.0).abs() < 5.0 * t * j / (12.0 * n as f64).sqrt() + 0.5,
        "mean magnitude {mean_abs}"
    );
    // The position moves by `+-0.25` of the source around 0.5 and reaches both ends.
    assert!(low < 0.251 && high > 0.749, "positions {low}..{high}");
}

/// With no jitter onset `k` is at `floor(k * 48000 / 9)` for every `k`, the whole-frame ones
/// included (`k = 195` is 1040000), where `k * (48000 / 9)` is a rounding under a whole frame.
#[test]
fn onsets_without_jitter_are_at_the_floor_of_k_intervals_for_every_k() {
    let settings = GrainSettings::new(Hz::new(9.0), Seconds::new(0.01));
    for (k, o) in onsets(0, &settings, 1_000).iter().enumerate() {
        assert_eq!(o.frame.get(), k * 48_000 / 9, "onset {k}");
    }
}

/// Half an hour of onsets, 7 a second and 1000 a second, with no rendering: the last is at the
/// closed form's frame, which a running sum of f64 intervals does not keep.
#[test]
fn an_onset_half_an_hour_in_is_at_the_closed_forms_frame() {
    for density in [7_u64, 1_000] {
        let settings = GrainSettings::new(Hz::new(density as f64), Seconds::new(0.01));
        let count = (1_800 * density) as usize;
        let mut scheduler = GrainScheduler::new(0);
        let mut last = scheduler.restart(Samples::ZERO, &settings, RATE).unwrap();
        for _ in 1..count {
            last = scheduler.next(&settings, RATE).unwrap();
        }
        let k = (count - 1) as u128;
        assert_eq!(
            last.frame.get() as u128,
            k * 48_000 / density as u128,
            "density {density}"
        );
    }
}

/// A change of density starts a run from the last onset's nominal time: 100 Hz at 48 kHz is 480
/// frames, then 50 Hz from onset 3 at 1440 is 960.
#[test]
fn a_density_change_continues_from_the_last_onset() {
    let fast = GrainSettings::new(Hz::new(100.0), Seconds::new(0.01));
    let slow = GrainSettings::new(Hz::new(50.0), Seconds::new(0.01));
    let mut scheduler = GrainScheduler::new(0);
    scheduler.restart(Samples::ZERO, &fast, RATE);
    let frames: Vec<usize> = [fast, fast, fast, slow, slow]
        .iter()
        .map(|s| scheduler.next(s, RATE).unwrap().frame.get())
        .collect();
    assert_eq!(frames, [480, 960, 1440, 2400, 3360]);
}

/// A phasor window of grains from 5000 to a million frames (a turn per frame of `1e-3` to `6e-6`
/// radians, where the rounded `cos` of the turn is `1` or a few units off it) is within the derived
/// bound of the closed form at every frame, in `f32` where the bound is `1.5e-5` and in `f64`.
#[test]
fn a_long_grains_window_stays_within_the_derived_bound_of_the_hann() {
    fn run<F: Float>(length: usize) {
        let mut cloud = Granular::new(
            source(RATE, &vec![F::ONE; length]),
            RATE,
            MaxGrains::new(1).unwrap(),
            0,
        );
        let settings = GrainSettings::new(Hz::new(0.1), Seconds::new(length as f64 / 48_000.0));
        let out = render(&mut cloud, &settings, length);
        let bound = 0.5 * window_bound::<F>();
        let worst = out
            .iter()
            .enumerate()
            .map(|(n, &y)| (Into::<f64>::into(y) - hann(n, length)).abs())
            .fold(0.0, f64::max);
        assert!(
            worst <= bound,
            "length {length}: worst {worst} against {bound}"
        );
    }
    for length in [5_000, 12_800, 20_000, 50_000, 1_000_000] {
        run::<f32>(length);
    }
    run::<f64>(1_000_000);
}

/// A density that is not above zero starts nothing.
#[test]
fn a_density_of_zero_starts_no_grain() {
    let settings = GrainSettings::new(Hz::new(0.0), Seconds::new(0.01));
    let mut cloud = Granular::new(
        source(RATE, &[1.0_f32; 64]),
        RATE,
        MaxGrains::new(2).unwrap(),
        0,
    );
    assert!(render(&mut cloud, &settings, 128).iter().all(|&x| x == 0.0));
}

#[test]
fn the_most_grains_is_a_count_from_one_to_1024() {
    check_range_contract(&RangeContract {
        new: MaxGrains::new,
        get: MaxGrains::get,
        valid: &[1, 2, 1_023, 1_024],
        invalid: &[0, 1_025, u16::MAX],
    });
}

/// **The scheduler's density is its setting.** With no jitter, `N` intervals of a 50 Hz density at
/// 48 kHz span exactly `960 N` frames: onset `k` is at frame `960 k`, so a run of 20 s holds
/// exactly 1000 onsets. With a timing jitter of `j = 0.5` each onset is within `j T` of its own
/// nominal time (not of the last one), so over the same 20 s the count is within `j + 1` of 1000,
/// and the mean interval is `T` to the standard deviation of the mean, `j T / sqrt(3 N)`, five
/// times over. The seed is fixed, so the run is the same every time.
#[test]
fn the_scheduled_onsets_have_the_density_of_the_setting() {
    let density = 50.0;
    let interval = 960.0;
    let run = 20 * 48_000;
    let count_in = |list: &[GrainStart]| list.iter().filter(|o| o.frame.get() < run).count();
    let steady = GrainSettings::new(Hz::new(density), Seconds::new(0.02));
    let steady_onsets = onsets(11, &steady, 1_200);
    assert_eq!(count_in(&steady_onsets), 1_000);
    for (k, o) in steady_onsets.iter().enumerate() {
        assert_eq!(o.frame.get(), 960 * k);
    }

    let jitter = 0.5;
    let list = onsets(11, &jittered(), 1_200);
    let counted = count_in(&list) as f64;
    assert!(
        (counted - 1_000.0).abs() <= jitter + 1.0,
        "{counted} onsets in 20 s"
    );
    let last = 999;
    let mean = list[last].frame.get() as f64 / last as f64;
    let sigma = jitter * interval / (3.0 * last as f64).sqrt();
    assert!(
        (mean - interval).abs() <= 5.0 * sigma + 1.0 / last as f64 * interval * jitter,
        "mean interval {mean} against {interval}"
    );
}

/// **A grain's envelope is its window.** One grain of a source of ones is `w(n / N)` at every frame
/// of its `N` frames, for each window: the table read by cubic Hermite is within the bound of the
/// harmonics the window holds (`E(h)` at `w = 2 pi h / 4096` for the harmonic `h`, a sum over
/// the window's terms) of the window's own value.
#[test]
fn a_grain_of_ones_is_the_window_it_is_given() {
    let length = 1_000;
    let windows = [
        CosineWindow::HANN,
        CosineWindow::HAMMING,
        CosineWindow::BLACKMAN,
        CosineWindow::BLACKMAN_HARRIS,
        CosineWindow::RECTANGULAR,
    ];
    for window in windows {
        let bound: f64 = (1..window.term_count())
            .map(|h| {
                let w = core::f64::consts::TAU * h as f64 / WINDOW_POINTS as f64;
                0.5 * (4.0 / 81.0 * w.powi(3) + w.powi(4) / 384.0)
            })
            .sum::<f64>()
            + 1e-14;
        let mut cloud = Granular::new(
            source(RATE, &vec![1.0_f64; 2 * length]),
            RATE,
            MaxGrains::new(2).unwrap(),
            0,
        )
        .with_window(&window);
        let settings = GrainSettings::new(Hz::new(1.0), Seconds::new(length as f64 / 48_000.0));
        let out = render(&mut cloud, &settings, length + 10);
        for (n, &y) in out.iter().enumerate().take(length) {
            let want = window.value_at(n as f64 / length as f64);
            assert!(
                (y - want).abs() <= bound,
                "{window:?} frame {n}: {y} against {want}"
            );
        }
        assert!(out[length..].iter().all(|&y| y == 0.0));
    }
}

/// A mono source feeds every output plane; a stereo one feeds the plane of its own index, and an
/// output plane past its channels is silent.
#[test]
fn the_planes_of_the_source_feed_the_planes_of_the_output() {
    let settings = GrainSettings::new(Hz::new(1.0), Seconds::new(64.0 / 48_000.0));
    let frames = 64;
    let render_planes = |audio: PlanesBuf<f64>, out_channels: usize| {
        let mut cloud = Granular::new(
            GrainSource::new(Arc::new(audio), RATE),
            RATE,
            MaxGrains::new(2).unwrap(),
            0,
        );
        let mut data = vec![9.0_f64; out_channels * frames];
        let channels = tutti_buffers::ChannelCount::clamped(out_channels);
        cloud.process(&settings, &mut PlanesMut::new(&mut data, channels).unwrap());
        data
    };
    let mono = render_planes(PlanesBuf::from_mono(&[0.5; 256]), 2);
    assert_eq!(&mono[..frames], &mono[frames..]);
    assert!(mono[..frames].iter().any(|&y| y > 0.4));

    let stereo = PlanesBuf::from_channels(&[vec![0.25; 256], vec![0.75; 256]]).unwrap();
    let three = render_planes(stereo, 3);
    let peak = |plane: &[f64]| plane.iter().cloned().fold(0.0, f64::max);
    assert!((peak(&three[..frames]) - 0.25).abs() < 1e-3);
    assert!((peak(&three[frames..2 * frames]) - 0.75).abs() < 1e-3);
    assert!(three[2 * frames..].iter().all(|&y| y == 0.0));
}

/// A NaN in the source is passed on for the frames a grain reads it and is gone with the grain:
/// the grain that read it ends, and a block after it is finite.
#[test]
fn a_nan_in_the_source_does_not_outlast_the_grain_that_read_it() {
    let mut samples = vec![0.5_f64; 4_096];
    samples[10] = f64::NAN;
    let mut cloud = Granular::new(source(RATE, &samples), RATE, MaxGrains::new(2).unwrap(), 0);
    // One grain of 64 frames at frame 0, the next a second on, from the start of the source.
    let settings = GrainSettings::new(Hz::new(1.0), Seconds::new(64.0 / 48_000.0));
    let first = render(&mut cloud, &settings, 64);
    assert!(first.iter().any(|y| y.is_nan()));
    let after = render(&mut cloud, &settings, 512);
    assert!(after.iter().all(|y| *y == 0.0));
    assert_eq!(cloud.active(), 0);
}

/// A clone is a cloud of its own at the same place: the grains in flight are the same, and moving
/// one does not move the other.
#[test]
fn a_clone_is_a_cloud_of_its_own() {
    let rate = SampleRate::new(32_768.0).unwrap();
    let settings = GrainSettings {
        timing_jitter: normalized(0.3),
        position_jitter: normalized(0.5),
        ..GrainSettings::new(Hz::new(1024.0), Seconds::new(64.0 / 32_768.0))
    };
    let ramp: Vec<f64> = (0..4096).map(|n| n as f64 / 4096.0).collect();
    let mut a = Granular::new(source(rate, &ramp), rate, MaxGrains::new(8).unwrap(), 5);
    render(&mut a, &settings, 200);
    let mut b = a.clone();
    assert_eq!(
        render(&mut a, &settings, 300),
        render(&mut b, &settings, 300)
    );
    render(&mut b, &settings, 100);
    let mut c = Granular::new(source(rate, &ramp), rate, MaxGrains::new(8).unwrap(), 5);
    render(&mut c, &settings, 500);
    assert_eq!(
        render(&mut a, &settings, 100),
        render(&mut c, &settings, 100)
    );
}

/// A restart starts the stream over: the same cloud again, grain for grain.
#[test]
fn a_restart_renders_the_same_cloud_again() {
    let settings = GrainSettings {
        timing_jitter: normalized(0.3),
        position_jitter: normalized(0.5),
        ..GrainSettings::new(Hz::new(400.0), Seconds::new(0.004))
    };
    let ramp: Vec<f64> = (0..4096).map(|n| n as f64 / 4096.0).collect();
    let mut cloud = Granular::new(source(RATE, &ramp), RATE, MaxGrains::new(16).unwrap(), 9);
    let first = render(&mut cloud, &settings, 2_000);
    render(&mut cloud, &settings, 777);
    cloud.restart();
    assert_eq!(render(&mut cloud, &settings, 2_000), first);
}
