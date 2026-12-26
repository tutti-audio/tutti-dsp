use core::f64::consts::{FRAC_PI_2, PI, TAU};
use core::num::{NonZeroU32, NonZeroUsize};

use tutti_buffers::ChannelCount;
use tutti_dsp_interpolation::{FadeLaw, Offset, WindowedSinc};
use tutti_dsp_window::CosineWindow;

use super::*;
use crate::{Crossfade, Direction, LayoutError, Loop, LoopError, LoopMode, LoopType};

fn layout(frames: usize) -> SampleLayout {
    SampleLayout::new(Samples::new(frames)).unwrap()
}

fn looped(start: usize, end: usize) -> Loop {
    Loop::new(Samples::new(start)..Samples::new(end)).unwrap()
}

fn faded(start: usize, end: usize, frames: usize, law: FadeLaw) -> Loop {
    let frames = NonZeroUsize::new(frames).unwrap();
    looped(start, end)
        .with_crossfade(Crossfade { frames, law })
        .unwrap()
}

fn continuous(frames: usize, loop_: Loop) -> SampleLayout {
    layout(frames)
        .with_loop(LoopMode::Continuous(loop_))
        .unwrap()
}

fn rate(r: f64) -> ReadRate {
    ReadRate::new(r).unwrap()
}

fn at(position: f64) -> ReadPosition {
    ReadPosition::new((position * FRAME as f64) as u64)
}

fn sinc(crossings: f64, max_rate: f64) -> BandLimit<f64> {
    let kernel = WindowedSinc::new(1.0, crossings, CosineWindow::BLACKMAN_HARRIS).unwrap();
    BandLimit::new(&kernel, rate(max_rate)).unwrap()
}

fn ramp(frames: usize) -> Vec<f64> {
    (0..frames).map(|i| i as f64).collect()
}

/// The next `n` frames of a mono sample, with the offsets `offsets` in octaves.
fn modulated<S: SamplePoint<f64>>(
    reader: &mut SampleReader,
    sample: &[S],
    interpolation: Interpolation<'_, f64>,
    r: f64,
    offsets: &[f64],
) -> (Vec<f64>, Read) {
    let mut out = vec![f64::NAN; offsets.len()];
    let modulation = Modulation {
        law: Offset::Octaves,
        frames: offsets,
    };
    let read = reader
        .read(
            Planes::mono(sample),
            interpolation,
            rate(r),
            modulation,
            &mut PlanesMut::mono(&mut out),
        )
        .unwrap();
    (out, read)
}

fn read<S: SamplePoint<f64>>(
    reader: &mut SampleReader,
    sample: &[S],
    interpolation: Interpolation<'_, f64>,
    r: f64,
    n: usize,
) -> Vec<f64> {
    modulated(reader, sample, interpolation, r, &vec![0.0; n]).0
}

fn assert_near(got: &[f64], want: impl Fn(usize) -> f64, tolerance: f64, case: &str) {
    for (n, &y) in got.iter().enumerate() {
        let w = want(n);
        assert!(
            (y - w).abs() <= tolerance,
            "{case}: frame {n} is {y}, not {w}"
        );
    }
}

const PERIOD: usize = 32;

fn tone(i: usize) -> f64 {
    (TAU * i as f64 / PERIOD as f64).sin()
}

/// The three interpolations and their error on a sine of [`PERIOD`] frames: linear `w^2 / 8`,
/// Catmull-Rom of third order under `w^3 / 48`, and a 16-crossing sinc under `2e-4`.
fn kernels(band: &BandLimit<f64>) -> [(Interpolation<'_, f64>, f64); 3] {
    let w = TAU / PERIOD as f64;
    [
        (Interpolation::Linear, w * w / 8.0),
        (Interpolation::CubicHermite, w * w * w / 48.0),
        (Interpolation::Sinc(band), 2e-4),
    ]
}

/// A loop of whole periods of a sine reads as the sine for ever, whatever follows the loop in the
/// sample: the frames past the loop's end are the loop's.
#[test]
fn a_loop_of_whole_periods_is_seamless() {
    let band = sinc(16.0, 4.0);
    let r = 0.713_728_1;
    for periods in [1, 3] {
        let end = (2 + periods) * PERIOD;
        let sample: Vec<f64> = (0..end + PERIOD)
            .map(|i| if i < end { tone(i) } else { 9.0 })
            .collect();
        let layout = continuous(sample.len(), looped(2 * PERIOD, end));
        for (interpolation, bound) in kernels(&band) {
            let mut reader = SampleReader::new(layout);
            reader.locate(at(PERIOD as f64));
            let y = read(&mut reader, &sample, interpolation, r, 600);
            assert_near(
                &y,
                |n| (TAU * n as f64 * r / PERIOD as f64).sin(),
                bound,
                "seam",
            );
        }
    }
}

/// Once the loop has gone round, the frames before its start are its end, whatever the sample
/// holds there: after a wrap, and after a `locate` that folds onto the loop, with the key down or
/// released just after the wrap.
#[test]
fn behind_the_seam_reads_the_loops_end() {
    let band = sinc(16.0, 4.0);
    let (start, end) = (2 * PERIOD, 4 * PERIOD);
    let sample: Vec<f64> = (0..end + PERIOD)
        .map(|i| if i < start { 9.0 } else { tone(i) })
        .collect();
    let layout = layout(sample.len())
        .with_loop(LoopMode::UntilRelease(looped(start, end)))
        .unwrap();
    for (interpolation, bound) in kernels(&band) {
        for release in [false, true] {
            let mut reader = SampleReader::new(layout);
            reader.locate(at(end as f64 + 0.3));
            if release {
                reader.release();
            }
            let y = read(&mut reader, &sample, interpolation, 0.25, 40);
            assert_near(
                &y,
                |n| (TAU * (0.3 + 0.25 * n as f64) / PERIOD as f64).sin(),
                bound,
                "behind",
            );
        }
    }
}

/// At rate 1 from a whole frame every interpolation gives the stored frames, the sinc to rounding.
#[test]
fn unit_rate_reads_the_stored_frames() {
    let band = sinc(16.0, 4.0);
    let sample: Vec<f64> = (0..64).map(|i| f64::from(i * 37 % 64) / 64.0).collect();
    for (interpolation, _) in kernels(&band) {
        let y = read(
            &mut SampleReader::new(layout(64)),
            &sample,
            interpolation,
            1.0,
            64,
        );
        assert_near(&y, |n| sample[n], 1e-12, "unit");
    }
}

/// A ramp read at a rate is the line at that rate, exactly, and the position is the rate's count of
/// `2^-32` frames times the frames read.
#[test]
fn pitch_is_the_rate() {
    let sample = ramp(4_096);
    let region = layout(4_096)
        .with_region(Samples::new(1)..Samples::new(4_096))
        .unwrap();
    for interpolation in [Interpolation::Linear, Interpolation::CubicHermite] {
        let mut reader = SampleReader::new(region);
        let y = read(&mut reader, &sample, interpolation, 1.5, 2_000);
        assert_near(&y, |n| 1.0 + 1.5 * n as f64, 0.0, "1.5");
    }
    // A million frames at an irrational rate do not drift.
    let r = core::f64::consts::PI / 7.0;
    let mut reader = SampleReader::new(continuous(4_096, looped(0, 4_096)));
    for _ in 0..1_000 {
        read(&mut reader, &sample, Interpolation::Linear, r, 1_000);
    }
    let step = (r * 4_294_967_296.0).round() as u64;
    assert_eq!(reader.position().get(), (step * 1_000_000) % (4_096 << 32));
}

/// A block read at once and frame by frame is the same, bit for bit, over seams and fades.
#[test]
fn blocks_do_not_change_the_output() {
    let band = sinc(8.0, 2.0);
    let sample: Vec<f64> = (0..128).map(|i| (i as f64 * 0.37).sin()).collect();
    let offsets: Vec<f64> = (0..400).map(|i| (i as f64 * 0.05).sin()).collect();
    for loop_ in [looped(32, 64), faded(32, 64, 16, FadeLaw::EqualPower)] {
        for (interpolation, _) in kernels(&band) {
            let layout = continuous(128, loop_);
            let (whole, _) = modulated(
                &mut SampleReader::new(layout),
                &sample,
                interpolation,
                0.8,
                &offsets,
            );
            let mut reader = SampleReader::new(layout);
            let single: Vec<f64> = offsets
                .chunks(1)
                .flat_map(|o| modulated(&mut reader, &sample, interpolation, 0.8, o).0)
                .collect();
            assert_eq!(whole, single);
        }
    }
}

/// A sample sounds at the positions below its end: `ceil(length / rate)` frames, then silence.
#[test]
fn the_last_frame_is_the_ceiling() {
    let sample = vec![1.0f64; 10];
    for (r, frames) in [
        (1.0, 10),
        (2.0, 5),
        (2.5, 4),
        (3.0, 4),
        (0.75, 14),
        (64.0, 1),
    ] {
        let mut reader = SampleReader::new(layout(10));
        let (y, read) = modulated(&mut reader, &sample, Interpolation::Linear, r, &[0.0; 16]);
        assert_eq!(read.frames, Samples::new(frames), "rate {r}");
        assert!(y[frames..].iter().all(|&v| v == 0.0), "rate {r}: {y:?}");
        assert!(y[..frames - 1].iter().all(|&v| v == 1.0), "rate {r}: {y:?}");
        assert!(reader.is_ended());
    }
    // An end on the block's boundary is told by `is_ended`.
    let mut reader = SampleReader::new(layout(10));
    let (_, got) = modulated(&mut reader, &sample, Interpolation::Linear, 1.0, &[0.0; 10]);
    assert_eq!(got.frames, Samples::new(10));
    assert!(reader.is_ended());
    let (y, got) = modulated(&mut reader, &sample, Interpolation::Linear, 1.0, &[0.0; 4]);
    assert_eq!((got.frames, y), (Samples::ZERO, vec![0.0; 4]));
}

/// A continuous loop goes on after a release.
#[test]
fn continuous_ignores_release() {
    let sample = ramp(16);
    let mut reader = SampleReader::new(continuous(16, looped(4, 8)));
    reader.release();
    let y = read(&mut reader, &sample, Interpolation::Linear, 1.0, 40);
    assert_near(
        &y,
        |n| if n < 4 { n } else { 4 + (n - 4) % 4 } as f64,
        0.0,
        "continuous",
    );
    assert!(!reader.is_ended());
}

/// Released, a loop plays on through its next end to the region's end (SoundFont 2.04, section
/// 9.1.2).
#[test]
fn until_release_plays_through_the_next_loop_end() {
    let sample = ramp(16);
    let layout = layout(16)
        .with_loop(LoopMode::UntilRelease(looped(4, 8)))
        .unwrap();
    let mut reader = SampleReader::new(layout);
    let y = read(&mut reader, &sample, Interpolation::Linear, 1.0, 10);
    assert_eq!(y, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 4.0, 5.0]);
    reader.release();
    let (y, got) = modulated(&mut reader, &sample, Interpolation::Linear, 1.0, &[0.0; 12]);
    assert_eq!(got.frames, Samples::new(10));
    assert_near(
        &y,
        |n| if n < 10 { 6 + n } else { 0 } as f64,
        0.0,
        "released",
    );
    assert!(reader.is_ended());
}

/// The closed form of a fade's gains at `u`: the smootherstep `s = u^3 (6 u^2 - 15 u + 10)`, as
/// `(1 - s, s)` or `(cos(pi s / 2), sin(pi s / 2))`.
fn gains(law: FadeLaw, u: f64) -> (f64, f64) {
    let s = u.powi(3) * (6.0 * u * u - 15.0 * u + 10.0);
    match law {
        FadeLaw::EqualAmplitude => (1.0 - s, s),
        FadeLaw::EqualPower => ((s * FRAC_PI_2).cos(), (s * FRAC_PI_2).sin()),
        FadeLaw::RaisedCosine => ((1.0 + (u * PI).cos()) / 2.0, (1.0 - (u * PI).cos()) / 2.0),
    }
}

/// A release inside a crossfade lets that pass finish its blend and wrap; the pass after it goes
/// through with no blend. A release before the fade goes through at once.
#[test]
fn a_release_in_the_fade_takes_one_more_wrap() {
    let sample = ramp(32);
    let law = FadeLaw::EqualPower;
    let layout = layout(32)
        .with_loop(LoopMode::UntilRelease(faded(8, 16, 4, law)))
        .unwrap();
    // The ramp's frames 12..16 blend toward 4..8.
    let blend = |frame: usize| {
        let (out, incoming) = gains(law, (frame - 11) as f64 / 5.0);
        out * frame as f64 + incoming * (frame - 8) as f64
    };
    let mut reader = SampleReader::new(layout);
    reader.locate(at(14.0));
    reader.release();
    let y = read(&mut reader, &sample, Interpolation::Linear, 1.0, 26);
    let want: Vec<f64> = [blend(14), blend(15)]
        .into_iter()
        .chain((8..32).map(|i| i as f64))
        .collect();
    assert_near(&y, |n| want[n], 1e-12, "in the fade");
    assert!(reader.is_ended());

    let mut reader = SampleReader::new(layout);
    reader.locate(at(10.0));
    reader.release();
    let y = read(&mut reader, &sample, Interpolation::Linear, 1.0, 22);
    assert_near(&y, |n| (10 + n) as f64, 0.0, "before the fade");
}

/// The blend is the tail at its gain plus the signal one loop earlier at its gain, both read at the
/// fractional position, with the gains at `(t - (e - c) + 1) / (c + 1)`.
#[test]
fn a_crossfade_is_the_two_gain_blend() {
    let (start, end, c, tail, lead) = (16, 32, 8, 1.0, 3.0);
    let sample: Vec<f64> = (0..end)
        .map(|i| if i < start { lead } else { tail })
        .collect();
    for law in [FadeLaw::EqualAmplitude, FadeLaw::EqualPower] {
        let mut reader = SampleReader::new(continuous(end, faded(start, end, c, law)));
        reader.locate(at(start as f64 + 1.0));
        let y = read(&mut reader, &sample, Interpolation::Linear, 0.375, 40);
        let want = |n: usize| {
            let t = start as f64 + 1.0 + 0.375 * n as f64;
            let u = (t - (end - c) as f64 + 1.0) / (c + 1) as f64;
            if u <= 0.0 {
                return tail;
            }
            // The earlier signal is the line into the loop's start over its last frame.
            let earlier = t - (end - start) as f64;
            let incoming = lead + (tail - lead) * (earlier - (start - 1) as f64).max(0.0);
            let (g_out, g_in) = gains(law, u);
            g_out * tail + g_in * incoming
        };
        assert_near(&y, want, 1e-12, "blend");
    }
}

/// A crossfaded loop of a signal that does not fit it has no step at its wrap, and behind its
/// start it reads the lead-in, not the unfaded tail.
#[test]
fn a_crossfaded_wrap_has_no_step() {
    let (start, end, c, r) = (40, 72, 24, 0.25);
    let w = TAU / 23.0;
    let sample: Vec<f64> = (0..end).map(|i| (w * i as f64).sin()).collect();
    let layout = continuous(end, faded(start, end, c, FadeLaw::EqualAmplitude));
    // The sine moves by at most `r w` a frame and each gain by `15/8 r / (c + 1)`.
    let bound = r * w + 2.0 * 1.875 * r / (c + 1) as f64;
    for interpolation in [Interpolation::Linear, Interpolation::CubicHermite] {
        let mut reader = SampleReader::new(layout);
        let y = read(&mut reader, &sample, interpolation, r, 600);
        for (n, pair) in y.windows(2).enumerate().skip(4) {
            let step = (pair[1] - pair[0]).abs();
            assert!(step <= bound, "a step of {step} at {n}");
        }
    }
    // A ramp with a spike at the loop's last frame: just after the wrap a cubic read is the ramp.
    let mut sample = ramp(32);
    sample[23] = 900.0;
    let mut reader = SampleReader::new(continuous(32, faded(8, 24, 4, FadeLaw::EqualPower)));
    reader.locate(at(24.5));
    let y = read(&mut reader, &sample, Interpolation::CubicHermite, 1.0, 1);
    assert_eq!(y, [8.5]);
}

/// Reverse reads the sample backwards; its region and loop are stored frames.
#[test]
fn reverse_reads_the_mirrored_sample() {
    let sample = ramp(16);
    let reverse = layout(16).with_direction(Direction::Reverse).unwrap();
    for interpolation in [Interpolation::Linear, Interpolation::CubicHermite] {
        let mut reader = SampleReader::new(reverse);
        reader.locate(at(1.0));
        let y = read(&mut reader, &sample, interpolation, 1.25, 10);
        assert_near(&y, |n| 14.0 - 1.25 * n as f64, 0.0, "backwards");
    }
    // Stored frames 2..10 play as 9 down to 2.
    let region = reverse
        .with_region(Samples::new(2)..Samples::new(10))
        .unwrap();
    let mut reader = SampleReader::new(region);
    let (y, got) = modulated(&mut reader, &sample, Interpolation::Linear, 1.0, &[0.0; 10]);
    assert_eq!(got.frames, Samples::new(8));
    assert_near(&y, |n| if n < 8 { 9 - n } else { 0 } as f64, 0.0, "region");
    // The loop of stored frames 4..8 goes round as 7, 6, 5, 4.
    let looping = reverse
        .with_loop(LoopMode::Continuous(looped(4, 8)))
        .unwrap();
    let y = read(
        &mut SampleReader::new(looping),
        &sample,
        Interpolation::Linear,
        1.0,
        24,
    );
    assert_near(
        &y,
        |n| if n < 12 { 15 - n } else { 7 - (n - 12) % 4 } as f64,
        0.0,
        "looped",
    );
}

/// `locate` counts as if the sample played straight on, and folds onto a loop that goes round;
/// after a release it does not.
#[test]
fn locate_folds_onto_the_loop() {
    let sample = ramp(16);
    let layout = layout(16)
        .with_loop(LoopMode::UntilRelease(looped(4, 8)))
        .unwrap();
    let mut reader = SampleReader::new(layout);
    reader.locate(at(8.0 + 400.0 + 1.5));
    assert_eq!(reader.position(), at(5.5));
    assert_eq!(
        read(&mut reader, &sample, Interpolation::Linear, 1.0, 1),
        [5.5]
    );
    reader.release();
    reader.locate(at(12.0));
    assert_eq!(
        read(&mut reader, &sample, Interpolation::Linear, 1.0, 1),
        [12.0]
    );
    reader.locate(ReadPosition::MAX);
    assert!(reader.is_ended());
}

/// The amplitude at `frequency` (cycles per output frame) of a sine of `f` cycles per frame read at
/// `r`, over 4096 frames of a Hann window.
fn response(interpolation: Interpolation<'_, f64>, f: f64, r: f64, frequency: f64) -> f64 {
    const FRAMES: usize = 4_096;
    let len = (FRAMES as f64 * r) as usize + 2_000;
    let sample: Vec<f64> = (0..len).map(|i| (TAU * f * i as f64).sin()).collect();
    let mut reader = SampleReader::new(layout(len));
    reader.locate(at(1_000.0));
    let y = read(&mut reader, &sample, interpolation, r, FRAMES);
    let (mut re, mut im, mut sum) = (0.0, 0.0, 0.0);
    for (n, &v) in y.iter().enumerate() {
        let window = 0.5 - 0.5 * (TAU * n as f64 / FRAMES as f64).cos();
        re += window * v * (TAU * frequency * n as f64).cos();
        im += window * v * (TAU * frequency * n as f64).sin();
        sum += window;
    }
    2.0 * re.hypot(im) / sum
}

/// The root of twice the mean square of a read sine, which is its amplitude however it folds.
fn level(interpolation: Interpolation<'_, f64>, f: f64, r: f64) -> f64 {
    let len = (2_048.0 * r) as usize + 2_000;
    let sample: Vec<f64> = (0..len).map(|i| (TAU * f * i as f64).sin()).collect();
    let mut reader = SampleReader::new(layout(len));
    reader.locate(at(1_000.37));
    let y = read(&mut reader, &sample, interpolation, r, 2_048);
    (2.0 * y.iter().map(|v| v * v).sum::<f64>() / y.len() as f64).sqrt()
}

fn db(amplitude: f64) -> f64 {
    20.0 * amplitude.log10()
}

/// The table of [`BandLimit`]: within 0.1 dB of unity to the first figure and at most -80 dB from
/// the second, each over the rate.
#[test]
fn a_sinc_passes_its_band_and_rejects_what_would_fold() {
    for (crossings, pass, stop) in [(8.0, 0.35, 0.72), (16.0, 0.42, 0.61), (32.0, 0.46, 0.56)] {
        let band = sinc(crossings, 4.0);
        for r in [1.437_1, 2.0, 3.3, 4.0] {
            let sinc = Interpolation::Sinc(&band);
            for step in 1..=8 {
                let f = pass / r * f64::from(step) / 8.0;
                let gain = db(level(sinc, f, r));
                assert!(gain.abs() <= 0.1, "{gain} dB at {f}, N {crossings}, r {r}");
            }
            let from = stop / r;
            for step in 0..8 {
                let f = from + (0.497 - from).max(0.0) * f64::from(step) / 8.0;
                if f > 0.497 {
                    continue;
                }
                let gain = db(level(sinc, f, r));
                assert!(gain <= -80.0, "{gain} dB at {f}, N {crossings}, r {r}");
            }
        }
    }
}

/// Above the rate a [`BandLimit`] is built for, the kernel is stretched no further and what would
/// fold passes: the rejection of [`a_sinc_passes_its_band_and_rejects_what_would_fold`] no longer
/// holds.
#[test]
fn above_the_highest_rate_a_sinc_aliases() {
    let (f, r) = (0.18, 4.0);
    let built_for_it = sinc(16.0, 4.0);
    assert!(db(level(Interpolation::Sinc(&built_for_it), f, r)) <= -80.0);
    let built_below = sinc(16.0, 2.0);
    let gain = db(level(Interpolation::Sinc(&built_below), f, r));
    assert!(gain.abs() <= 0.1, "{gain} dB");
}

/// Linear and cubic reads do not band-limit: at a rate above 1 a sine of 0.3 cycles folds, down
/// only 2.7 dB and 1.1 dB.
#[test]
fn linear_and_cubic_fold() {
    let (f, r) = (0.3, 2.013_7);
    let folded = 1.0 - f * r;
    for (interpolation, loss) in [
        (Interpolation::Linear, -2.7),
        (Interpolation::CubicHermite, -1.1),
    ] {
        let gain = db(response(interpolation, f, r, folded));
        assert!((gain - loss).abs() <= 0.1, "{gain} dB, not {loss}");
    }
}

/// A sinc read weighs the frames within its half-width times the rate, up to the highest rate, and
/// no others.
#[test]
fn a_sinc_read_reaches_its_half_width_times_the_rate() {
    let band = sinc(8.0, 2.0);
    let mut sample = vec![0.0f64; 128];
    sample[64] = 1.0;
    for (r, reach) in [(1.0, 8.0), (2.0, 16.0), (4.0, 16.0)] {
        for side in [-1.0, 1.0] {
            let heard = |distance: f64| {
                let mut reader = SampleReader::new(layout(128));
                reader.locate(at(64.0 + side * distance));
                read(&mut reader, &sample, Interpolation::Sinc(&band), r, 1)[0] != 0.0
            };
            assert!(heard(reach - 0.25), "rate {r}");
            assert!(!heard(reach + 0.25), "rate {r}");
        }
    }
}

/// Outside the sample an interpolation reads silence; inside it, a region's edge reads the frames
/// beyond the region.
#[test]
fn beyond_the_sample_is_silence() {
    let sample = vec![1.0f64; 8];
    let mut reader = SampleReader::new(layout(8));
    reader.locate(at(0.5));
    // The cubic of 0, 1, 1, 1 at a half.
    assert_eq!(
        read(&mut reader, &sample, Interpolation::CubicHermite, 1.0, 1),
        [17.0 / 16.0]
    );
    reader.locate(at(7.5));
    assert_eq!(
        read(&mut reader, &sample, Interpolation::Linear, 1.0, 1),
        [0.5]
    );
    let region = layout(8)
        .with_region(Samples::new(2)..Samples::new(6))
        .unwrap();
    let mut reader = SampleReader::new(region);
    reader.locate(at(2.5));
    assert_eq!(
        read(&mut reader, &ramp(8), Interpolation::CubicHermite, 1.0, 1),
        [2.5]
    );
}

/// An integer format reads with its full scale as 1, in either float.
#[test]
fn integer_formats_read_at_full_scale() {
    fn check<F: Float, S: SamplePoint<F>>(sample: &[S], want: &[f64]) {
        let mut reader = SampleReader::new(layout(sample.len()));
        let still = vec![F::ZERO; want.len()];
        let mut out = vec![F::ZERO; want.len()];
        let modulation = Modulation {
            law: Offset::Octaves,
            frames: &still,
        };
        reader
            .read(
                Planes::mono(sample),
                Interpolation::Linear,
                rate(1.0),
                modulation,
                &mut PlanesMut::mono(&mut out),
            )
            .unwrap();
        let got: Vec<f64> = out.into_iter().map(Into::into).collect();
        assert_eq!(got, want);
    }
    let shorts = [i16::MIN, 1, 16_384];
    let want = [-1.0, 1.0 / 32_768.0, 0.5];
    check::<f32, _>(&shorts, &want);
    check::<f64, _>(&shorts, &want);
    let words = [I24::MIN, I24::try_from(1).unwrap()];
    let want = [-1.0, 1.0 / 8_388_608.0];
    check::<f32, _>(&words, &want);
    check::<f64, _>(&words, &want);
    let longs = [i32::MIN, 1 << 30];
    check::<f64, _>(&longs, &[-1.0, 0.5]);
}

/// An offset that is not finite moves nothing and counts nothing.
#[test]
fn a_nan_offset_is_no_offset() {
    let sample = ramp(16);
    let offsets = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.0, 0.0, 0.0];
    let mut reader = SampleReader::new(layout(16));
    let (y, got) = modulated(&mut reader, &sample, Interpolation::Linear, 1.0, &offsets);
    assert_eq!(y, [0.0, 1.0, 2.0, 3.0, 5.0, 6.0]);
    assert_eq!(got.saturated, Samples::ZERO);
}

/// A modulated rate outside [`ReadRate`]'s range is read at the range's end and counted, for each
/// frame that sounds.
#[test]
fn a_rate_modulated_out_of_range_saturates_and_is_counted() {
    let sample = ramp(4);
    let low = 2f64.powi(-16);
    let mut reader = SampleReader::new(continuous(4, looped(0, 4)));
    let offsets = [-20.0, -20.0, 0.0, -20.0];
    let (y, got) = modulated(&mut reader, &sample, Interpolation::Linear, 1.0, &offsets);
    assert_eq!(got.saturated, Samples::new(3));
    assert_eq!(y, [0.0, low, 2.0 * low, 1.0 + 2.0 * low]);
    assert_eq!(reader.position(), at(1.0 + 3.0 * low));

    // Upward, 2^20 is read at 2^16: the two frames left of a long sample are one.
    let long = ramp(70_000);
    let mut reader = SampleReader::new(layout(70_000));
    let (y, got) = modulated(&mut reader, &long, Interpolation::Linear, 1.0, &[20.0; 4]);
    assert_eq!(y, [0.0, 65_536.0, 0.0, 0.0]);
    assert_eq!(
        (got.frames, got.saturated),
        (Samples::new(2), Samples::new(2))
    );
}

/// Every plane is read at one position.
#[test]
fn planes_share_the_position() {
    let sample: Vec<f64> = ramp(8)
        .into_iter()
        .chain(ramp(8).iter().map(|x| -x))
        .collect();
    let mut reader = SampleReader::new(continuous(8, looped(2, 6)));
    let mut out = [0.0f64; 24];
    let modulation = Modulation {
        law: Offset::Octaves,
        frames: &[0.0; 12],
    };
    let planes = Planes::new(&sample, ChannelCount::STEREO).unwrap();
    let mut view = PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap();
    reader
        .read(
            planes,
            Interpolation::Linear,
            rate(1.5),
            modulation,
            &mut view,
        )
        .unwrap();
    for n in 0..12 {
        assert_eq!(out[n], -out[12 + n]);
    }
    assert_eq!(&out[..6], [0.0, 1.5, 3.0, 4.5, 2.0, 3.5]);
}

/// A loop of one frame and the highest rate read without a panic, and once round give that frame
/// only, however far the taps reach and however far a step overshoots.
#[test]
fn a_loop_of_one_frame_reads_that_frame() {
    let band = sinc(8.0, 2.0);
    let mut sample = [9.0f64; 64];
    sample[32] = 5.0;
    let mut reader = SampleReader::new(continuous(64, looped(32, 33)));
    for (interpolation, _) in kernels(&band) {
        // Folded onto the loop, so every frame a tap reaches is the loop's.
        reader.locate(at(33.5));
        let y = read(&mut reader, &sample, interpolation, 65_536.0, 8);
        assert_near(&y, |_| 5.0, 1e-3, "one frame");
    }
}

/// A sample of another length, an output of another width and a short modulation are refused,
/// writing nothing and moving nothing.
#[test]
fn a_refused_read_does_nothing() {
    let mut reader = SampleReader::new(layout(8));
    let sample = ramp(8);
    let mut out = [7.0f64; 4];
    let still = [0.0; 4];
    let modulation = |frames| Modulation {
        law: Offset::Octaves,
        frames,
    };
    assert_eq!(
        reader.read(
            Planes::mono(&sample[..7]),
            Interpolation::Linear,
            rate(1.0),
            modulation(&still),
            &mut PlanesMut::mono(&mut out),
        ),
        Err(ReadError::SampleFrames {
            expected: Samples::new(8),
            found: Samples::new(7)
        })
    );
    assert_eq!(
        reader.read(
            Planes::mono(&sample),
            Interpolation::Linear,
            rate(1.0),
            modulation(&still),
            &mut PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
        ),
        Err(ReadError::Block(BlockMismatch::Output {
            expected: ChannelCount::MONO,
            found: ChannelCount::STEREO
        }))
    );
    assert_eq!(
        reader.read(
            Planes::mono(&sample),
            Interpolation::Linear,
            rate(1.0),
            modulation(&still[..3]),
            &mut PlanesMut::mono(&mut out),
        ),
        Err(ReadError::Block(BlockMismatch::Frames {
            expected: Samples::new(4),
            found: Samples::new(3)
        }))
    );
    assert_eq!(out, [7.0; 4]);
    assert_eq!(reader.position(), ReadPosition::ZERO);
}

fn repeated(loop_: Loop, repeats: u32) -> Loop {
    loop_.with_repeats(NonZeroU32::new(repeats).unwrap())
}

fn typed(loop_: Loop, loop_type: LoopType) -> Loop {
    loop_.with_type(loop_type).unwrap()
}

/// The frames a ramp reads as at rate 1: the stored indices, then silence.
fn frames_read(reader: &mut SampleReader, n: usize) -> Vec<usize> {
    let sample = ramp(reader.layout().frames().get());
    read(reader, &sample, Interpolation::Linear, 1.0, n)
        .into_iter()
        .map(|v| v as usize)
        .collect()
}

fn join(parts: &[&[usize]]) -> Vec<usize> {
    parts.concat()
}

/// A counted forward loop is heard once on the way in and then `repeats` times, and the sample
/// goes on to the region's end. A release ends an until-release one sooner and does not end a
/// continuous one.
#[test]
fn a_counted_loop_repeats_and_goes_on() {
    let loop_ = repeated(looped(4, 8), 3);
    let body: &[usize] = &[4, 5, 6, 7];
    let want = join(&[
        &[0, 1, 2, 3],
        body,
        body,
        body,
        body,
        &[8, 9, 10, 11, 12, 13, 14, 15],
        &[0, 0, 0, 0],
    ]);
    for mode in [LoopMode::Continuous(loop_), LoopMode::UntilRelease(loop_)] {
        let mut reader = SampleReader::new(layout(16).with_loop(mode).unwrap());
        let (got, stats) = modulated(
            &mut reader,
            &ramp(16),
            Interpolation::Linear,
            1.0,
            &[0.0; 32],
        );
        assert_eq!(stats.frames, Samples::new(28), "{mode:?}");
        let got: Vec<usize> = got.into_iter().map(|v| v as usize).collect();
        assert_eq!(got, want, "{mode:?}");
        assert!(reader.is_ended());
    }

    // Released in the second pass, an until-release loop goes to its end; a continuous one has
    // its repeats left.
    let mut reader =
        SampleReader::new(layout(16).with_loop(LoopMode::UntilRelease(loop_)).unwrap());
    assert_eq!(frames_read(&mut reader, 9), [0, 1, 2, 3, 4, 5, 6, 7, 4]);
    reader.release();
    assert_eq!(frames_read(&mut reader, 5), [5, 6, 7, 8, 9]);
    let mut reader = SampleReader::new(layout(16).with_loop(LoopMode::Continuous(loop_)).unwrap());
    frames_read(&mut reader, 9);
    reader.release();
    assert_eq!(
        frames_read(&mut reader, 12),
        [5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 8]
    );

    // A step over several passes takes no more wraps than the loop has, and `locate` counts
    // them too.
    let layout = layout(16).with_loop(LoopMode::Continuous(loop_)).unwrap();
    let mut reader = SampleReader::new(layout);
    reader.locate(at(17.0));
    assert_eq!(reader.position(), at(5.0));
    assert_eq!(frames_read(&mut reader, 4), [5, 6, 7, 8]);
    reader.locate(at(21.0));
    assert_eq!(reader.position(), at(9.0));
    let mut reader = SampleReader::new(layout);
    assert_eq!(
        read(&mut reader, &ramp(16), Interpolation::Linear, 11.0, 3),
        [0.0, 7.0, 10.0]
    );
}

/// An alternating loop turns at its two end frames and plays neither twice, a repeat is a round
/// trip, and it leaves for the frame after the loop.
#[test]
fn an_alternating_loop_turns_on_its_end_frames() {
    let loop_ = typed(looped(4, 8), LoopType::Alternating);
    let attack: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7];
    let trip: &[usize] = &[6, 5, 4, 5, 6, 7];
    let tail: &[usize] = &[8, 9, 10, 11, 12, 13, 14, 15];
    let mut reader = SampleReader::new(continuous(16, loop_));
    assert_eq!(
        frames_read(&mut reader, 26),
        join(&[attack, trip, trip, trip])
    );
    for repeats in [1, 2, 3] {
        let mut reader = SampleReader::new(continuous(16, repeated(loop_, repeats)));
        let mut want = attack.to_vec();
        for _ in 0..repeats {
            want.extend_from_slice(trip);
        }
        want.extend_from_slice(tail);
        want.push(0);
        assert_eq!(frames_read(&mut reader, want.len()), want, "{repeats}");
        assert!(reader.is_ended(), "{repeats}");
        assert_eq!(reader.position(), at(16.0), "back on the sample");
    }
    // Between two frames of a turn the read is the mirror image.
    let mut reader = SampleReader::new(continuous(16, loop_));
    reader.locate(at(6.5));
    assert_eq!(
        read(&mut reader, &ramp(16), Interpolation::Linear, 0.5, 4),
        [6.5, 7.0, 6.5, 6.0]
    );
}

/// A backward loop plays each of its frames once a pass, downward, and leaves for the frame after
/// the loop.
#[test]
fn a_backward_loop_reads_its_frames_downward() {
    let loop_ = typed(looped(4, 8), LoopType::Backward);
    let attack: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7];
    let pass: &[usize] = &[6, 5, 4, 7];
    let mut reader = SampleReader::new(continuous(16, loop_));
    assert_eq!(
        frames_read(&mut reader, 20),
        join(&[attack, pass, pass, pass])
    );
    for repeats in [1, 3] {
        let mut reader = SampleReader::new(continuous(16, repeated(loop_, repeats)));
        let mut want = attack.to_vec();
        for _ in 0..repeats {
            want.extend_from_slice(pass);
        }
        want.extend(8..16);
        want.push(0);
        assert_eq!(frames_read(&mut reader, want.len()), want, "{repeats}");
        assert!(reader.is_ended(), "{repeats}");
    }
    // Read backwards as a whole, the loop's frames are those of the mirrored sample.
    let layout = continuous(16, loop_)
        .with_direction(Direction::Reverse)
        .unwrap();
    let mut reader = SampleReader::new(layout);
    assert_eq!(
        frames_read(&mut reader, 20),
        [
            15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 5, 6, 7, 4, 5, 6, 7, 4
        ]
    );
}

/// Released, an alternating or backward loop finishes its pass and goes on from the loop's end;
/// released before it is entered, it never goes round.
#[test]
fn a_released_turning_loop_finishes_its_pass() {
    for (loop_type, rest) in [
        (LoopType::Alternating, &[5, 4, 5, 6, 7, 8, 9][..]),
        (LoopType::Backward, &[5, 4, 7, 8, 9, 10, 11][..]),
    ] {
        let mode = LoopMode::UntilRelease(typed(looped(4, 8), loop_type));
        let layout = layout(16).with_loop(mode).unwrap();
        let mut reader = SampleReader::new(layout);
        frames_read(&mut reader, 9);
        reader.release();
        assert_eq!(frames_read(&mut reader, rest.len()), rest, "{loop_type:?}");

        let mut reader = SampleReader::new(layout);
        frames_read(&mut reader, 6);
        reader.release();
        assert_eq!(
            frames_read(&mut reader, 11),
            [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0],
            "{loop_type:?}"
        );
    }
}

/// A cosine whose turns lie on the loop's end frames is the same forward and mirrored, so a turning
/// loop of it reads as the cosine for every interpolation, round and on into the sample.
#[test]
fn a_turning_loop_is_seamless() {
    let band = sinc(16.0, 4.0);
    let r = 0.713_728_1;
    let cosine = |t: f64| (TAU * t / PERIOD as f64).cos();
    let sample: Vec<f64> = (0..8 * PERIOD).map(|i| cosine(i as f64)).collect();
    for loop_ in [
        typed(
            looped(2 * PERIOD, 2 * PERIOD + PERIOD / 2 + 1),
            LoopType::Alternating,
        ),
        typed(looped(2 * PERIOD + 1, 3 * PERIOD + 1), LoopType::Backward),
    ] {
        for repeats in [None, Some(2)] {
            let loop_ = repeats.map_or(loop_, |n| repeated(loop_, n));
            for (interpolation, bound) in kernels(&band) {
                let mut reader = SampleReader::new(continuous(sample.len(), loop_));
                reader.locate(at(PERIOD as f64));
                let y = read(&mut reader, &sample, interpolation, r, 200);
                assert_near(&y, |n| cosine(PERIOD as f64 + n as f64 * r), bound, "turn");
            }
        }
    }
}

/// A backward loop blends the material after it, read downward, into the end of each pass, and its
/// last pass does not.
#[test]
fn a_backward_crossfade_blends_what_follows_the_loop() {
    let (start, end, c, tail, lead) = (16, 32, 8, 1.0, 3.0);
    let sample: Vec<f64> = (0..48).map(|i| if i < end { tail } else { lead }).collect();
    for law in [FadeLaw::EqualAmplitude, FadeLaw::EqualPower] {
        let loop_ = typed(looped(start, end), LoopType::Backward)
            .with_crossfade(Crossfade {
                frames: NonZeroUsize::new(c).unwrap(),
                law,
            })
            .unwrap();
        let anchor = (end - 1) as f64;
        let wrap = anchor + (end - start) as f64;
        let mut reader = SampleReader::new(continuous(48, loop_));
        reader.locate(at(anchor + 1.0));
        let y = read(&mut reader, &sample, Interpolation::Linear, 0.375, 40);
        let want = |n: usize| {
            let t = anchor + 1.0 + 0.375 * n as f64;
            let u = (t - (wrap - c as f64 - 1.0)) / (c + 1) as f64;
            if u <= 0.0 {
                return tail;
            }
            let incoming = lead + (tail - lead) * (t - (wrap - 1.0)).max(0.0);
            let (g_out, g_in) = gains(law, u);
            g_out * tail + g_in * incoming
        };
        assert_near(&y, want, 1e-12, "blend");

        // The one repeat of a counted loop is its last pass: no blend, then the sample.
        let mut reader = SampleReader::new(continuous(48, repeated(loop_, 1)));
        reader.locate(at(anchor + 1.0));
        let y = read(&mut reader, &sample, Interpolation::Linear, 1.0, 17);
        assert_near(&y, |n| if n < 16 { tail } else { lead }, 0.0, "last pass");
    }
}

/// A crossfaded backward loop of a signal that does not fit it has no step at its wrap.
#[test]
fn a_crossfaded_backward_wrap_has_no_step() {
    let (start, end, c, r) = (40, 72, 24, 0.25);
    let w = TAU / 23.0;
    let sample: Vec<f64> = (0..end + c).map(|i| (w * i as f64).sin()).collect();
    let loop_ = typed(
        faded(start, end, c, FadeLaw::EqualAmplitude),
        LoopType::Backward,
    );
    let bound = r * w + 2.0 * 1.875 * r / (c + 1) as f64;
    for interpolation in [Interpolation::Linear, Interpolation::CubicHermite] {
        let mut reader = SampleReader::new(continuous(sample.len(), loop_));
        let y = read(&mut reader, &sample, interpolation, r, 900);
        for (n, pair) in y.windows(2).enumerate().skip(4) {
            let step = (pair[1] - pair[0]).abs();
            assert!(step <= bound, "a step of {step} at {n}");
        }
    }
}

/// A backward crossfade needs its lead-in after the loop, in the direction of play, and an
/// alternating loop takes none.
#[test]
fn crossfades_are_checked_against_the_loop_type() {
    let fade = Crossfade {
        frames: NonZeroUsize::new(4).unwrap(),
        law: FadeLaw::EqualPower,
    };
    let backward = typed(looped(8, 14), LoopType::Backward)
        .with_crossfade(fade)
        .unwrap();
    assert_eq!(
        layout(16).with_loop(LoopMode::Continuous(backward)),
        Err(LayoutError::NoLeadIn {
            crossfade: Samples::new(4),
            available: Samples::new(2)
        })
    );
    let reversed = layout(16).with_direction(Direction::Reverse).unwrap();
    assert!(reversed.with_loop(LoopMode::Continuous(backward)).is_ok());
    let alternating = typed(looped(8, 14), LoopType::Alternating);
    assert_eq!(
        alternating.with_crossfade(fade),
        Err(LoopError::CrossfadeOnAlternating)
    );
    assert_eq!(
        looped(8, 14)
            .with_crossfade(fade)
            .unwrap()
            .with_type(LoopType::Alternating),
        Err(LoopError::CrossfadeOnAlternating)
    );
}

/// Turned round, the next frame is the one at the position and the frames after go back the way
/// they came; turned again, forward.
#[test]
fn reverse_turns_at_the_position() {
    let mut reader = SampleReader::new(layout(16));
    assert_eq!(frames_read(&mut reader, 4), [0, 1, 2, 3]);
    reader.reverse().unwrap();
    assert_eq!(reader.layout().direction(), Direction::Reverse);
    assert_eq!(frames_read(&mut reader, 3), [4, 3, 2]);
    reader.reverse().unwrap();
    assert_eq!(reader.layout().direction(), Direction::Forward);
    assert_eq!(frames_read(&mut reader, 3), [1, 2, 3]);
    reader.reverse().unwrap();
    assert_eq!(frames_read(&mut reader, 6), [4, 3, 2, 1, 0, 0]);
    assert!(reader.is_ended());

    // At a fraction of a frame the turn is at the same stored position.
    let mut reader = SampleReader::new(layout(16));
    reader.locate(at(4.25));
    reader.reverse().unwrap();
    assert_eq!(
        read(&mut reader, &ramp(16), Interpolation::CubicHermite, 1.0, 3),
        [4.25, 3.25, 2.25]
    );
}

/// Turned round in a loop, the loop goes on in the new direction; in a turning loop the motion
/// turns, whichever leg it is on.
#[test]
fn reverse_turns_inside_a_loop() {
    let mut reader = SampleReader::new(continuous(16, looped(4, 8)));
    frames_read(&mut reader, 10);
    reader.reverse().unwrap();
    assert_eq!(frames_read(&mut reader, 9), [6, 5, 4, 7, 6, 5, 4, 7, 6]);

    let alternating = typed(looped(4, 8), LoopType::Alternating);
    // Going down: at 5 of the first trip.
    let mut reader = SampleReader::new(continuous(16, alternating));
    frames_read(&mut reader, 9);
    reader.reverse().unwrap();
    assert_eq!(frames_read(&mut reader, 8), [5, 6, 7, 6, 5, 4, 5, 6]);
    // Going up: at 5 again.
    let mut reader = SampleReader::new(continuous(16, alternating));
    frames_read(&mut reader, 11);
    reader.reverse().unwrap();
    assert_eq!(frames_read(&mut reader, 8), [5, 4, 5, 6, 7, 6, 5, 4]);

    // At a fraction of a frame on a falling leg, the turn is at the same stored position: path
    // position 8.25 is stored 5.75.
    let mut reader = SampleReader::new(continuous(16, alternating));
    reader.locate(at(8.25));
    reader.reverse().unwrap();
    assert_eq!(
        read(&mut reader, &ramp(16), Interpolation::Linear, 0.5, 3),
        [5.75, 6.25, 6.75]
    );

    let backward = typed(looped(4, 8), LoopType::Backward);
    let mut reader = SampleReader::new(continuous(16, backward));
    frames_read(&mut reader, 9);
    reader.reverse().unwrap();
    assert_eq!(frames_read(&mut reader, 8), [5, 6, 7, 6, 5, 4, 7, 6]);
}

/// Turned round, a counted loop keeps the wraps it has taken and a release stays; a position that
/// finds the loop behind it in the new direction plays past.
#[test]
fn reverse_keeps_the_count_and_the_release() {
    let mut reader = SampleReader::new(continuous(16, repeated(looped(4, 8), 2)));
    frames_read(&mut reader, 10);
    reader.reverse().unwrap();
    assert_eq!(
        frames_read(&mut reader, 12),
        [6, 5, 4, 7, 6, 5, 4, 3, 2, 1, 0, 0]
    );

    let layout = layout(16)
        .with_loop(LoopMode::UntilRelease(looped(4, 8)))
        .unwrap();
    let mut reader = SampleReader::new(layout);
    frames_read(&mut reader, 10);
    reader.release();
    reader.reverse().unwrap();
    assert_eq!(frames_read(&mut reader, 8), [6, 5, 4, 3, 2, 1, 0, 0]);

    // Before the loop is reached, turning back leaves it behind.
    let mut reader = SampleReader::new(continuous(16, looped(4, 8)));
    frames_read(&mut reader, 2);
    reader.reverse().unwrap();
    assert_eq!(frames_read(&mut reader, 4), [2, 1, 0, 0]);
}

/// A turn the crossfade cannot make is refused and changes nothing.
#[test]
fn a_refused_turn_does_nothing() {
    let loop_ = faded(8, 16, 4, FadeLaw::EqualPower);
    let mut reader = SampleReader::new(continuous(16, loop_));
    frames_read(&mut reader, 3);
    let before = (reader.position(), reader.layout());
    assert_eq!(
        reader.reverse(),
        Err(LayoutError::NoLeadIn {
            crossfade: Samples::new(4),
            available: Samples::ZERO
        })
    );
    assert_eq!((reader.position(), reader.layout()), before);
}

/// A turning loop of one or two frames reads without a panic at the highest rate.
#[test]
fn a_short_turning_loop_reads() {
    let band = sinc(8.0, 2.0);
    let sample = ramp(64);
    for end in [33, 34] {
        for loop_type in [LoopType::Alternating, LoopType::Backward] {
            let loop_ = typed(looped(32, end), loop_type);
            for (interpolation, _) in kernels(&band) {
                let mut reader = SampleReader::new(continuous(64, loop_));
                reader.locate(at(40.5));
                let y = read(&mut reader, &sample, interpolation, 65_536.0, 4);
                assert!(y.iter().all(|v| (31.0..=34.0).contains(v)), "{y:?}");
            }
        }
    }
}

pub(super) const FRAMES: usize = 96;
pub(super) const START: usize = 40;
pub(super) const END: usize = 57;

/// Every layout of one loop: no loop, and each type, mode, crossfade and count, both ways.
pub(super) fn layouts() -> Vec<SampleLayout> {
    let base = SampleLayout::new(Samples::new(FRAMES))
        .unwrap()
        .with_region(Samples::new(3)..Samples::new(FRAMES - 5))
        .unwrap();
    let span = Samples::new(START)..Samples::new(END);
    let mut loops = vec![LoopMode::NoLoop];
    for loop_type in [LoopType::Forward, LoopType::Alternating, LoopType::Backward] {
        for fade in [None, Some(FadeLaw::EqualPower)] {
            for repeats in [None, NonZeroU32::new(1), NonZeroU32::new(3)] {
                let mut looped = Loop::new(span.clone())
                    .unwrap()
                    .with_type(loop_type)
                    .unwrap();
                if let Some(law) = fade {
                    let frames = NonZeroUsize::new(9).unwrap();
                    match looped.with_crossfade(Crossfade { frames, law }) {
                        Ok(faded) => looped = faded,
                        Err(_) => continue,
                    }
                }
                if let Some(repeats) = repeats {
                    looped = looped.with_repeats(repeats);
                }
                loops.push(LoopMode::Continuous(looped));
                loops.push(LoopMode::UntilRelease(looped));
            }
        }
    }
    let mut layouts = Vec::new();
    for loop_mode in loops {
        for direction in [Direction::Forward, Direction::Reverse] {
            layouts.push(
                base.with_direction(direction)
                    .unwrap()
                    .with_loop(loop_mode)
                    .unwrap(),
            );
        }
    }
    layouts
}

/// A stereo sample whose frames come in pieces of at most seven, without those of `absent`.
struct Pieces<'a, S> {
    planes: [&'a [S]; 2],
    absent: core::ops::Range<usize>,
}

impl<S: tutti_buffers::Sample> crate::FrameAccess for Pieces<'_, S> {
    type Sample = S;

    fn frames(&self) -> Samples {
        Samples::new(FRAMES)
    }

    fn channels(&self) -> ChannelCount {
        ChannelCount::STEREO
    }

    fn get(&self, channel: usize, frame: usize) -> Option<S> {
        (!self.absent.contains(&frame)).then(|| self.planes[channel][frame])
    }

    fn frames_from(&self, channel: usize, frame: usize) -> Option<&[S]> {
        let end = match frame {
            _ if self.absent.contains(&frame) => return None,
            _ if frame < self.absent.start => self.absent.start.min(FRAMES),
            _ => FRAMES,
        };
        Some(&self.planes[channel][frame..end.min((frame / 7 + 1) * 7)])
    }
}

/// Blocks of a read of `reader` with a moving rate, by `read`: the bits of each.
fn blocks<S: SamplePoint<f64>>(
    reader: &mut SampleReader,
    sample: &[S],
    interpolation: Interpolation<'_, f64>,
) -> Vec<f64> {
    let offsets: Vec<f64> = (0..160).map(|i| (i as f64 * 0.21).sin()).collect();
    let mut all = Vec::new();
    for (block, offsets) in offsets.chunks(32).enumerate() {
        if block == 3 {
            reader.release();
        }
        let mut out = vec![f64::NAN; 64];
        reader
            .read(
                Planes::new(sample, ChannelCount::STEREO).unwrap(),
                interpolation,
                rate(1.3),
                Modulation {
                    law: Offset::Octaves,
                    frames: offsets,
                },
                &mut PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
        all.extend(out);
    }
    all
}

/// The same by `read_from`, with its flags.
fn blocks_from<A: crate::FrameAccess>(
    reader: &mut SampleReader,
    sample: &A,
    interpolation: Interpolation<'_, f64>,
) -> (Vec<f64>, Vec<bool>)
where
    A::Sample: SamplePoint<f64>,
{
    let offsets: Vec<f64> = (0..160).map(|i| (i as f64 * 0.21).sin()).collect();
    let (mut all, mut flags) = (Vec::new(), Vec::new());
    for (block, offsets) in offsets.chunks(32).enumerate() {
        if block == 3 {
            reader.release();
        }
        let mut out = vec![f64::NAN; 64];
        let mut missing = [true; 32];
        reader
            .read_from(
                sample,
                interpolation,
                rate(1.3),
                Modulation {
                    law: Offset::Octaves,
                    frames: offsets,
                },
                &mut PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
                &mut missing,
            )
            .unwrap();
        all.extend(out);
        flags.extend(missing);
    }
    (all, flags)
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// `read_from` over a sample with every frame is `read`, bit for bit, for every loop type and
/// direction and every kernel, however the sample's memory is cut.
#[test]
fn read_from_a_whole_sample_is_read() {
    let band = sinc(4.0, 2.0);
    let sample: Vec<i16> = (0..2 * FRAMES)
        .map(|i| (i * 7_919 % 30_011) as i16)
        .collect();
    let (left, right) = sample.split_at(FRAMES);
    let whole = Pieces {
        planes: [left, right],
        absent: FRAMES..FRAMES,
    };
    for layout in layouts() {
        for (interpolation, _) in kernels(&band) {
            let mut reader = SampleReader::new(layout);
            let mut other = SampleReader::new(layout);
            let want = blocks(&mut reader, &sample, interpolation);
            let (got, missing) = blocks_from(&mut other, &whole, interpolation);
            assert_eq!(bits(&got), bits(&want), "{layout:?}");
            assert!(missing.iter().all(|&m| !m));
            assert_eq!(reader.position(), other.position());
        }
    }
}

/// An output frame is flagged exactly when its interpolation reached an absent frame, which is
/// told by `read` over the same sample with NaN there. A flagged frame is silent, the others are
/// `read`'s, and the position moves as if nothing were absent.
#[test]
fn an_absent_frame_is_flagged_and_silent() {
    let band = sinc(4.0, 2.0);
    let sample: Vec<f64> = (0..2 * FRAMES).map(|i| (i as f64 * 0.37).sin()).collect();
    let mut flagged = 0;
    for absent in [20..31, START..START + 3, END - 1..END] {
        let mut poisoned = sample.clone();
        for channel in poisoned.chunks_mut(FRAMES) {
            channel[absent.clone()].fill(f64::NAN);
        }
        let (left, right) = sample.split_at(FRAMES);
        let parts = Pieces {
            planes: [left, right],
            absent,
        };
        for layout in layouts() {
            for (interpolation, _) in kernels(&band) {
                let mut reader = SampleReader::new(layout);
                let mut other = SampleReader::new(layout);
                let want = blocks(&mut reader, &poisoned, interpolation);
                let (got, missing) = blocks_from(&mut other, &parts, interpolation);
                for (n, &missing) in missing.iter().enumerate() {
                    // Frame `n` of the output: block `n / 32`, planes of 32.
                    let at = |c: usize| n / 32 * 64 + c * 32 + n % 32;
                    let poisoned = want[at(0)].is_nan() || want[at(1)].is_nan();
                    assert_eq!(missing, poisoned, "{layout:?} frame {n}");
                    flagged += usize::from(missing);
                    for c in 0..2 {
                        let want = if missing { 0.0 } else { want[at(c)] };
                        assert_eq!(got[at(c)].to_bits(), want.to_bits(), "{layout:?} {n}");
                    }
                }
                assert_eq!(reader.position(), other.position());
            }
        }
    }
    assert!(flagged > 10_000, "{flagged}");
}
