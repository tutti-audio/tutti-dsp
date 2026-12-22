use super::*;
use crate::testing::{SEGMENT, assert_moments, ntf_power};
use tutti_buffers::I24;
use tutti_dsp_fixtures::{band_means, moments, welch};
use tutti_units::{Hz, SampleRate, Samples};

/// One `i16` step in the float domain.
const STEP: f64 = 1.0 / 32768.0;
const SEED: u64 = 0x1234_5678;

fn mono<F: Float>(x: &[F]) -> Interleaved<'_, F> {
    Interleaved::mono(x)
}

/// `x` (mono) quantized to the format `I` in writes of `piece` samples.
fn run_as<I: Sample>(quantizer: &mut Quantizer<f64>, x: &[f64], piece: usize) -> Vec<I> {
    let mut out = vec![I::SILENCE; x.len()];
    for (part, out) in x.chunks(piece).zip(out.chunks_mut(piece)) {
        quantizer
            .process(mono(part), InterleavedMut::mono(out))
            .unwrap();
    }
    out
}

/// [`run_as`] for `i16`.
fn run(quantizer: &mut Quantizer<f64>, x: &[f64], piece: usize) -> Vec<i16> {
    run_as(quantizer, x, piece)
}

/// The step of the integer format `I`, in the float domain.
fn step_of<I: Sample>() -> f64 {
    I::STEP.unwrap()
}

/// A sine of amplitude 0.25 at 997 Hz, far from clipping and incommensurate with every block size
/// used here.
fn tone(frames: usize, rate: f64) -> Vec<f64> {
    tutti_dsp_fixtures::sine(frames, Hz::new(997.0), SampleRate::new(rate).unwrap())
        .iter()
        .map(|v| v * 0.25)
        .collect()
}

/// The error `y - x` of a TPDF-dithered run of `x` into the format `I`, in steps of `I`, through
/// `shaping` if given.
fn error_in_steps_as<I: Sample>(shaping: Option<&NoiseShaping>, x: &[f64]) -> Vec<f64> {
    let mut quantizer = Quantizer::new(ChannelCount::MONO, Some(DitherShape::Triangular), SEED);
    if let Some(s) = shaping {
        quantizer = quantizer.with_noise_shaping(s);
    }
    run_as::<I>(&mut quantizer, x, 4096)
        .iter()
        .zip(x)
        .map(|(&y, &x)| (y.to_f64() - x) / step_of::<I>())
        .collect()
}

/// [`error_in_steps_as`] for `i16`.
fn error_in_steps(shaping: Option<&NoiseShaping>, x: &[f64]) -> Vec<f64> {
    error_in_steps_as::<i16>(shaping, x)
}

/// Runs `$body` once for each integer format the quantizer targets, with `$I` the format: the
/// signed and the offset-binary, the narrow and the wide.
macro_rules! for_each_format {
    ($I:ident, $body:block) => {{
        {
            type $I = i16;
            $body
        }
        {
            type $I = I24;
            $body
        }
        {
            type $I = i32;
            $body
        }
        {
            type $I = u8;
            $body
        }
        {
            type $I = u16;
            $body
        }
    }};
}

/// With no dither the error is the rounding's: within half a step of the format (`Sample::STEP`,
/// `2^-15` for `i16`), and the output is a whole number of steps, for `|x|` under the top step.
#[test]
fn the_step_is_the_formats_and_the_error_is_within_half_of_it() {
    let mut quantizer = Quantizer::<f64>::new(ChannelCount::MONO, None, 0);
    let x: Vec<f64> = (-32_000..=32_000).map(|i| f64::from(i) * 3.1e-5).collect();
    let y = run(&mut quantizer, &x, 1000);
    for (&y, &x) in y.iter().zip(&x) {
        assert!(
            (f64::from(y) * STEP - x).abs() <= STEP / 2.0 * (1.0 + 1e-12),
            "{x}"
        );
    }
    assert_eq!(<i16 as Sample>::STEP, Some(STEP));
}

/// The same in `i24` and `i32`: the step is `2^-23` and `2^-31`.
#[test]
fn the_error_is_within_half_a_step_in_wider_formats() {
    let mut quantizer = Quantizer::<f64>::new(ChannelCount::MONO, None, 0);
    let x = tone(5000, 48_000.0);
    let mut out24 = vec![I24::ZERO; x.len()];
    quantizer
        .process(mono(&x), InterleavedMut::mono(&mut out24))
        .unwrap();
    for (y, x) in out24.iter().zip(&x) {
        let step = 2f64.powi(-23);
        assert!((f64::from(y.get()) * step - x).abs() <= step / 2.0 * (1.0 + 1e-12));
    }
    let mut out32 = vec![0i32; x.len()];
    quantizer
        .process(mono(&x), InterleavedMut::mono(&mut out32))
        .unwrap();
    for (&y, x) in out32.iter().zip(&x) {
        let step = 2f64.powi(-31);
        assert!((f64::from(y) * step - x).abs() <= step / 2.0 * (1.0 + 1e-12));
    }
}

/// The rule in `Sample`: a value past the range before the clamp clips and counts (1.0 is one
/// step past `MAX`), `-1.0` is `MIN` exactly and is not a clip, and a NaN is silence and not a clip.
#[test]
fn clips_are_counted_and_a_nan_is_silence() {
    let mut quantizer = Quantizer::<f32>::new(ChannelCount::MONO, None, 0);
    let x = [0.5f32, 1.0, 2.0, -1.0, -2.0, f32::NAN];
    let mut out = [0i16; 6];
    let clipped = quantizer
        .process(mono(&x), InterleavedMut::mono(&mut out))
        .unwrap();
    assert_eq!(out, [16384, i16::MAX, i16::MAX, i16::MIN, i16::MIN, 0]);
    assert_eq!(clipped, 3);
}

/// An `f64` signal converts into `i24` by the rule: `x` times `2^23`, rounded half to even.
#[test]
fn an_f64_signal_converts_into_i24_by_the_rule() {
    let mut quantizer = Quantizer::<f64>::new(ChannelCount::MONO, None, 0);
    let x = [0.5, -0.25, 3.0 * 2f64.powi(-24)];
    let mut out = [I24::ZERO; 3];
    quantizer
        .process(mono(&x), InterleavedMut::mono(&mut out))
        .unwrap();
    // 3 * 2^-24 is one and a half steps of 2^-23: the tie goes to 2.
    assert_eq!(out.map(I24::get), [1 << 22, -(1 << 21), 2]);
}

/// A float target has no step: no noise is added whatever the dither, and the conversion is a
/// cast.
#[test]
fn a_float_target_gets_no_noise() {
    let mut quantizer = Quantizer::<f64>::new(ChannelCount::MONO, Some(DitherShape::Triangular), 5);
    let x = tone(256, 48_000.0);
    let mut out = vec![0.0f32; x.len()];
    let clipped = quantizer
        .process(mono(&x), InterleavedMut::mono(&mut out))
        .unwrap();
    assert_eq!(clipped, 0);
    for (&y, &x) in out.iter().zip(&x) {
        assert_eq!(y, x as f32);
    }
}

/// TPDF dither: the mean of the error is 0 and its variance `Δ²/4` (the dither's `1/6` and the
/// rounding's `1/12`, in steps squared), for a tone and for a DC level between two steps alike.
#[test]
fn tpdf_error_moments_do_not_depend_on_the_signal() {
    const N: usize = 1 << 18;
    for x in [
        tone(N, 44_100.0),
        vec![0.3 * STEP; N],
        vec![0.5 * STEP; N],
        vec![0.0; N],
    ] {
        assert_moments(&error_in_steps(None, &x), 0.0, 0.25, 3.0);
    }
}

/// TPDF error moments (mean 0, variance `1/4` step squared) hold in every integer format, the
/// offset-binary `u8` and `u16` and the wide `I24` and `i32` included, unshaped.
#[test]
fn tpdf_error_moments_hold_in_every_integer_format() {
    const N: usize = 1 << 17;
    for_each_format!(I, {
        for x in [tone(N, 44_100.0), vec![0.3 * step_of::<I>(); N]] {
            assert_moments(&error_in_steps_as::<I>(None, &x), 0.0, 0.25, 3.0);
        }
    });
}

/// The shaped error stays within `(1 + feedback_gain)` times 1.5 steps of the format in every
/// integer format, and gets past the unshaped 1.5 steps: the loop's error is read in the format's
/// own grid, offset-binary included.
#[test]
fn the_shaped_error_bound_holds_in_every_integer_format() {
    let shaping = NoiseShaping::psychoacoustic(SampleRate::new(44_100.0).unwrap());
    let gain = shaping.feedback_gain().get();
    for_each_format!(I, {
        let peak = error_in_steps_as::<I>(Some(&shaping), &tone(1 << 16, 44_100.0))
            .iter()
            .fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(peak <= 1.5 * (1.0 + gain) + 1e-9, "{}: {peak}", I::BITS);
        assert!(peak > 1.5, "{}: {peak}", I::BITS);
    });
}

/// Silence in is `I::SILENCE` out (mid-scale for the offset-binary formats), with no dither,
/// unshaped and shaped, and nothing clips.
#[test]
fn silence_in_gives_the_formats_silence_out() {
    let shaping = NoiseShaping::psychoacoustic(SampleRate::new(44_100.0).unwrap());
    for_each_format!(I, {
        for shaped in [false, true] {
            let mut quantizer = Quantizer::<f64>::new(ChannelCount::STEREO, None, 0);
            if shaped {
                quantizer = quantizer.with_noise_shaping(&shaping);
            }
            let x = vec![0.0; 2048];
            let mut out = vec![<I as Sample>::SILENCE; 2048];
            // Not silence beforehand, so a sample the quantizer skips fails.
            out.fill(1.0f64.convert_to::<I>());
            let clipped = quantizer
                .process(
                    Interleaved::new(&x, ChannelCount::STEREO).unwrap(),
                    InterleavedMut::new(&mut out, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
            assert_eq!(clipped, 0);
            assert!(
                out.iter().all(|&y| y == <I as Sample>::SILENCE),
                "{}",
                I::BITS
            );
        }
    });
}

/// A shaped offset-binary target counts a full-scale overload and recovers: `u8` at `2.0` is all
/// `255` and counted, and the silence after it is within `(1 + feedback_gain) / 2` steps of
/// the format's silence once the filter has forgotten it.
#[test]
fn a_shaped_offset_binary_overload_is_counted_and_forgotten() {
    let shaping = NoiseShaping::psychoacoustic(SampleRate::new(44_100.0).unwrap());
    let mut quantizer =
        Quantizer::<f64>::new(ChannelCount::MONO, None, 0).with_noise_shaping(&shaping);
    let loud = vec![2.0; 4096];
    let mut out = vec![0u8; loud.len()];
    let clipped = quantizer
        .process(mono(&loud), InterleavedMut::mono(&mut out))
        .unwrap();
    assert_eq!(clipped, 4096);
    assert!(out.iter().all(|&y| y == u8::MAX));
    let quiet: Vec<u8> = run_as(&mut quantizer, &vec![0.0; 4096], 4096);
    let bound = 0.5 * (1.0 + shaping.feedback_gain().get());
    let worst = quiet[shaping.order()..]
        .iter()
        .map(|&y| (f64::from(y) - f64::from(<u8 as Sample>::SILENCE)).abs())
        .fold(0.0, f64::max);
    assert!(worst <= bound, "{worst} vs {bound}");
}

/// RPDF dither: the mean of the error is 0 for every signal, through the integer path.
#[test]
fn rpdf_error_has_zero_mean() {
    const N: usize = 1 << 18;
    for x in [tone(N, 44_100.0), vec![0.3 * STEP; N]] {
        let mut quantizer =
            Quantizer::new(ChannelCount::MONO, Some(DitherShape::Rectangular), SEED);
        let e: Vec<f64> = run(&mut quantizer, &x, N)
            .iter()
            .zip(&x)
            .map(|(&y, &x)| (f64::from(y) * STEP - x) / STEP)
            .collect();
        let mean = e.iter().sum::<f64>() / N as f64;
        // The variance of the error is at most 1/4 step^2.
        let bound = crate::testing::sigmas(N) * 0.5 / (N as f64).sqrt();
        assert!(mean.abs() <= bound, "mean {mean} vs {bound}");
    }
}

fn sigma_delta(l: u8) -> NoiseShaping {
    NoiseShaping::sigma_delta(crate::SigmaDeltaOrder::new(l).unwrap())
}

/// The error spectrum is `|NTF|²` times the unshaped error's variance `1/4` (in steps squared): the
/// error `e` the loop records is white at that variance and `y - x = e * NTF` exactly. Each of 16
/// equal bands of a Welch estimate (2047 half-overlapped segments, 32 bins a band: the relative
/// standard deviation of a band is under 1 %) matches the band mean of `|NTF|² / 4` over the same
/// bins to 5 %. The unshaped quantizer is the `NTF = 1` case. `1 - z^-1` has `|NTF|² = 4 sin²(ω/2)`.
#[test]
fn the_error_spectrum_follows_the_noise_transfer_function() {
    const N: usize = 1 << 20;
    let first_order = NoiseShaping::from_taps(&[-1.0]).unwrap();
    let cases = [
        (None, 44_100.0),
        (Some(first_order), 44_100.0),
        (
            Some(NoiseShaping::highpass(Hz::new(5000.0), SampleRate::HZ_44100).unwrap()),
            44_100.0,
        ),
        (Some(sigma_delta(1)), 44_100.0),
        (Some(sigma_delta(2)), 44_100.0),
        (Some(sigma_delta(3)), 44_100.0),
        (Some(sigma_delta(4)), 44_100.0),
        (
            Some(NoiseShaping::highpass(Hz::new(5000.0), SampleRate::HZ_96000).unwrap()),
            96_000.0,
        ),
        (
            Some(NoiseShaping::psychoacoustic(
                SampleRate::new(44_100.0).unwrap(),
            )),
            44_100.0,
        ),
        (
            Some(NoiseShaping::psychoacoustic(
                SampleRate::new(96_000.0).unwrap(),
            )),
            96_000.0,
        ),
    ];
    for (shaping, rate) in &cases {
        let e = error_in_steps(shaping.as_ref(), &tone(N, *rate));
        let measured = band_means(&welch(&e, SEGMENT, SEGMENT / 2), 16);
        let taps = shaping.as_ref().map_or(&[][..], NoiseShaping::taps);
        let per = SEGMENT / 2 / 16;
        for (b, got) in measured.iter().enumerate() {
            let want = (b * per..(b + 1) * per)
                .map(|k| ntf_power(taps, k as f64 / SEGMENT as f64 * rate, *rate) / 4.0)
                .sum::<f64>()
                / per as f64;
            assert!(
                (got / want - 1.0).abs() < 0.05,
                "taps {} at {rate} Hz, band {b}: {got} vs {want}",
                taps.len()
            );
        }
    }
}

/// The error of a shaped, dithered run stays within `(1 + feedback_gain)` times the largest error
/// the loop records, 1.5 steps (a step of TPDF dither and half a step of rounding), and the shaping
/// is not slack: the run gets past the unshaped 1.5.
#[test]
fn the_feedback_gain_bounds_the_shaped_error() {
    let shaping = NoiseShaping::psychoacoustic(SampleRate::new(44_100.0).unwrap());
    let gain = shaping.feedback_gain().get();
    assert!(gain > 1.0);
    let peak = error_in_steps(Some(&shaping), &tone(1 << 18, 44_100.0))
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(peak <= 1.5 * (1.0 + gain) + 1e-9, "{peak}");
    assert!(peak > 1.5, "{peak}");
}

/// The output is the same bit for bit however the writes are cut: the history and the dither source
/// both continue across writes.
#[test]
fn the_shaped_output_does_not_depend_on_the_write_sizes() {
    let shaping = NoiseShaping::psychoacoustic(SampleRate::new(48_000.0).unwrap());
    let x = tone(5000, 48_000.0);
    let fresh_quantizer = || {
        Quantizer::<f64>::new(ChannelCount::MONO, Some(DitherShape::Triangular), SEED)
            .with_noise_shaping(&shaping)
    };
    let whole = run(&mut fresh_quantizer(), &x, x.len());
    for piece in [1, 7, 700, 1024, 1025] {
        assert_eq!(
            whole,
            run(&mut fresh_quantizer(), &x, piece),
            "piece {piece}"
        );
    }
}

/// A seed picks the noise, and `restart` with `reset` repeats the first run: the stream from its
/// start and the error history empty.
#[test]
fn a_seed_picks_the_noise_and_restart_repeats_it() {
    let shaping = NoiseShaping::from_taps(&[-1.0, 0.5]).unwrap();
    let x = tone(2000, 48_000.0);
    let fresh_quantizer = |seed| {
        Quantizer::<f64>::new(ChannelCount::MONO, Some(DitherShape::Triangular), seed)
            .with_noise_shaping(&shaping)
    };
    let mut quantizer = fresh_quantizer(1);
    let first = run(&mut quantizer, &x, 2000);
    assert_ne!(first, run(&mut fresh_quantizer(2), &x, 2000));
    quantizer.restart();
    quantizer.reset();
    assert_eq!(first, run(&mut quantizer, &x, 2000));
}

/// `reset` empties the error history and keeps the noise stream's position: with no shaping a reset
/// quantizer is one that ran as many frames of silence, and not one at the start of its stream.
#[test]
fn reset_keeps_the_position_of_the_noise() {
    let x = tone(2000, 48_000.0);
    let fresh_quantizer =
        || Quantizer::<f64>::new(ChannelCount::MONO, Some(DitherShape::Triangular), 1);
    let mut silent = fresh_quantizer();
    run(&mut silent, &vec![0.0; 61], 61);
    let mut reset = fresh_quantizer();
    run(&mut reset, &x[..61], 61);
    reset.reset();
    let after = run(&mut reset, &x, 2000);
    assert_eq!(after, run(&mut silent, &x, 2000));
    assert_ne!(after, run(&mut fresh_quantizer(), &x, 2000));
}

/// An overload (a value past full scale) puts the error at its bound, two steps, and no more: the
/// loop forgets it. Then silence: the first `order` outputs still see the overload and the rest do
/// not, so each is `e + Σ c_k e[n-k]` of rounding errors under half a step, within
/// `(1 + feedback_gain) / 2` steps of silence.
#[test]
fn an_overload_is_forgotten_after_as_many_frames_as_the_filter_has_taps() {
    let shaping = NoiseShaping::psychoacoustic(SampleRate::new(44_100.0).unwrap());
    let mut quantizer =
        Quantizer::<f64>::new(ChannelCount::MONO, None, 0).with_noise_shaping(&shaping);
    let loud = run(&mut quantizer, &vec![2.0; 4096], 4096);
    assert!(loud.iter().all(|&y| y == i16::MAX));
    let quiet = run(&mut quantizer, &vec![0.0; 4096], 4096);
    let bound = 0.5 * (1.0 + shaping.feedback_gain().get());
    let worst = quiet[shaping.order()..]
        .iter()
        .map(|&y| f64::from(y).abs())
        .fold(0.0, f64::max);
    assert!(worst <= bound, "{worst} vs {bound}");
    // Before it forgets, the overload is heard: the error of 2 steps through the filter.
    assert!(
        quiet[..shaping.order()]
            .iter()
            .any(|&y| f64::from(y).abs() > bound)
    );
}

/// A NaN, then an infinity, leave nothing in the history: the NaN is silence, the infinity clips, and
/// the finite signal after them is shaped as before, within `(1 + feedback_gain) / 2` steps of the
/// input once the filter has flushed.
#[test]
fn a_nan_and_an_infinity_do_not_latch_in_the_history() {
    let shaping = NoiseShaping::psychoacoustic(SampleRate::new(44_100.0).unwrap());
    let mut quantizer =
        Quantizer::<f64>::new(ChannelCount::MONO, None, 0).with_noise_shaping(&shaping);
    let mut x = vec![0.1; 8];
    x[2] = f64::NAN;
    x[5] = f64::INFINITY;
    let mut out = vec![0i16; 8];
    let clipped = quantizer
        .process(mono(&x), InterleavedMut::mono(&mut out))
        .unwrap();
    assert_eq!((out[2], clipped), (0, 1));
    assert_eq!(out[5], i16::MAX);
    let finite = tone(4096, 44_100.0);
    let y = run(&mut quantizer, &finite, 4096);
    let bound = 0.5 * (1.0 + shaping.feedback_gain().get());
    for (&y, &x) in y.iter().zip(&finite).skip(shaping.order()) {
        let err = (f64::from(y) * STEP - x).abs() / STEP;
        assert!(err <= bound, "error {err} steps past {bound}");
    }
}

/// Each channel has its own history: with the left overloaded and the right silent, the right stays
/// exactly 0 (a zero quantizes to zero with nothing fed back) and the left is clipped.
#[test]
fn each_channel_keeps_its_own_history() {
    let shaping = NoiseShaping::psychoacoustic(SampleRate::new(44_100.0).unwrap());
    let mut quantizer =
        Quantizer::<f64>::new(ChannelCount::STEREO, None, 0).with_noise_shaping(&shaping);
    let x: Vec<f64> = (0..4096).flat_map(|_| [2.0, 0.0]).collect();
    let mut out = vec![0i16; x.len()];
    let clipped = quantizer
        .process(
            Interleaved::new(&x, ChannelCount::STEREO).unwrap(),
            InterleavedMut::new(&mut out, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
    assert!(out.chunks(2).all(|f| f[0] == i16::MAX && f[1] == 0));
    assert_eq!(clipped, 4096);
}

/// The dither draws go frame by frame and channel by channel: a stereo run with the same signal in
/// both channels gets the draws of a mono run of twice the length, left then right.
#[test]
fn the_noise_runs_in_frame_order_across_channels() {
    let x = tone(500, 44_100.0);
    let mut stereo =
        Quantizer::<f64>::new(ChannelCount::STEREO, Some(DitherShape::Triangular), SEED);
    let both: Vec<f64> = x.iter().flat_map(|&v| [v, v]).collect();
    let mut out = vec![0i16; both.len()];
    stereo
        .process(
            Interleaved::new(&both, ChannelCount::STEREO).unwrap(),
            InterleavedMut::new(&mut out, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
    let mut single = Quantizer::<f64>::new(ChannelCount::MONO, Some(DitherShape::Triangular), SEED);
    assert_eq!(out, run(&mut single, &both, both.len()));
}

/// The channels' errors are independent: with the same signal in both channels of a seeded TPDF
/// run, the correlation of the left and right errors is within `sigmas / sqrt(n)` of zero (the
/// standard deviation of a sample correlation of independent series is `1 / sqrt(n)`).
#[test]
fn the_left_and_right_errors_are_uncorrelated() {
    const N: usize = 1 << 17;
    let x = tone(N, 44_100.0);
    let both: Vec<f64> = x.iter().flat_map(|&v| [v, v]).collect();
    let mut out = vec![0i16; both.len()];
    Quantizer::<f64>::new(ChannelCount::STEREO, Some(DitherShape::Triangular), SEED)
        .process(
            Interleaved::new(&both, ChannelCount::STEREO).unwrap(),
            InterleavedMut::new(&mut out, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
    let error = |c: usize| -> Vec<f64> {
        out.chunks(2)
            .zip(&x)
            .map(|(f, &x)| (f64::from(f[c]) * STEP - x) / STEP)
            .collect()
    };
    let (left, right) = (error(0), error(1));
    let (ml, vl) = moments(&left);
    let (mr, vr) = moments(&right);
    let cov = left
        .iter()
        .zip(&right)
        .map(|(l, r)| (l - ml) * (r - mr))
        .sum::<f64>()
        / N as f64;
    let correlation = cov / f64::sqrt(vl * vr);
    let bound = crate::testing::sigmas(N) / f64::sqrt(N as f64);
    assert!(correlation.abs() <= bound, "{correlation} vs {bound}");
}

#[test]
fn a_view_of_the_wrong_shape_is_refused_and_nothing_is_written() {
    let mut quantizer =
        Quantizer::<f32>::new(ChannelCount::STEREO, Some(DitherShape::Triangular), 0);
    let x = [0.1f32; 8];
    let mut out = [7i16; 8];
    let stereo_in = Interleaved::new(&x, ChannelCount::STEREO).unwrap();
    fn stereo_out(out: &mut [i16]) -> InterleavedMut<'_, i16> {
        InterleavedMut::new(out, ChannelCount::STEREO).unwrap()
    }
    assert_eq!(
        quantizer.process(mono(&x), stereo_out(&mut out)),
        Err(BlockMismatch::Input {
            expected: ChannelCount::STEREO,
            found: ChannelCount::MONO
        })
    );
    assert_eq!(
        quantizer.process(stereo_in, InterleavedMut::mono(&mut out)),
        Err(BlockMismatch::Output {
            expected: ChannelCount::STEREO,
            found: ChannelCount::MONO
        })
    );
    assert_eq!(
        quantizer.process(stereo_in, stereo_out(&mut out[..6])),
        Err(BlockMismatch::Frames {
            expected: Samples::new(4),
            found: Samples::new(3)
        })
    );
    assert_eq!(out, [7; 8]);
}

/// The error the loop records is clamped to two steps. With the first-order filter `[-1]` (exact
/// taps), `2.0` clips at `i16::MAX` with an error of 32771 steps, recorded as 2 steps, so the next
/// value of 0 is `0 + 2 steps`: exactly `+2`, where a bound of 20 steps gives 20 and no bound
/// 32771 clipped to `i16::MAX`. The same at the other end of the range, and in an offset-binary
/// format whose silence is 128.
#[test]
fn the_error_the_loop_records_is_clamped_to_two_steps() {
    let shaping = NoiseShaping::from_taps(&[-1.0]).unwrap();
    let fresh_quantizer =
        || Quantizer::<f64>::new(ChannelCount::MONO, None, 0).with_noise_shaping(&shaping);
    assert_eq!(run(&mut fresh_quantizer(), &[2.0, 0.0], 2), [i16::MAX, 2]);
    assert_eq!(run(&mut fresh_quantizer(), &[-2.0, 0.0], 2), [i16::MIN, -2]);
    assert_eq!(
        run_as::<u8>(&mut fresh_quantizer(), &[2.0, 0.0], 2),
        [u8::MAX, 130]
    );
    assert_eq!(
        run_as::<u8>(&mut fresh_quantizer(), &[-2.0, 0.0], 2),
        [0, 126]
    );
}

/// An `f32` quantizer into `i16` with TPDF dither has the error moments `0` and `Δ²/4` of the
/// `f64` one.
#[test]
fn an_f32_quantizer_has_the_tpdf_error_moments() {
    const N: usize = 1 << 16;
    let x: Vec<f32> = (0..N).map(|i| 0.3 * ((i as f32) * 0.01).sin()).collect();
    let mut quantizer =
        Quantizer::<f32>::new(ChannelCount::MONO, Some(DitherShape::Triangular), SEED);
    let mut out = vec![0i16; N];
    quantizer
        .process(mono(&x), InterleavedMut::mono(&mut out))
        .unwrap();
    let error: Vec<f64> = out
        .iter()
        .zip(&x)
        .map(|(&y, &x)| f64::from(y) - f64::from(x) * 32768.0)
        .collect();
    // In steps: mean 0, variance 1/4, and the error of a TPDF-dithered round has kurtosis under 3.
    assert_moments(&error, 0.0, 0.25, 3.0);
}

/// Every sigma-delta order is stable within its stated input range, `|x| <= 1 - (1 + gain) * 1.5 *
/// step` (TPDF dither of one step and half a step of rounding make the loop's error at most 1.5
/// steps): over a seeded uniform input of that amplitude and 2^17 frames, in `u8` (the coarsest
/// step, `2^-7`) and `i16`, nothing clips, the output stays within `(1 + gain) * 1.5` steps of the
/// input, and the shaping is used (the error gets past the unshaped 1.5 steps).
#[test]
fn every_sigma_delta_order_is_stable_within_its_input_range() {
    use rand_core::{Rng, SeedableRng};
    const N: usize = 1 << 17;
    fn check<I: Sample>(l: u8) {
        let shaping = sigma_delta(l);
        let gain = shaping.feedback_gain().get();
        let step = step_of::<I>();
        let range = 1.0 - (1.0 + gain) * 1.5 * step - step;
        let mut rng = rand_xoshiro::SplitMix64::seed_from_u64(SEED);
        let x: Vec<f64> = (0..N)
            .map(|_| ((rng.next_u64() >> 11) as f64 / (1u64 << 52) as f64 - 1.0) * range)
            .collect();
        let mut quantizer = Quantizer::new(ChannelCount::MONO, Some(DitherShape::Triangular), SEED)
            .with_noise_shaping(&shaping);
        let mut out = vec![I::SILENCE; N];
        let clipped = quantizer
            .process(mono(&x), InterleavedMut::mono(&mut out))
            .unwrap();
        assert_eq!(clipped, 0, "order {l}");
        let worst = out
            .iter()
            .zip(&x)
            .map(|(&y, &x)| ((y.to_f64() - x) / step).abs())
            .fold(0.0, f64::max);
        assert!(worst <= (1.0 + gain) * 1.5, "order {l}: {worst}");
        assert!(worst > 1.5, "order {l}: {worst}");
    }
    for l in 1..=4 {
        check::<u8>(l);
        check::<i16>(l);
    }
}
