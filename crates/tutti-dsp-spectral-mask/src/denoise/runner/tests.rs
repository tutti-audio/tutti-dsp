use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_fixtures::{noise, sine};
use tutti_dsp_stft::{HopSize, StftGeometry, WindowLength, analyze};
use tutti_dsp_window::CosineWindow;
use tutti_spectrum::{Bin, ColumnCount, GridError};
use tutti_units::{Hz, SampleRate, Samples};

use super::*;
use crate::denoise::{
    NoiseAverager, OverSubtraction, Smoothing, SpectralFloor, SpectralSubtraction, Wiener,
};

const WINDOW: usize = 512;
const HOP: usize = 128;

fn stft_geometry() -> StftGeometry {
    StftGeometry::new(
        SampleRate::new(48_000.0).unwrap(),
        WindowLength::new(Samples::new(WINDOW)).unwrap(),
        HopSize::new(Samples::new(HOP)).unwrap(),
    )
    .with_window(CosineWindow::HANN)
}

fn geometry() -> ColaGeometry {
    ColaGeometry::try_from(stft_geometry()).unwrap()
}

fn subtraction(over: f64, floor: f64) -> SpectralSubtraction {
    SpectralSubtraction::new(
        OverSubtraction::new(over).unwrap(),
        SpectralFloor::new(floor).unwrap(),
    )
}

/// The profile of `signal`: the mean magnitude of each bin of its frames.
fn profile_of(signal: &[f64]) -> NoiseProfile<f64> {
    let frames = analyze(stft_geometry(), signal);
    let mut averager = NoiseAverager::<f64>::new(frames.columns());
    for row in frames.rows() {
        averager.add_spectrum(row).unwrap();
    }
    averager.profile()
}

fn denoiser<R: GainRule>(rule: R, profile: &NoiseProfile<f64>) -> Denoiser<f64, R> {
    Denoiser::new(ChannelCount::MONO, geometry(), rule, profile).unwrap()
}

fn silent() -> NoiseProfile<f64> {
    NoiseProfile::silent(stft_geometry().bins())
}

/// Runs `input` through `denoiser` in blocks of `block` frames, every block giving as many frames
/// as it took.
fn run<R: GainRule>(denoiser: &mut Denoiser<f64, R>, input: &[f64], block: usize) -> Vec<f64> {
    let mut output = vec![0.0; input.len()];
    let mut at = 0;
    while at < input.len() {
        let n = block.min(input.len() - at);
        let counts = denoiser
            .process(
                Planes::mono(&input[at..at + n]),
                PlanesMut::mono(&mut output[at..at + n]),
            )
            .unwrap();
        assert_eq!((counts.consumed.get(), counts.produced.get()), (n, n));
        at += n;
    }
    output
}

fn delayed(input: &[f64], by: usize) -> Vec<f64> {
    let mut out = vec![0.0; by];
    out.extend_from_slice(input);
    out.truncate(input.len());
    out
}

fn assert_all_within(got: &[f64], want: &[f64], from: usize, tolerance: f64) {
    for (n, (g, w)) in got.iter().zip(want).enumerate().skip(from) {
        assert!((g - w).abs() <= tolerance, "frame {n}: {g} against {w}");
    }
}

fn rms(x: &[f64]) -> f64 {
    (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt()
}

/// A clean sine against a profile of no noise is passed unchanged, `latency` late: every gain is 1
/// and the transform returns what it is given.
#[test]
fn a_sine_against_a_zero_profile_is_passed_unchanged_one_latency_late() {
    let rate = SampleRate::new(48_000.0).unwrap();
    let input = sine(8_192, Hz::new(1_234.5), rate);
    for rule_floor in [0.0, 0.5] {
        let mut subtracting = denoiser(subtraction(8.0, rule_floor), &silent());
        assert_eq!(subtracting.latency().samples().get(), WINDOW);
        let out = run(&mut subtracting, &input, 700);
        assert_all_within(&out, &delayed(&input, WINDOW), 0, 1e-9);
    }
    let wiener = Wiener::new(
        stft_geometry().bins(),
        Smoothing::new(0.9).unwrap(),
        SpectralFloor::new(0.1).unwrap(),
    );
    let out = run(&mut denoiser(wiener, &silent()), &input, 700);
    assert_all_within(&out, &delayed(&input, WINDOW), 0, 1e-9);
}

/// Noise against its own profile is output at the floor: with the factor at its largest no bin of
/// a noise frame is above `alpha` times the profile, so every gain is the floor and the output is
/// the floor times the input, `latency` late.
#[test]
fn noise_against_its_own_profile_is_output_at_the_floor() {
    let input = noise(16_384, 31);
    let profile = profile_of(&input);
    for floor in [0.0, 0.1, 0.5] {
        let mut denoiser = denoiser(subtraction(20.0, floor), &profile);
        let out = run(&mut denoiser, &input, 1_000);
        let want: Vec<f64> = delayed(&input, WINDOW).iter().map(|x| floor * x).collect();
        assert_all_within(&out, &want, 0, 1e-9);
    }
}

/// A sine well above the noise survives and the noise goes: the output is closer to the sine
/// than the input is, by a third of the noise's level, under each rule.
#[test]
fn a_sine_over_noise_keeps_the_sine_and_loses_the_noise() {
    let rate = SampleRate::new(48_000.0).unwrap();
    let hiss: Vec<f64> = noise(16_384, 77).iter().map(|x| x * 0.01).collect();
    let clean = sine(16_384, Hz::new(2_000.0), rate);
    let input: Vec<f64> = clean.iter().zip(&hiss).map(|(s, n)| s + n).collect();
    let profile = profile_of(&hiss);
    let wiener = Wiener::new(
        stft_geometry().bins(),
        Smoothing::new(0.0).unwrap(),
        SpectralFloor::new(0.0).unwrap(),
    );
    let want = delayed(&clean, WINDOW);
    let from = 2 * WINDOW;
    let before = rms(&hiss[from..]);
    let out = run(
        &mut denoiser(subtraction(2.0, 0.0), &profile),
        &input,
        1_000,
    );
    let error: Vec<f64> = out.iter().zip(&want).map(|(o, w)| o - w).collect();
    assert!(
        rms(&error[from..]) < 0.7 * before,
        "{} against {before}",
        rms(&error[from..])
    );
    let out = run(&mut denoiser(wiener, &profile), &input, 1_000);
    let error: Vec<f64> = out.iter().zip(&want).map(|(o, w)| o - w).collect();
    assert!(
        rms(&error[from..]) < 0.7 * before,
        "{} against {before}",
        rms(&error[from..])
    );
}

/// The cut of the stream does not matter: any block size gives the bits of one call, with a rule
/// that keeps state too.
#[test]
fn any_cut_of_the_stream_renders_the_same_bits() {
    let input = noise(6_000, 21);
    let profile = profile_of(&noise(6_000, 22));
    let render = |block: usize| {
        let wiener = Wiener::new(
            stft_geometry().bins(),
            Smoothing::new(0.8).unwrap(),
            SpectralFloor::new(0.05).unwrap(),
        );
        run(&mut denoiser(wiener, &profile), &input, block)
    };
    let whole = render(input.len());
    for block in [1, 77, 128, 1_000] {
        assert_eq!(render(block), whole, "block {block}");
    }
}

/// One gain serves the channels: identical channels stay identical bit for bit and equal the
/// mono run.
#[test]
fn identical_channels_stay_identical() {
    let mono = noise(6_000, 8);
    let profile = profile_of(&noise(6_000, 9));
    let both: Vec<f64> = mono.iter().chain(&mono).copied().collect();
    let mut stereo = Denoiser::new(
        ChannelCount::STEREO,
        geometry(),
        subtraction(2.0, 0.1),
        &profile,
    )
    .unwrap();
    let mut out = vec![0.0; both.len()];
    stereo
        .process(
            Planes::new(&both, ChannelCount::STEREO).unwrap(),
            PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
    let (left, right) = out.split_at(6_000);
    assert_eq!(left, right);
    assert_eq!(
        left,
        run(&mut denoiser(subtraction(2.0, 0.1), &profile), &mono, 6_000)
    );
}

/// A profile of the wrong width is refused, at the call that takes it, and a block of the wrong
/// width is refused.
#[test]
fn a_wrong_shape_is_refused() {
    let wrong = NoiseProfile::<f64>::silent(ColumnCount::new(10));
    assert!(matches!(
        Denoiser::new(
            ChannelCount::MONO,
            geometry(),
            subtraction(1.0, 0.0),
            &wrong
        ),
        Err(MaskError::Shape(GridError::Width { found: 10, .. }))
    ));
    let mut denoiser = denoiser(subtraction(1.0, 0.0), &silent());
    assert!(denoiser.set_profile(&wrong).is_err());
    let input = [0.0f64; 256];
    let mut output = [0.0f64; 128];
    let result = denoiser.process(
        Planes::new(&input, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    );
    assert!(matches!(result, Err(BlockMismatch::Input { .. })));
}

/// A new profile applies from the next frames: the noise comes out at the floor under its own,
/// and whole under silence.
#[test]
fn a_new_profile_applies_from_the_next_frames() {
    let input = noise(8_192, 3);
    let mut denoiser = denoiser(subtraction(20.0, 0.0), &profile_of(&input));
    let first = run(&mut denoiser, &input, 512);
    assert!(first.iter().all(|x| x.abs() < 1e-9));
    denoiser.set_profile(&silent()).unwrap();
    let second = run(&mut denoiser, &input, 512);
    assert_all_within(&second, &delayed(&input, WINDOW), 2 * WINDOW, 1e-9);
}

/// A reset starts the stream again: the run after it is the bits of a fresh denoiser's, state
/// kept by the rule included.
#[test]
fn a_reset_is_a_fresh_denoiser() {
    let input = noise(5_000, 2);
    let profile = profile_of(&noise(5_000, 6));
    let make = || {
        denoiser(
            Wiener::new(
                stft_geometry().bins(),
                Smoothing::new(0.9).unwrap(),
                SpectralFloor::new(0.0).unwrap(),
            ),
            &profile,
        )
    };
    let mut used = make();
    run(&mut used, &noise(3_000, 99), 400);
    used.reset();
    assert_eq!(run(&mut used, &input, 400), run(&mut make(), &input, 400));
}

/// A non-finite input sample reaches the output for the frames whose windows hold it, and the
/// rule's estimate is cleared after them: what follows is the bits of a fresh denoiser fed the same
/// signal after silence, though the frames before it were loud and the smoothing is long. The signal starts after the last frame
/// that holds the sample, so a stale estimate would change its first gains.
#[test]
fn a_non_finite_sample_clears_the_rules_state() {
    let nan_at = 4_096;
    let len = 8_192;
    let profile = profile_of(&noise(len, 41));
    // The signal starts after the last frame that holds the sample, so no clean frame has a part of
    // it before the rule's estimate is cleared.
    let resume = nan_at + WINDOW;
    let tail = noise(len - resume, 42);
    let mut input = vec![0.0; len];
    input[..nan_at].copy_from_slice(
        &noise(nan_at, 40)
            .iter()
            .map(|x| x * 20.0)
            .collect::<Vec<_>>(),
    );
    input[nan_at] = f64::NAN;
    input[resume..].copy_from_slice(&tail);
    let mut quiet = vec![0.0; len];
    quiet[resume..].copy_from_slice(&tail);

    let make = || {
        denoiser(
            Wiener::new(
                stft_geometry().bins(),
                Smoothing::new(0.99).unwrap(),
                SpectralFloor::new(0.0).unwrap(),
            ),
            &profile,
        )
    };
    let out = run(&mut make(), &input, 500);
    let last_nan = out
        .iter()
        .rposition(|x| !x.is_finite())
        .expect("the sample is passed on");
    assert!(last_nan >= nan_at, "{last_nan}");
    let want = run(&mut make(), &quiet, 500);
    assert!(last_nan + 1 + 2 * WINDOW < len);
    assert_eq!(out[last_nan + 1..], want[last_nan + 1..]);
}

/// A rule that counts its resets and gives every bin its input back.
#[derive(Clone, Copy)]
struct Counting(usize);

impl GainRule for Counting {
    fn gains<F: tutti_units::Real>(
        &mut self,
        _: Spectrum<'_, F, Bin>,
        _: Spectrum<'_, F, Bin>,
        mut gains: SpectrumMut<'_, F, Bin>,
    ) -> Result<(), MaskError> {
        gains.fill(F::ONE);
        Ok(())
    }

    fn reset(&mut self) {
        self.0 += 1;
    }
}

/// Resetting the denoiser resets its rule once, and a stream with no fault does not.
#[test]
fn a_reset_resets_the_rule() {
    let mut denoiser = denoiser(Counting(0), &silent());
    run(&mut denoiser, &noise(2_000, 1), 300);
    assert_eq!(denoiser.rule().0, 0);
    denoiser.reset();
    assert_eq!(denoiser.rule().0, 1);
}
