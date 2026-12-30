use tutti_buffers::{BlockMismatch, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fixtures::{noise, sine};
use tutti_dsp_stft::{HopSize, StftGeometry, WindowLength, analyze};
use tutti_dsp_window::CosineWindow;
use tutti_spectrum::{Bin, ColumnCount, GridError};
use tutti_units::{Hz, SampleRate, Samples, Seconds};

use super::*;
use crate::denoise::{
    LogSpectralAmplitude, MinimumStatistics, NoiseAverager, NoiseSource, OverSubtraction,
    SearchWindow, Smoothing, SpectralFloor, SpectralSubtraction, Wiener,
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
    averager.to_profile()
}

fn denoiser<R: GainRule>(rule: R, profile: &NoiseProfile<f64>) -> Denoiser<f64, R> {
    Denoiser::new(ChannelCount::MONO, geometry(), rule, profile.clone()).unwrap()
}

fn silent() -> NoiseProfile<f64> {
    NoiseProfile::silent(stft_geometry().bins())
}

/// Runs `input` through `denoiser` in blocks of `block` frames, every block giving as many frames
/// as it took.
fn run<R: GainRule, N: NoiseSource<f64>>(
    denoiser: &mut Denoiser<f64, R, N>,
    input: &[f64],
    block: usize,
) -> Vec<f64> {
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
        assert_eq!(subtracting.latency().get().get(), WINDOW);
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
        profile.clone(),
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
            wrong.clone()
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
fn a_restart_is_a_fresh_denoiser() {
    let input = noise(5_000, 2);
    let profile = profile_of(&noise(5_000, 6));
    let fresh_denoiser = || {
        denoiser(
            Wiener::new(
                stft_geometry().bins(),
                Smoothing::new(0.9).unwrap(),
                SpectralFloor::new(0.0).unwrap(),
            ),
            &profile,
        )
    };
    let mut used = fresh_denoiser();
    run(&mut used, &noise(3_000, 99), 400);
    used.restart();
    assert_eq!(
        run(&mut used, &input, 400),
        run(&mut fresh_denoiser(), &input, 400)
    );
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

    let fresh_denoiser = || {
        denoiser(
            Wiener::new(
                stft_geometry().bins(),
                Smoothing::new(0.99).unwrap(),
                SpectralFloor::new(0.0).unwrap(),
            ),
            &profile,
        )
    };
    let out = run(&mut fresh_denoiser(), &input, 500);
    let last_nan = out
        .iter()
        .rposition(|x| !x.is_finite())
        .expect("the sample is passed on");
    assert!(last_nan >= nan_at, "{last_nan}");
    let want = run(&mut fresh_denoiser(), &quiet, 500);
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

/// Runs `input` through `denoiser` and then `finish`: the output over the whole stream, the
/// `finish_len` asked before the finish and the frames it wrote. The finish's block is longer than
/// `finish_len` and filled with ones, so a frame written past it shows.
fn run_to_the_end<R: GainRule>(
    denoiser: &mut Denoiser<f64, R>,
    input: &[f64],
) -> (Vec<f64>, usize, usize) {
    let mut output = run(denoiser, input, 700);
    let finish_len = denoiser.finish_len().get();
    let mut tail = vec![1.0; finish_len + 300];
    let written = denoiser.finish(PlanesMut::mono(&mut tail)).unwrap().get();
    assert!(
        tail[finish_len..].iter().all(|&x| x == 0.0),
        "what follows the finish is silence"
    );
    output.extend_from_slice(&tail[..finish_len]);
    (output, finish_len, written)
}

/// Against a zero profile every gain is 1, so a finished stream is the input delayed by
/// `latency`, in full: through the last sample, and on to silence.
#[test]
fn a_finish_against_a_zero_profile_gives_the_delayed_input_through_the_last_sample() {
    for len in [0, 300, 2_000, 4_321] {
        let input = noise(len, 21);
        let mut denoiser = denoiser(subtraction(1.0, 0.0), &silent());
        let latency = denoiser.latency().get().get();
        let (out, finish_len, written) = run_to_the_end(&mut denoiser, &input);
        assert_eq!(written, finish_len);
        assert!(finish_len >= latency, "{finish_len} frames hold {latency}");
        assert_eq!(out.len(), len + finish_len);
        let mut want = vec![0.0; latency];
        want.extend_from_slice(&input);
        want.resize(out.len(), 0.0);
        assert_all_within(&out, &want, 0, 1e-9);
    }
}

/// `finish_len` is the window and the frames on to the next hop of the input: `window + hop - n %
/// hop` for `n` frames taken since the start, which is a window of silence's frames.
#[test]
fn the_finish_len_is_one_window_and_the_frames_to_the_next_hop() {
    for len in [0, 100, 1_000, 3_333, 4_096] {
        let mut denoiser = denoiser(subtraction(1.0, 0.0), &silent());
        let (_, finish_len, written) = run_to_the_end(&mut denoiser, &noise(len, 3));
        assert_eq!(written, finish_len);
        assert_eq!(finish_len, WINDOW + HOP - len % HOP, "{len} frames");
    }
}

/// A finish is the stream fed silence: the frames it writes are those of a stream given the input
/// and then zeros, bit for bit, under a rule with state.
#[test]
fn a_finish_is_the_stream_fed_silence() {
    let input = noise(2_900, 5);
    let profile = profile_of(&noise(4_000, 6));
    let fresh_denoiser = || {
        denoiser(
            Wiener::new(
                stft_geometry().bins(),
                Smoothing::new(0.9).unwrap(),
                SpectralFloor::new(0.1).unwrap(),
            ),
            &profile,
        )
    };
    let mut ended = fresh_denoiser();
    let (ended_out, finish_len, _) = run_to_the_end(&mut ended, &input);
    let mut padded = fresh_denoiser();
    let mut with_zeros = input.clone();
    with_zeros.extend(std::iter::repeat_n(0.0, finish_len + WINDOW));
    let whole = run(&mut padded, &with_zeros, 700);
    assert_eq!(ended_out[..], whole[..ended_out.len()]);
}

/// A block of the wrong width is refused by the finish, and nothing is run.
#[test]
fn a_finish_into_a_block_of_the_wrong_width_is_refused() {
    let mut denoiser = denoiser(subtraction(1.0, 0.0), &silent());
    let mut wide = [0.0f64; 256];
    let result = denoiser.finish(PlanesMut::new(&mut wide, ChannelCount::STEREO).unwrap());
    assert!(matches!(result, Err(BlockMismatch::Output { .. })));
}

/// A finished or discarded denoiser that is reset is a fresh one, bit for bit: neither leaves a
/// state the reset does not clear.
#[test]
fn a_restart_after_a_finish_or_a_discard_is_a_fresh_denoiser() {
    let input = noise(4_000, 12);
    let profile = profile_of(&noise(4_000, 6));
    let fresh_denoiser = || {
        denoiser(
            Wiener::new(
                stft_geometry().bins(),
                Smoothing::new(0.9).unwrap(),
                SpectralFloor::new(0.1).unwrap(),
            ),
            &profile,
        )
    };
    let mut fresh = fresh_denoiser();
    let want = run(&mut fresh, &input, 400);

    let mut finished = fresh_denoiser();
    run_to_the_end(&mut finished, &noise(3_000, 77));
    finished.restart();
    assert_eq!(run(&mut finished, &input, 400), want);

    let mut discarded = fresh_denoiser();
    let other = noise(3_000, 78);
    discarded
        .discard(Planes::mono(&other), Samples::new(1_500))
        .unwrap();
    discarded.restart();
    assert_eq!(run(&mut discarded, &input, 400), want);
}

/// `discard` leaves the stream as `process` would: the same counts, and, a window on, the same
/// bits. The Wiener rule's decision-directed estimate is the state that cannot be rebuilt from the
/// output, so equal bits are the proof that it advanced as if the frames had been synthesised.
#[test]
fn discard_leaves_the_stream_as_process_would_a_window_on() {
    let (discarded, total) = (2_048, 6_000);
    let input = noise(12_000, 15);
    let profile = profile_of(&noise(4_000, 6));
    let run_with = |discard: bool| {
        let mut denoiser = denoiser(
            Wiener::new(
                stft_geometry().bins(),
                Smoothing::new(0.9).unwrap(),
                SpectralFloor::new(0.1).unwrap(),
            ),
            &profile,
        );
        let mut out = vec![0.0; total];
        let needed = denoiser.input_needed(Samples::new(discarded)).get();
        let first = if discard {
            denoiser
                .discard(Planes::mono(&input[..needed]), Samples::new(discarded))
                .unwrap()
        } else {
            denoiser
                .process(
                    Planes::mono(&input[..needed]),
                    PlanesMut::mono(&mut out[..discarded]),
                )
                .unwrap()
        };
        assert_eq!(first.produced.get(), discarded);
        let rest = total - discarded;
        let more = denoiser.input_needed(Samples::new(rest)).get();
        let at = first.consumed.get();
        let second = denoiser
            .process(
                Planes::mono(&input[at..at + more]),
                PlanesMut::mono(&mut out[discarded..]),
            )
            .unwrap();
        assert_eq!(second.produced.get(), rest);
        (first, second, out)
    };
    let (kept_first, kept_second, kept) = run_with(false);
    let (dropped_first, dropped_second, dropped) = run_with(true);
    assert_eq!(dropped_first, kept_first);
    assert_eq!(dropped_second, kept_second);
    assert_eq!(&dropped[discarded + WINDOW..], &kept[discarded + WINDOW..]);
    let short = (discarded..discarded + WINDOW - HOP)
        .map(|n| (dropped[n] - kept[n]).abs())
        .fold(0.0, f64::max);
    assert!(short > 1e-3, "the overlap-add was whole");
}

fn wiener_rule() -> Wiener {
    Wiener::new(
        stft_geometry().bins(),
        Smoothing::new(0.0).unwrap(),
        SpectralFloor::new(0.0).unwrap(),
    )
}

fn tracking() -> Denoiser<f64, Wiener, MinimumStatistics<f64>> {
    Denoiser::new(
        ChannelCount::MONO,
        geometry(),
        wiener_rule(),
        MinimumStatistics::new(
            stft_geometry().bins(),
            SearchWindow::default(),
            Seconds::new(HOP as f64 / 48_000.0),
        ),
    )
    .unwrap()
}

/// The power ratio of the output to the input of white noise under the Wiener gain of the
/// plain power subtraction, `max(gamma - 1, 0) / gamma` with `gamma` exponential of mean 1 (a
/// bin of Gaussian noise), against the exact noise power: `E[(gamma - 1)^2 / gamma ; gamma > 1] =
/// E1(1)` = 0.2194 (Abramowitz and Stegun 5.1, table 5.1), so an amplitude ratio of 0.468.
const WIENER_POWER_RATIO_OF_NOISE: f64 = 0.219_383_934_395_520_27;

/// A denoiser that tracks the noise takes white noise down with no profile: the output has under
/// 0.5 of the input's amplitude (0.44 measured). A profile of the exact noise power gives 0.42 through the same
/// transform (the closed form of a bin by itself is 0.468, the amplitude of `E1(1)` in power:
/// A. and S. table 5.1); the tracker's estimate wanders from bin to bin, which leaves more of the
/// noise, but never as much as the input.
#[test]
fn a_tracking_denoiser_removes_stationary_noise_without_a_profile() {
    let hiss: Vec<f64> = noise(48_000, 41).iter().map(|x| x * 0.1).collect();
    let out = run(&mut tracking(), &hiss, 1_000);
    let tail = 24_000..hiss.len();
    let ratio = rms(&out[tail.clone()]) / rms(&hiss[tail]);
    assert!((0.38..0.5).contains(&ratio), "{ratio}");
}

/// The noise rises to four times the amplitude: the tracker follows it and takes it down by as
/// much as the quiet, where a profile of the quiet noise lets the loud through.
#[test]
fn a_tracking_denoiser_follows_a_noise_that_rises_where_a_profile_does_not() {
    let quiet: Vec<f64> = noise(24_000, 51).iter().map(|x| x * 0.05).collect();
    let loud: Vec<f64> = noise(48_000, 52).iter().map(|x| x * 0.2).collect();
    let input: Vec<f64> = quiet.iter().chain(&loud).copied().collect();
    let tail = 60_000..input.len();
    let ratio_of = |out: &[f64]| rms(&out[tail.clone()]) / rms(&input[tail.clone()]);

    let followed = ratio_of(&run(&mut tracking(), &input, 1_000));
    let fixed = ratio_of(&run(
        &mut denoiser(wiener_rule(), &profile_of(&quiet)),
        &input,
        1_000,
    ));
    assert!((0.38..0.5).contains(&followed), "{followed}");
    assert!(
        fixed > 0.9,
        "a profile of the quiet noise passes the loud: {fixed}"
    );
}

/// A tone that comes and goes over noise is kept while it sounds: it is off for longer than the
/// search window, so the minimum is the noise's. (A tone that never stops is not noise to a
/// minimum and is removed: the limit the tracker's docs state.)
#[test]
fn a_tracking_denoiser_keeps_a_tone_that_comes_and_goes() {
    let rate = SampleRate::new(48_000.0).unwrap();
    let len = 120_000;
    let hiss: Vec<f64> = noise(len, 77).iter().map(|x| x * 0.01).collect();
    let tone = sine(len, Hz::new(2_000.0), rate);
    // On for 6000 samples of every 20000, the search window being 96 hops of 128 = 12288.
    let gate = |i: usize| i % 20_000 < 6_000;
    let input: Vec<f64> = (0..len)
        .map(|i| hiss[i] + if gate(i) { tone[i] } else { 0.0 })
        .collect();
    let out = run(&mut tracking(), &input, 1_000);
    // Inside the last two bursts, clear of the transform's window at both ends.
    for burst in [80_000, 100_000] {
        let on = burst + 2 * WINDOW + WINDOW..burst + 6_000 - WINDOW;
        let kept = rms(&out[on.clone()]) / rms(&input[on.clone()]);
        assert!(kept > 0.95 && kept < 1.05, "burst at {burst}: {kept}");
    }
}

/// A non-finite input sample resets the tracker with the rule: the output is finite once the
/// window that contains it has passed, and the tracker follows the noise again.
#[test]
fn a_non_finite_sample_resets_the_tracker_and_nothing_latches() {
    let mut input: Vec<f64> = noise(48_000, 61).iter().map(|x| x * 0.1).collect();
    input[10_000] = f64::NAN;
    let mut tracked = tracking();
    let out = run(&mut tracked, &input, 1_000);
    assert!(out[10_000 + 2 * WINDOW..].iter().all(|x| x.is_finite()));
    let tail = 30_000..input.len();
    let ratio = rms(&out[tail.clone()]) / rms(&input[tail]);
    let want = WIENER_POWER_RATIO_OF_NOISE.sqrt();
    assert!((ratio / want - 1.0).abs() < 0.2, "{ratio} against {want}");
}

/// `reset` clears the tracker with the stream: a reset denoiser is a fresh one, bit for bit.
#[test]
fn a_restarted_tracking_denoiser_is_a_fresh_one() {
    let input: Vec<f64> = noise(8_000, 71).iter().map(|x| x * 0.1).collect();
    let mut fresh = tracking();
    let want = run(&mut fresh, &input, 500);
    let mut used = tracking();
    run(&mut used, &noise(6_000, 72), 500);
    used.restart();
    assert!(
        used.noise()
            .profile()
            .as_spectrum()
            .iter()
            .all(|&m| m == 0.0)
    );
    assert_eq!(run(&mut used, &input, 500), want);
}

/// A source of the wrong width is refused by name.
#[test]
fn a_source_of_the_wrong_width_is_refused() {
    let wrong = MinimumStatistics::<f64>::new(
        ColumnCount::new(7),
        SearchWindow::default(),
        Seconds::new(0.01),
    );
    let result = Denoiser::<f64, _, _>::new(ChannelCount::MONO, geometry(), wiener_rule(), wrong);
    assert!(matches!(
        result,
        Err(MaskError::Shape(GridError::Width { found: 7, .. }))
    ));
}

/// Under the log-spectral amplitude rule a sine over noise keeps its level and loses over half the noise (the rule leaves more residual than the Wiener gain by design),
/// against a profile and with a tracker: the output is closer to the sine than the input is.
#[test]
fn the_log_spectral_rule_keeps_a_sine_and_loses_the_noise() {
    let rate = SampleRate::new(48_000.0).unwrap();
    let hiss: Vec<f64> = noise(16_384, 77).iter().map(|x| x * 0.01).collect();
    let clean = sine(16_384, Hz::new(2_000.0), rate);
    let input: Vec<f64> = clean.iter().zip(&hiss).map(|(s, n)| s + n).collect();
    let rule = LogSpectralAmplitude::new(
        stft_geometry().bins(),
        Smoothing::new(0.9).unwrap(),
        SpectralFloor::new(0.0).unwrap(),
    );
    let out = run(&mut denoiser(rule, &profile_of(&hiss)), &input, 1_000);
    let want = delayed(&clean, WINDOW);
    let error = |got: &[f64]| {
        let d: Vec<f64> = got
            .iter()
            .zip(&want)
            .skip(4_096)
            .map(|(g, w)| g - w)
            .collect();
        rms(&d)
    };
    let before = error(&delayed(&input, WINDOW));
    assert!(
        error(&out) < before / 2.0,
        "{} against {before}",
        error(&out)
    );
}

/// A frame with a sample that is not finite is passed on and counted, once for each frame whose
/// window holds the sample: with a window of `WINDOW` and a hop of `HOP`, that is `WINDOW / HOP`
/// frames. A clean stream counts none; the count is cumulative, a reset keeps it, and a second
/// sample adds its frames.
#[test]
fn a_refused_frame_is_counted_once_for_each_window_that_holds_it() {
    let len = 8_192;
    let nan_at = 4_096;
    let mut d = denoiser(subtraction(1.0, 0.1), &silent());
    run(&mut d, &noise(len, 7), 500);
    assert_eq!(d.passed(), 0);

    let mut poisoned = noise(len, 7);
    poisoned[nan_at] = f64::NAN;
    run(&mut d, &poisoned, 500);
    assert_eq!(d.passed(), (WINDOW / HOP) as u64);
    d.reset();
    assert_eq!(d.passed(), (WINDOW / HOP) as u64);
    run(&mut d, &poisoned, 500);
    assert_eq!(d.passed(), 2 * (WINDOW / HOP) as u64);
}

/// The frames past `last + latency` that the output of `input` still sounds, and `0` for one that
/// ends on time; every frame after `tail` is exactly zero.
fn ring_out(out: &[f64], last: usize, latency: usize, tail: usize) -> usize {
    let end = last + latency;
    assert!(
        out[end + tail + 1..].iter().all(|&v| v == 0.0),
        "the output sounds past the tail"
    );
    out[end + 1..=end + tail]
        .iter()
        .rposition(|v| v.abs() > 1e-9)
        .map_or(0, |at| at + 1)
}

/// The tail is a window less one frame, and no less would do: an impulse through a gain that cuts
/// the upper half of the bins, whose response fills its frame, sounds past a tail a hop shorter for
/// some place of the impulse on the hop grid, and for every place is exactly silent after the tail.
#[test]
fn the_tail_covers_the_ring_out_and_a_hop_less_does_not() {
    let bins = stft_geometry().bins().get();
    let magnitudes: Vec<f64> = (0..bins)
        .map(|bin| if bin < bins / 2 { 0.0 } else { 1e3 })
        .collect();
    let profile = NoiseProfile::from_magnitudes(Spectrum::new(&magnitudes)).unwrap();
    let mut longest = 0;
    for offset in 0..HOP {
        let mut runner = denoiser(subtraction(1.0, 0.0), &profile);
        let tail = runner
            .tail(tutti_units::Db::new(-60.0))
            .samples()
            .unwrap()
            .get();
        assert_eq!(tail, WINDOW - 1);
        let last = 2_048 + offset;
        let mut input = vec![0.0; 8 * WINDOW];
        input[last] = 1.0;
        let latency = runner.latency().get().get();
        let out = run(&mut runner, &input, 700);
        longest = longest.max(ring_out(&out, last, latency, tail));
    }
    assert!(
        longest > WINDOW - 1 - HOP,
        "the longest ring-out is {longest}"
    );
}

/// A setting changed through `rule_mut` applies to a running stream: raising the floor to 1 makes
/// every gain 1, so from a window on the output is the input, one latency late.
#[test]
fn a_rule_changed_while_the_stream_runs_applies_from_the_next_frames() {
    let input = noise(16 * WINDOW, 21);
    let profile = profile_of(&noise(16 * WINDOW, 22));
    let mut running = denoiser(subtraction(20.0, 0.0), &profile);
    let (before, after) = input.split_at(8 * WINDOW);
    let first = run(&mut running, before, 700);
    assert!(
        rms(&first[2 * WINDOW..]) < 0.5 * rms(before),
        "the rule bites"
    );
    running
        .rule_mut()
        .set_floor(SpectralFloor::new(1.0).unwrap());
    let second = run(&mut running, after, 700);
    let want = delayed(&input, WINDOW);
    assert_all_within(&second, &want[8 * WINDOW..], 2 * WINDOW, 1e-9);
}
