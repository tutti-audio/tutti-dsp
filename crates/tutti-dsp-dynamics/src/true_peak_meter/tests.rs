use core::f64::consts::{FRAC_PI_2, FRAC_PI_4};

use tutti_dsp_fixtures::sine;
use tutti_units::{Hz, SampleRate};

use super::*;
use tutti_buffers::ChannelIndex;

fn read(input: &[f64]) -> f64 {
    let mut meter = TruePeakMeter::<f64>::new(ChannelCount::MONO);
    meter.process(&Planes::mono(input)).unwrap();
    meter.peak().get()
}

/// A tone at a quarter of the sample rate with `phase` radians of offset, at full-scale peak.
fn quarter(phase: f64) -> Vec<f64> {
    (0..4_800)
        .map(|n| (FRAC_PI_2 * n as f64 + phase).sin())
        .collect()
}

/// The magnitude of the standard's 48 taps (tap `4k + p` is row `k` of phase `p`) at `g` cycles per
/// sample of the 4x rate, written from the table and not from the meter, over the interpolator's
/// gain of 4.
fn filter_magnitude(g: f64) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for (p, phase) in PHASES.iter().enumerate() {
        for (k, tap) in phase.iter().enumerate() {
            let w = core::f64::consts::TAU * g * (4 * k + p) as f64;
            re += tap * w.cos();
            im -= tap * w.sin();
        }
    }
    re.hypot(im) / 4.0
}

/// The filter's gain, in dB, at `f` times the input rate.
fn filter_gain(f: f64) -> f64 {
    20.0 * filter_magnitude(f / 4.0).log10()
}

/// The largest the 4x output of a tone at `f` times the input rate can read, in dB: the zero-stuffed
/// tone has images at `(f + m) / 4` of the 4x rate for `m = 0..4`, the filter lets each through at its
/// own gain, and the peak is at most the sum of the amplitudes.
fn reading_bound(f: f64) -> f64 {
    20.0 * (0..4)
        .map(|m| filter_magnitude((f + f64::from(m)) / 4.0))
        .sum::<f64>()
        .log10()
}

/// The 12 taps of a phase and its mirror: the full filter is symmetric, so phase 3 is phase 0
/// reversed and phase 2 is phase 1 reversed (Annex 2's table), and each phase has about unit DC gain.
#[test]
fn the_tables_are_the_standards_symmetric_filter() {
    for (a, b) in [(0, 3), (1, 2)] {
        let reversed: Vec<f64> = PHASES[b].iter().rev().copied().collect();
        assert_eq!(PHASES[a].to_vec(), reversed);
    }
    for phase in PHASES {
        let sum: f64 = phase.iter().sum();
        assert!((sum - 1.0).abs() < 0.03, "{sum}");
    }
    // The centre of the filter: the strongest taps are the two in the middle of the 48.
    assert_eq!(PHASES[0][6], 0.972_167_968_75);
    assert_eq!(PHASES[3][5], 0.972_167_968_75);
}

/// The inter-sample-peak test of Annex 2, Attachment 1: "a 3 dB under-read for an unfortunately-phased
/// tone at a quarter of the sampling frequency". A full-scale tone whose samples are all `sin 45 deg`
/// reads -3.01 dBFS on a sample meter and 0 dB TP here.
#[test]
fn the_quarter_rate_tone_with_samples_at_45_degrees_reads_zero_dbtp() {
    let tone = quarter(FRAC_PI_4);
    let sample_peak = tone.iter().fold(0.0f64, |p, &x| p.max(x.abs()));
    let sample_db = 20.0 * sample_peak.log10();
    assert!((sample_db + 3.01).abs() < 1e-3, "{sample_db}");
    // The standard's filter is not flat (+0.1 dB at this tone) and the peak falls half a step of
    // the 4x grid from a sample (11 degrees, 0.02 dB): the reading is the filter's gain less that.
    let true_peak = read(&tone);
    let gain = filter_gain(0.25);
    assert!(
        true_peak <= gain + 0.05 && true_peak >= gain - 0.17,
        "{true_peak} dB TP, filter {gain}"
    );
    assert!(
        true_peak.abs() < 0.1,
        "{true_peak} dB TP, against -3.01 dBFS for the samples"
    );
}

/// At any phase the meter reads no more than the sum of the amplitudes of the tone and its images
/// through the standard's filter (its stopband is shallow: 48 taps), and no less than the standard's
/// bound for four times oversampling under the tone's gain, `20 log10 cos(pi f / n)`: 0.17 dB for the
/// quarter-rate tone.
#[test]
fn a_quarter_rate_tone_reads_within_the_standards_under_read_at_every_phase() {
    let gain = filter_gain(0.25);
    for step in 0..64 {
        let phase = FRAC_PI_2 * f64::from(step) / 64.0;
        let got = read(&quarter(phase));
        assert!(got <= reading_bound(0.25), "phase {phase}: {got} dB TP");
        assert!(got >= gain - 0.17 - 1e-3, "phase {phase}: {got} dB TP");
    }
}

/// A tone near half the sample rate at its worst phase reads under by what the standard's table gives
/// for four times oversampling: 0.554 dB at 0.45 of the rate (and 0.688 at 0.5), within the filter's
/// ripple of 0.1 dB.
#[test]
fn the_under_read_at_the_standards_table_values_for_the_worst_phase() {
    let rate = SampleRate::HZ_48000;
    let mut worst = 0.0f64;
    for step in 0..128 {
        let phase = core::f64::consts::TAU * f64::from(step) / 128.0;
        let tone: Vec<f64> = sine(9_600, Hz::new(0.45 * 48_000.0), rate)
            .iter()
            .enumerate()
            .map(|(n, _)| (core::f64::consts::TAU * 0.45 * n as f64 + phase).sin())
            .collect();
        worst = worst.min(read(&tone));
    }
    assert!(worst > -0.554 - 0.1, "{worst}");
    assert!(
        worst < -0.1,
        "the meter is a meter of four times, not of infinity: {worst}"
    );
}

/// The meter holds the largest peak over the blocks and channels, and the cut of the stream into
/// blocks does not change the reading.
#[test]
fn the_reading_is_the_largest_peak_and_does_not_depend_on_the_cut() {
    let tone = quarter(0.3);
    let mut loud = tone.clone();
    for (n, x) in loud.iter_mut().enumerate().skip(2_000).take(50) {
        *x *= 1.0 + (n % 7) as f64 * 0.1;
    }
    let want = read(&loud);
    for cut in [1usize, 7, 64, 1_000] {
        let mut meter = TruePeakMeter::<f64>::new(ChannelCount::MONO);
        for block in loud.chunks(cut) {
            meter.process(&Planes::mono(block)).unwrap();
        }
        assert_eq!(meter.peak().get(), want, "cut {cut}");
    }
    // Two channels: the louder one is the reading.
    let both: Vec<f64> = tone
        .iter()
        .map(|&x| 0.25 * x)
        .chain(loud.iter().copied())
        .collect();
    let mut meter = TruePeakMeter::<f64>::new(ChannelCount::STEREO);
    meter
        .process(&Planes::new(&both, ChannelCount::STEREO).unwrap())
        .unwrap();
    assert_eq!(meter.peak().get(), want);
}

/// An infinity in the input makes the peak the largest amplitude an `f64` has, `20 log10 f64::MAX`
/// (6165 dB TP) as an `Amplitude` is clamped to it, and it stays so until the reset: the meter holds
/// the largest value seen. The frames after it do not bring it back.
#[test]
fn an_infinite_sample_holds_the_peak_infinite_until_reset() {
    for bad in [f32::INFINITY, f32::NEG_INFINITY] {
        let mut meter = TruePeakMeter::<f32>::new(ChannelCount::MONO);
        let mut input = [0.5f32; 64];
        input[10] = bad;
        meter.process(&Planes::mono(&input)).unwrap();
        let largest = 20.0 * f64::MAX.log10();
        assert!((largest - 6165.1).abs() < 0.1);
        assert_eq!(meter.peak().get(), largest, "{bad}");
        meter.process(&Planes::mono(&[0.5; 64])).unwrap();
        assert_eq!(meter.peak().get(), largest, "{bad}");
        meter.reset();
        meter.process(&Planes::mono(&[0.5; 64])).unwrap();
        assert!(meter.peak().get() < 0.0, "{bad}");
    }
}

/// Silence reads `-inf`; a reset forgets; a NaN is not a peak and the filter has no recursion to
/// latch it; a block of another width is refused.
#[test]
fn silence_reset_nan_and_width() {
    let mut meter = TruePeakMeter::<f32>::new(ChannelCount::MONO);
    assert_eq!(meter.peak().get(), f64::NEG_INFINITY);
    let mut input = [0.5f32; 64];
    input[10] = f32::NAN;
    meter.process(&Planes::mono(&input)).unwrap();
    assert!(meter.peak().get().is_finite() && meter.peak().get() > -8.0);
    meter.reset();
    assert_eq!(meter.peak().get(), f64::NEG_INFINITY);
    let half: Vec<f32> = quarter(FRAC_PI_4).iter().map(|&x| 0.5 * x as f32).collect();
    meter.process(&Planes::mono(&half)).unwrap();
    assert!(
        (meter.peak().get() + 6.02).abs() < 0.1,
        "{}",
        meter.peak().get()
    );
    let stereo = [0.0f32; 8];
    assert!(matches!(
        meter.process(&Planes::new(&stereo, ChannelCount::STEREO).unwrap()),
        Err(BlockMismatch::Input { .. })
    ));
}

/// EBU Tech 3341 V4, table 1, cases 15 to 19: a stereo sine at a sixth, a quarter or an eighth of
/// the rate, its samples off its peaks, with 10 ms fades, reads its own amplitude as the maximum
/// true peak, within +0.2 and -0.4 dB, on each channel. The right channel is silenced in a second
/// run: the left's reading is its own.
#[test]
fn ebu_3341_cases_15_to_19_read_the_amplitude_on_each_channel() {
    let cases = [
        (15, 4.0, 0.0, 0.50, -6.0),
        (16, 4.0, 45.0, 0.50, -6.0),
        (17, 6.0, 60.0, 0.50, -6.0),
        (18, 8.0, 67.5, 0.50, -6.0),
        (19, 4.0, 45.0, 1.41, 3.0),
    ];
    for (case, period, phase, amplitude, want) in cases {
        let frames = 9_600;
        let tone: Vec<f64> = (0..frames)
            .map(|n| {
                let fade = (n.min(frames - 1 - n) as f64 / 480.0).min(1.0);
                let angle = core::f64::consts::TAU * n as f64 / period;
                fade * amplitude * (angle + f64::to_radians(phase)).sin()
            })
            .collect();
        for right_sounds in [true, false] {
            let mut planar = tone.clone();
            planar.extend(tone.iter().map(|&x| if right_sounds { x } else { 0.0 }));
            let mut meter = TruePeakMeter::<f64>::new(ChannelCount::STEREO);
            meter
                .process(&Planes::new(&planar, ChannelCount::STEREO).unwrap())
                .unwrap();
            let [left, right] = [0, 1].map(|c| {
                meter
                    .channel_peak(ChannelCount::STEREO.index(c).unwrap())
                    .unwrap()
                    .get()
            });
            let within = |got: f64| got <= want + 0.2 && got >= want - 0.4;
            assert!(within(left), "case {case}, left: {left}");
            if right_sounds {
                assert!(within(right), "case {case}, right: {right}");
            } else {
                assert_eq!(right, f64::NEG_INFINITY, "case {case}");
            }
            assert_eq!(meter.peak().get(), left.max(right), "case {case}");
            assert_eq!(meter.channel_peak(ChannelIndex::new(2).unwrap()), None);
        }
    }
}
