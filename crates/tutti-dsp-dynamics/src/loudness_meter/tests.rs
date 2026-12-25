use tutti_buffers::SoundSystem;
use tutti_dsp_fixtures::sine;
use tutti_units::Hz;

use super::*;
use crate::testing::amplitude;
use crate::weights::{ChannelWeight, channel_weights};

const RATE: SampleRate = SampleRate::HZ_48000;

fn weights(of: &[ChannelWeight]) -> ChannelWeights {
    ChannelWeights::new(of.iter().copied()).unwrap()
}

fn meter<F: Float>(of: &[ChannelWeight]) -> LoudnessMeter<F> {
    LoudnessMeter::new(RATE, &weights(of)).unwrap()
}

/// `seconds` of a 997 Hz sine of `level` dBFS (the reference frequency of Annex 1), planar over
/// `channels` with the sine in channel `which` and silence in the others.
fn tone(seconds: f64, level: f64, channels: usize, which: &[usize]) -> Vec<f64> {
    let frames = (seconds * 48_000.0) as usize;
    let wave = sine(frames, Hz::new(997.0), RATE);
    let mut out = vec![0.0; channels * frames];
    for &c in which {
        for (o, &w) in out[c * frames..(c + 1) * frames].iter_mut().zip(&wave) {
            *o = amplitude(level) * w;
        }
    }
    out
}

fn feed<F: Float>(m: &mut LoudnessMeter<F>, planar: &[f64], channels: ChannelCount) {
    let narrow: Vec<F> = planar.iter().map(|&x| F::from_design(x)).collect();
    m.process(&Planes::new(&narrow, channels).unwrap()).unwrap();
}

/// Annex 1: "If a 0 dB FS, 1 kHz (997 Hz to be exact) sine wave is applied to the left, centre, or
/// right channel input, the indicated loudness will equal -3.01 LKFS." Measured here, momentary and
/// integrated, in both floats, for each of the three channels of a 5.0 set.
#[test]
fn a_full_scale_997_hz_sine_in_one_channel_reads_minus_3_01_lkfs() {
    use ChannelWeight::{Surround, Unity};
    let set = [Unity, Unity, Unity, Surround, Surround];
    for channel in [0, 1, 2] {
        let input = tone(5.0, 0.0, 5, &[channel]);
        let mut m64 = meter::<f64>(&set);
        feed(&mut m64, &input, ChannelCount::from_count(5));
        let mut m32 = meter::<f32>(&set);
        feed(&mut m32, &input, ChannelCount::from_count(5));
        for (what, got) in [
            ("momentary", m64.momentary()),
            ("integrated", m64.integrated()),
            ("f32 momentary", m32.momentary()),
            ("f32 integrated", m32.integrated()),
        ] {
            let got = got.unwrap().get();
            assert!(
                (got + 3.01).abs() < 0.002,
                "channel {channel} {what}: {got}"
            );
        }
    }
}

/// The weights of Table 3: a surround channel counts 1.41, so a full-scale sine in a surround
/// channel reads `-3.01 + 10 log10 1.41`, 1.49 dB louder than in a front one.
#[test]
fn a_surround_channel_counts_1_41() {
    use ChannelWeight::{Surround, Unity};
    let set = [Unity, Unity, Unity, Surround, Surround];
    let mut m = meter::<f64>(&set);
    feed(
        &mut m,
        &tone(5.0, 0.0, 5, &[3]),
        ChannelCount::from_count(5),
    );
    let got = m.momentary().unwrap().get();
    assert!(
        (got - (-3.01 + 10.0 * 1.41f64.log10())).abs() < 0.01,
        "{got}"
    );
}

/// The summed power of two channels: the same sine at -20 dBFS in both channels of a stereo pair
/// reads 3.01 LKFS more than in one, which is -20.0 LKFS (one channel reads -23.01 LKFS). The
/// loudness of `-23.0` the EBU names is that of a signal at -23 dBFS in both channels.
#[test]
fn the_powers_of_the_channels_add() {
    let both = [ChannelWeight::Unity, ChannelWeight::Unity];
    let stereo = tone(5.0, -20.0, 2, &[0, 1]);
    let mut m = meter::<f64>(&both);
    feed(&mut m, &stereo, ChannelCount::STEREO);
    let got = m.integrated().unwrap().get();
    assert!((got + 20.0).abs() < 0.01, "stereo -20 dBFS: {got}");

    let mut one = meter::<f64>(&both);
    feed(&mut one, &tone(5.0, -20.0, 2, &[0]), ChannelCount::STEREO);
    let got = one.integrated().unwrap().get();
    assert!((got + 23.01).abs() < 0.01, "one channel at -20 dBFS: {got}");

    let mut ebu = meter::<f64>(&both);
    feed(
        &mut ebu,
        &tone(5.0, -23.0, 2, &[0, 1]),
        ChannelCount::STEREO,
    );
    assert!((ebu.integrated().unwrap().get() + 23.0).abs() < 0.01);
}

/// The LFE counts for nothing, and a 5.1 from a sound system weighs its channels as Table 5 has them.
#[test]
fn the_lfe_adds_no_loudness() {
    let set = channel_weights(&SoundSystem::Surround51.into()).unwrap();
    let mut m = LoudnessMeter::<f64>::new(RATE, &set).unwrap();
    // FL FR FC LFE SL SR: the sine in the LFE.
    feed(
        &mut m,
        &tone(2.0, 0.0, 6, &[3]),
        ChannelCount::from_count(6),
    );
    assert_eq!(m.momentary().unwrap().get(), f64::NEG_INFINITY);
    assert_eq!(m.integrated(), None, "silence is under the absolute gate");
}

/// The windows fill: no momentary reading before 400 ms, none short-term before 3 s.
#[test]
fn the_windows_report_when_they_are_full() {
    let mut m = meter::<f64>(&[ChannelWeight::Unity]);
    let input = tone(5.0, -10.0, 1, &[0]);
    let hop = 4_800;
    feed(&mut m, &input[..4 * hop - 1], ChannelCount::MONO);
    assert_eq!(m.momentary(), None);
    feed(&mut m, &input[4 * hop - 1..4 * hop], ChannelCount::MONO);
    assert!(m.momentary().is_some());
    feed(&mut m, &input[4 * hop..30 * hop - 1], ChannelCount::MONO);
    assert_eq!(m.short_term(), None);
    feed(&mut m, &input[30 * hop - 1..30 * hop], ChannelCount::MONO);
    let (short, momentary) = (m.short_term().unwrap().get(), m.momentary().unwrap().get());
    assert!((short - momentary).abs() < 0.02, "{short} {momentary}");
}

/// The gating of Annex 1 (eq. 5 to 7) on a signal whose block powers are known: ten seconds of a
/// tone at `loud` dBFS, then ten seconds at `soft`. The blocks that straddle the change are in, with
/// their mixed power, as the equations say. The expected figure is the standard's equations applied
/// to the powers a sine of that amplitude has through the K-weighting of its tables.
fn gated(loud: f64, soft: f64) -> (f64, f64, usize) {
    let mut input = tone(10.0, loud, 1, &[0]);
    input.extend(tone(10.0, soft, 1, &[0]));
    let mut m = meter::<f64>(&[ChannelWeight::Unity]);
    feed(&mut m, &input, ChannelCount::MONO);

    let k = KWeighting::new(RATE).unwrap();
    let z = |level: f64| {
        let h = k.gain(Hz::new(997.0)).to_amplitude().get();
        0.5 * (amplitude(level) * h).powi(2)
    };
    let (zl, zs) = (z(loud), z(soft));
    // 100 hops of each: blocks 0..=96 are loud, 97..=99 straddle (3, 2 and 1 loud hops), then soft.
    let mut blocks: Vec<f64> = vec![zl; 97];
    blocks.extend([
        (3.0 * zl + zs) / 4.0,
        (2.0 * zl + 2.0 * zs) / 4.0,
        (zl + 3.0 * zs) / 4.0,
    ]);
    blocks.extend(vec![zs; 97]);
    let l = |p: f64| -0.691 + 10.0 * p.log10();
    let absolute: Vec<f64> = blocks.iter().copied().filter(|&p| l(p) > -70.0).collect();
    let gate = l(absolute.iter().sum::<f64>() / absolute.len() as f64) - 10.0;
    let kept: Vec<f64> = blocks
        .iter()
        .copied()
        .filter(|&p| l(p) > gate && l(p) > -70.0)
        .collect();
    let want = l(kept.iter().sum::<f64>() / kept.len() as f64);
    (m.integrated().unwrap().get(), want, kept.len())
}

/// Thirty dB down, the quiet blocks are under the relative gate and the integrated loudness is the
/// loud part's; eight dB down they are inside it and count.
#[test]
fn the_gate_leaves_out_the_part_ten_lu_under_and_keeps_the_rest() {
    let (got, want, kept) = gated(-20.0, -50.0);
    assert!(kept < 110, "the soft blocks are gated out: {kept}");
    assert!((got - want).abs() < 0.02, "{got} against {want}");
    assert!(
        (got - (-23.01)).abs() < 0.5,
        "it reads the loud part: {got}"
    );

    let (got, want, kept) = gated(-20.0, -28.0);
    assert_eq!(kept, 197, "every block is inside the gate");
    assert!((got - want).abs() < 0.02, "{got} against {want}");
    assert!(got < -23.01 - 0.5, "and pull the loudness down: {got}");
}

/// The relative gate is 10 LU under the loudness of the blocks over the absolute gate (eq. 6): a
/// soft half whose blocks lie 12.6 dB under the loud half (0.2 dB over the gate it makes) is kept,
/// and one 13.0 dB under (0.2 dB under it) is dropped. Gates of 9 LU or of 11 LU change one of the
/// two.
#[test]
fn the_relative_gate_is_ten_lu_under_the_gated_loudness() {
    let (got, want, kept) = gated(-20.0, -32.6);
    assert!(kept > 190, "12.6 dB under is inside the gate: {kept}");
    assert!((got - want).abs() < 0.02, "{got} against {want}");
    assert!(got < -23.01 - 1.0, "and pulls the loudness down: {got}");

    let (got, want, kept) = gated(-20.0, -33.0);
    assert!(kept < 110, "13.0 dB under is outside the gate: {kept}");
    assert!((got - want).abs() < 0.02, "{got} against {want}");
    assert!(
        (got - (-23.01)).abs() < 0.5,
        "it reads the loud part: {got}"
    );
}

/// The absolute gate is -70 LKFS (eq. 6): a tone that reads -69.8 LKFS has an integrated loudness,
/// one that reads -70.2 has none. A sine of `level` dBFS reads `level - 3.01` LKFS.
#[test]
fn the_absolute_gate_is_minus_70_lkfs() {
    let mut over = meter::<f64>(&[ChannelWeight::Unity]);
    feed(&mut over, &tone(10.0, -66.79, 1, &[0]), ChannelCount::MONO);
    let got = over
        .integrated()
        .expect("-69.8 LKFS is over the gate")
        .get();
    assert!((got + 69.8).abs() < 0.01, "{got}");

    let mut under = meter::<f64>(&[ChannelWeight::Unity]);
    feed(&mut under, &tone(10.0, -67.19, 1, &[0]), ChannelCount::MONO);
    assert!((under.momentary().unwrap().get() + 70.2).abs() < 0.01);
    assert_eq!(under.integrated(), None);
}

/// A signal under the absolute gate of -70 LKFS has no integrated loudness.
#[test]
fn a_signal_under_the_absolute_gate_has_no_integrated_loudness() {
    let mut m = meter::<f64>(&[ChannelWeight::Unity]);
    feed(&mut m, &tone(3.0, -80.0, 1, &[0]), ChannelCount::MONO);
    assert!(m.momentary().unwrap().get() < -70.0);
    assert_eq!(m.integrated(), None);
}

/// Any cut of the stream into blocks reads the same figures.
#[test]
fn the_reading_does_not_depend_on_how_the_stream_is_cut() {
    let input = tone(3.5, -14.0, 2, &[0, 1]);
    let planes = |from: usize, to: usize, frames: usize| -> Vec<f32> {
        (0..2)
            .flat_map(|c| {
                input[c * frames + from..c * frames + to]
                    .iter()
                    .map(|&x| x as f32)
            })
            .collect()
    };
    let frames = input.len() / 2;
    let reference = {
        let mut m = meter::<f32>(&[ChannelWeight::Unity; 2]);
        m.process(&Planes::new(&planes(0, frames, frames), ChannelCount::STEREO).unwrap())
            .unwrap();
        (m.momentary(), m.integrated())
    };
    for cut in [1usize, 7, 4_800, 5_000, 33_333] {
        let mut m = meter::<f32>(&[ChannelWeight::Unity; 2]);
        let mut start = 0;
        while start < frames {
            let end = (start + cut).min(frames);
            let block = planes(start, end, frames);
            m.process(&Planes::new(&block, ChannelCount::STEREO).unwrap())
                .unwrap();
            start = end;
        }
        assert_eq!((m.momentary(), m.integrated()), reference, "cut {cut}");
    }
}

/// A NaN or an infinity counts for nothing and is not kept: the loudness after them is the finite
/// signal's.
#[test]
fn a_non_finite_sample_does_not_latch() {
    let mut m = meter::<f32>(&[ChannelWeight::Unity]);
    let mut wave: Vec<f32> = tone(0.2, -20.0, 1, &[0])
        .iter()
        .map(|&x| x as f32)
        .collect();
    wave[100] = f32::NAN;
    wave[200] = f32::INFINITY;
    m.process(&Planes::mono(&wave)).unwrap();
    let after: Vec<f32> = tone(3.0, -20.0, 1, &[0])
        .iter()
        .map(|&x| x as f32)
        .collect();
    m.process(&Planes::mono(&after)).unwrap();
    let got = m.momentary().unwrap().get();
    assert!((got + 23.01).abs() < 0.02, "{got}");
}

/// Every gating block of a signal is counted, one a hop from 400 ms on, in a store of a fixed
/// size that a reset empties; a block of another width is refused before it is measured.
#[test]
fn every_block_is_counted_in_a_fixed_store_and_another_width_is_refused() {
    let mut m = meter::<f64>(&[ChannelWeight::Unity]);
    for _ in 0..4 {
        feed(&mut m, &tone(3.0, -20.0, 1, &[0]), ChannelCount::MONO);
    }
    // 12 s is 120 hops; the first block completes at the fourth.
    assert_eq!(m.blocks.total, 117);
    assert_eq!(m.blocks.counts.len(), BINS);
    assert!((m.integrated().unwrap().get() + 23.01).abs() < 0.05);
    m.reset();
    assert_eq!((m.blocks.total, m.integrated()), (0, None));
    assert_eq!(m.momentary(), None);

    let input = [0.0f64; 8];
    assert!(matches!(
        m.process(&Planes::new(&input, ChannelCount::STEREO).unwrap()),
        Err(BlockMismatch::Input { .. })
    ));
    assert_eq!(m.window.completed(), 0);
}

/// A meter after stretches of a 1000 Hz sine of `(seconds, dBFS per channel)`, the levels of
/// `channels` given per channel, as the test signals of EBU Tech 3341 are (table 1): the peak of
/// each channel is the level given.
fn ebu<const N: usize>(
    of: [ChannelWeight; N],
    stretches: &[(f64, [f64; N])],
) -> LoudnessMeter<f64> {
    let mut m = meter::<f64>(&of);
    let mut at = 0usize;
    for &(seconds, levels) in stretches {
        let frames = (seconds * 48_000.0).round() as usize;
        let mut planar = vec![0.0; N * frames];
        for (plane, level) in planar.chunks_exact_mut(frames).zip(levels) {
            for (n, x) in plane.iter_mut().enumerate() {
                *x = amplitude(level)
                    * (core::f64::consts::TAU * 1_000.0 * (at + n) as f64 / 48_000.0).sin();
            }
        }
        at += frames;
        feed(&mut m, &planar, ChannelCount::from_count(N as u16));
    }
    m
}

fn stereo(stretches: &[(f64, f64)]) -> LoudnessMeter<f64> {
    let both = [ChannelWeight::Unity, ChannelWeight::Unity];
    let stretches: Vec<(f64, [f64; 2])> = stretches.iter().map(|&(s, l)| (s, [l, l])).collect();
    ebu(both, &stretches)
}

/// EBU Tech 3341 V4, table 1, cases 1 and 2: a stereo sine at -23 and -33 dBFS per channel reads
/// M, S and I of -23.0 and -33.0, each within 0.1 LUFS.
#[test]
fn ebu_3341_cases_1_and_2_read_the_level() {
    for level in [-23.0, -33.0] {
        let m = stereo(&[(20.0, level)]);
        for (what, got) in [
            ("M", m.momentary()),
            ("S", m.short_term()),
            ("I", m.integrated()),
        ] {
            let got = got.unwrap().get();
            assert!((got - level).abs() <= 0.1, "{what} at {level}: {got}");
        }
    }
}

/// EBU Tech 3341 V4, table 1, cases 3 to 5: the gates leave out the quiet stretches, and I reads
/// -23.0 within 0.1 LUFS.
#[test]
fn ebu_3341_cases_3_to_5_are_gated_to_minus_23() {
    let cases: [&[(f64, f64)]; 3] = [
        &[(10.0, -36.0), (60.0, -23.0), (10.0, -36.0)],
        &[
            (10.0, -72.0),
            (10.0, -36.0),
            (60.0, -23.0),
            (10.0, -36.0),
            (10.0, -72.0),
        ],
        &[(20.0, -26.0), (20.1, -20.0), (20.0, -26.0)],
    ];
    for (case, stretches) in (3..).zip(cases) {
        let got = stereo(stretches).integrated().unwrap().get();
        assert!((got + 23.0).abs() <= 0.1, "case {case}: {got}");
    }
}

/// EBU Tech 3341 V4, table 1, case 6: a 5.0 sine at -28 dBFS in L and R, -24 in C and -30 in the
/// surrounds reads I = -23.0 within 0.1 LUFS.
#[test]
fn ebu_3341_case_6_weighs_the_channels() {
    use ChannelWeight::{Surround, Unity};
    let m = ebu(
        [Unity, Unity, Unity, Surround, Surround],
        &[(20.0, [-28.0, -28.0, -24.0, -30.0, -30.0])],
    );
    let got = m.integrated().unwrap().get();
    assert!((got + 23.0).abs() <= 0.1, "{got}");
}

/// The meter after a run of stereo tones of `(seconds, dBFS)`, in phase in both channels, as the
/// test signals of EBU Tech 3342 V4 (section 4, table 1) are built: a sine at `level` dBFS in both
/// channels reads `level` LKFS.
fn stereo_steps(steps: &[(f64, f64)]) -> LoudnessMeter<f64> {
    let both = [ChannelWeight::Unity, ChannelWeight::Unity];
    let mut m = meter::<f64>(&both);
    for &(seconds, level) in steps {
        feed(
            &mut m,
            &tone(seconds, level, 2, &[0, 1]),
            ChannelCount::STEREO,
        );
    }
    m
}

fn range_of(steps: &[(f64, f64)]) -> f64 {
    stereo_steps(steps).loudness_range().unwrap().get()
}

/// Tech 3342 V4, table 1, cases 1 to 3: two tones of 20 s, 10, 5 and 20 LU apart, read 10, 5 and 20
/// LU within the standard's 1 LU; a pair 7.3 LU apart shows the bin of 0.1 LU. The tones are 997 Hz in
/// place of 1000 Hz, which the K-weighting treats alike to 0.01 dB.
#[test]
fn two_tones_read_the_distance_between_them() {
    for (soft, loud, want) in [
        (-30.0, -20.0, 10.0),
        (-20.0, -15.0, 5.0),
        (-40.0, -20.0, 20.0),
        (-27.3, -20.0, 7.3),
    ] {
        let got = range_of(&[(20.0, loud), (20.0, soft)]);
        assert!((got - want).abs() < 0.11, "{soft} and {loud}: {got}");
        let got = range_of(&[(20.0, soft), (20.0, loud)]);
        assert!((got - want).abs() < 0.11, "{soft} then {loud}: {got}");
    }
}

/// Table 1, case 4: five tones of 20 s at -50, -35, -20, -35 and -50 dBFS read 15 LU. The -50 tones
/// are 26 LU under the power mean, outside the relative gate of -20 LU, so they do not widen it to
/// 30.
#[test]
fn the_relative_gate_leaves_out_the_tones_twenty_lu_under_the_mean() {
    let got = range_of(&[
        (20.0, -50.0),
        (20.0, -35.0),
        (20.0, -20.0),
        (20.0, -35.0),
        (20.0, -50.0),
    ]);
    assert!((got - 15.0).abs() < 0.5, "{got}");
}

/// The relative gate is 20 LU under the mean, not 10: two tones 15 LU apart are both inside the
/// first, and the second would drop the soft one and read 0.
#[test]
fn the_relative_gate_is_twenty_lu() {
    let got = range_of(&[(20.0, -20.0), (20.0, -35.0)]);
    assert!((got - 15.0).abs() < 0.5, "{got}");
}

/// The absolute gate is -70 LUFS: a tone at -68 and one at -78 would read 10 LU without it; with it
/// only the loud tone and the part of the change over -70 count, a spread of about 2 LU.
#[test]
fn the_absolute_gate_leaves_out_what_is_under_minus_70_lufs() {
    let got = range_of(&[(30.0, -68.0), (30.0, -78.0)]);
    assert!(got < 3.0, "{got}");
    // Under the gate throughout there is no range.
    assert_eq!(stereo_steps(&[(30.0, -75.0)]).loudness_range(), None);
}

/// The 95th percentile keeps a short loud event out of the range, as section 3 of the standard
/// says of a gunshot: a 0.5 s burst 20 dB over a 100 s bed touches 3.5 s of the 3 s windows, 3.6% of
/// them, under the 5% the percentile leaves out. A 3 s burst touches 6 s, 6%, and widens the range
/// to the burst's level.
#[test]
fn a_short_loud_event_does_not_widen_the_range() {
    let short = range_of(&[(50.0, -40.0), (0.5, -20.0), (50.0, -40.0)]);
    assert!(short < 0.5, "{short}");
    let long = range_of(&[(50.0, -40.0), (3.0, -20.0), (50.0, -40.0)]);
    assert!(long > 5.0, "{long}");
}

/// The 10th percentile keeps a short quiet ending out of the range: 100 s at -30 dBFS followed by 2 s
/// at -42 touches 5 s of windows, 4.5% of them, under the 10% the percentile leaves out. A 14 s ending
/// touches 17 s, 15%, and the range reaches its level.
#[test]
fn a_short_quiet_ending_does_not_widen_the_range() {
    let short = range_of(&[(100.0, -30.0), (2.0, -42.0)]);
    assert!(short < 1.0, "{short}");
    let long = range_of(&[(100.0, -30.0), (14.0, -42.0)]);
    assert!(long > 8.0, "{long}");
}

/// The range is a count of bins: the store does not grow with the signal, and a reset empties it.
#[test]
fn the_range_store_has_a_fixed_size_and_reset_empties_it() {
    let mut m = stereo_steps(&[(20.0, -20.0), (20.0, -30.0)]);
    assert_eq!(m.range.counts.len(), BINS);
    assert!(m.loudness_range().is_some());
    m.reset();
    assert_eq!(m.range.counts.len(), BINS);
    assert_eq!(m.loudness_range(), None);
}

/// Nothing is measured before the first 3 s window is full.
#[test]
fn there_is_no_range_before_the_first_window() {
    assert_eq!(stereo_steps(&[(2.9, -20.0)]).loudness_range(), None);
}

/// Any cut of the stream reads the same range.
#[test]
fn the_range_does_not_depend_on_how_the_stream_is_cut() {
    let mut input = tone(8.0, -20.0, 1, &[0]);
    input.extend(tone(8.0, -32.0, 1, &[0]));
    let whole = {
        let mut m = meter::<f64>(&[ChannelWeight::Unity]);
        feed(&mut m, &input, ChannelCount::MONO);
        m.loudness_range()
    };
    let mut m = meter::<f64>(&[ChannelWeight::Unity]);
    for part in input.chunks(777) {
        feed(&mut m, part, ChannelCount::MONO);
    }
    assert_eq!(m.loudness_range(), whole);
}

/// Finite input, however loud, leaves every reading finite, and the windows read the next signal's
/// figure. A quarter of an hour near the top of `f64` overflow the integrated sum of squares when the input
/// is not limited; 4 kHz keeps them short.
#[test]
fn a_loud_finite_input_does_not_latch_an_infinity() {
    let rate = SampleRate::new(4_000.0).unwrap();
    let mut m = LoudnessMeter::<f64>::new(rate, &weights(&[ChannelWeight::Unity])).unwrap();
    let loud: Vec<f64> = (0..4_000)
        .map(|i| 3e152 * (f64::from(i) * 0.7).sin())
        .collect();
    for _ in 0..900 {
        m.process(&Planes::mono(&loud)).unwrap();
    }
    let integrated = m.integrated().expect("blocks passed the gate").get();
    assert!(integrated.is_finite(), "{integrated}");
    let quiet = vec![0.0; 16_000];
    m.process(&Planes::mono(&quiet)).unwrap();
    assert!(m.momentary().unwrap().get() < -70.0);
}

/// An `f32` sample near the top of its range reads loud, not as silence: its K-weighted value would
/// overflow unlimited. It reads as `2^100`, about 600 dB over full scale.
#[test]
fn a_sample_near_f32_max_reads_loud() {
    let mut m = meter::<f32>(&[ChannelWeight::Unity]);
    let loud: Vec<f32> = tone(0.5, 0.0, 1, &[0])
        .iter()
        .map(|&x| (x * 3e38) as f32)
        .collect();
    m.process(&Planes::mono(&loud)).unwrap();
    let got = m.momentary().unwrap().get();
    assert!((590.0..610.0).contains(&got), "{got}");
}
