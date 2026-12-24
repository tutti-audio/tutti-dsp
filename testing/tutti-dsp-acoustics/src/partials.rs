//! The partials of a note: their frequencies, their levels over time and the stiffness their
//! frequencies show.

use tutti_dsp_analysis::parabolic_peak;
use tutti_dsp_stft::{HopSize, StftGeometry, WindowLength, analyze};
use tutti_dsp_window::CosineWindow;
use tutti_units::{Db, Hz, SampleRate, Samples, Seconds};

use crate::fit::{DecayFit, line, two_lines};

/// The shortest window of the levels, in frames.
const SHORTEST: usize = 4_096;

/// The periods of the fundamental the window of the levels covers at least: partials then lie
/// eight bins apart, and a Hann window's main lobe is four.
const PERIODS: f64 = 8.0;

/// The longest window the frequencies are read in, in frames.
const LONGEST: usize = 1 << 17;

/// A partial's level is fitted until it is this far under its largest, in dB.
const RANGE: f64 = 60.0;

/// ... or until it is under this far above the spectrum between the partials, in dB.
const ABOVE_FLOOR: f64 = 6.0;

/// A partial this far under the strongest is not there, in dB.
const ABSENT: f64 = 70.0;

/// A struck or plucked partial is at its largest within this of the onset, in seconds; what is
/// louder later (a damper, a noise in the room) is not where its decay starts.
const ARRIVED: f64 = 1.0;

/// Nor is one whose largest level is under this far above the spectrum between the partials, in
/// dB: the largest of noise is some 10 dB over its lower quartile.
const CLEAR: f64 = 15.0;

/// A partial's level at one time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    /// Seconds from the signal's start to the middle of the window.
    pub time: f64,
    /// The amplitude of the sinusoid in dB: 0 dB is an amplitude of 1.
    pub db: f64,
}

/// One partial of a note.
#[derive(Clone, Debug, PartialEq)]
pub struct Partial {
    /// The harmonic number it was found at, from 1.
    pub number: usize,
    /// Its frequency over the first second.
    pub frequency: Hz,
    /// The level of its decay fit at the middle of its largest window, where the fit starts.
    pub start_level: Db,
    /// Its decay from its largest level to where it is lost.
    pub decay: DecayFit,
    /// Its level in every window of the signal, from the first.
    pub levels: Vec<Level>,
    /// The levels the decay was fitted to: from the largest to the last before the partial is
    /// 60 dB under it or lost in the spectrum between the partials.
    pub fitted: std::ops::Range<usize>,
}

impl Partial {
    /// The time to fall 60 dB read as H.-M. Lehtonen et al. read it (JASA 122, 2007, section
    /// III): one straight line fitted by least squares to the first `span` seconds of the level,
    /// taken here from its largest. The whole span is fitted, through the nulls of a beat too: a
    /// level that falls under a null comes back, so the partial's end is not looked for, and one
    /// that reaches a recording's noise within `span` reads as longer than it is.
    /// `None` for a level that does not fall or has under two windows in the span.
    #[must_use]
    pub fn t60_over(&self, span: Seconds) -> Option<Seconds> {
        let end = self.levels.partition_point(|l| l.time <= span.get());
        let fit = line(self.levels.get(self.fitted.start..end)?)?;
        (fit.rate > 0.0).then(|| Seconds::new(60.0 / fit.rate))
    }

    /// The level of its largest window, in dB.
    #[must_use]
    pub fn peak_level(&self) -> Db {
        Db::new(
            self.levels
                .iter()
                .fold(f64::NEG_INFINITY, |m, l| m.max(l.db)),
        )
    }
}

/// The magnitudes of the frames of `signal`, in dB of the amplitude of a sinusoid.
struct Spectra {
    frames: Vec<Vec<f64>>,
    geometry: StftGeometry,
}

impl Spectra {
    fn new(signal: &[f64], rate: SampleRate, length: usize, hop: usize) -> Option<Self> {
        let geometry = StftGeometry::new(
            rate,
            WindowLength::new(Samples::new(length))?,
            HopSize::new(Samples::new(hop))?,
        )
        .with_window(CosineWindow::HANN);
        let gain = geometry.magnitude_gain();
        let grid = analyze(geometry, signal);
        let frames = grid
            .rows()
            .map(|row| {
                row.as_slice()
                    .iter()
                    .map(|bin| 20.0 * (2.0 * bin.norm() / gain).max(1e-15).log10())
                    .collect()
            })
            .collect();
        Some(Self { frames, geometry })
    }

    fn bin(&self, frequency: f64) -> f64 {
        self.geometry.bin_of(Hz::new(frequency))
    }
}

/// The largest local maximum of `db` from bin `low` to bin `high`: its fractional bin and level.
fn peak_between(db: &[f64], low: f64, high: f64) -> Option<(f64, f64)> {
    let low = (low.ceil().max(1.0)) as usize;
    let high = (high.floor() as usize).min(db.len().checked_sub(2)?);
    let k = (low..=high)
        .filter(|&k| db[k] >= db[k - 1] && db[k] >= db[k + 1])
        .max_by(|&a, &b| db[a].total_cmp(&db[b]))?;
    let vertex = parabolic_peak(db[k - 1], db[k], db[k + 1]);
    Some((k as f64 + vertex.offset, vertex.value))
}

/// The level of the sinusoid near bin `at` of `db`: the parabola's vertex at the largest of the
/// three bins around it.
fn level_at(db: &[f64], at: f64) -> f64 {
    let middle = (at.round() as usize).clamp(2, db.len() - 3);
    let k = (middle - 1..=middle + 1)
        .max_by(|&a, &b| db[a].total_cmp(&db[b]))
        .unwrap_or(middle);
    parabolic_peak(db[k - 1], db[k], db[k + 1]).value
}

/// The spectrum between the partials around bin `at`: the lower quartile of the bins within
/// `half` of it.
fn floor_at(db: &[f64], at: f64, half: f64) -> f64 {
    let low = ((at - half).max(0.0)) as usize;
    let high = (((at + half) as usize) + 1).min(db.len());
    let mut near: Vec<f64> = db[low.min(high)..high].to_vec();
    near.sort_by(f64::total_cmp);
    near.get(near.len() / 4)
        .copied()
        .unwrap_or(f64::NEG_INFINITY)
}

/// The first `count` partials of the note at about `f0` in `signal`, which begins at its onset.
///
/// The frequencies are read in the power spectrum of the first second, by a parabola through the
/// dB of a peak and its neighbours (Smith, *SASP*, "Sinusoidal Peak Interpolation"). Partial `n`
/// is looked for within `0.45 f0` of `n` times the ratio the partial before it was found at, so
/// that a stiff string's stretched partials are followed. The levels are read in Hann windows of
/// at least eight periods, a new one every eighth of a window. A partial over Nyquist, 70 dB
/// under the strongest found before it, or never 15 dB above the spectrum between the partials,
/// is left out, as is one with under two levels to fit; so a partial's `number` is not its place
/// in the list.
///
/// A signal shorter than one window has no partials.
#[must_use]
pub fn partials(signal: &[f64], rate: SampleRate, f0: Hz, count: usize) -> Vec<Partial> {
    let f0 = f0.get();
    if f0 <= 0.0 || f0.is_nan() {
        return Vec::new();
    }
    let length = ((PERIODS * rate.get() / f0) as usize)
        .max(SHORTEST)
        .next_power_of_two();
    let hop = length / 8;
    if signal.len() < length {
        return Vec::new();
    }
    let Some(spectra) = Spectra::new(signal, rate, length, hop) else {
        return Vec::new();
    };

    // The long window of the frequencies: the first second, as far as the signal goes.
    let mut long = ((rate.get() as usize).next_power_of_two()).min(LONGEST);
    while long > signal.len() {
        long /= 2;
    }
    let Some(steady) = Spectra::new(&signal[..long], rate, long, long) else {
        return Vec::new();
    };
    let steady_db = &steady.frames[0];

    let mut out = Vec::new();
    let mut ratio = f0;
    let mut strongest = f64::NEG_INFINITY;
    for number in 1..=count {
        let guess = number as f64 * ratio;
        if guess + 0.45 * f0 >= 0.5 * rate.get() {
            break;
        }
        let Some((bin, level)) = peak_between(
            steady_db,
            steady.bin(guess - 0.45 * f0),
            steady.bin(guess + 0.45 * f0),
        ) else {
            continue;
        };
        if level < strongest - ABSENT {
            continue;
        }
        strongest = strongest.max(level);
        let frequency = steady.geometry.frequency_of(bin).get();
        ratio = frequency / number as f64;

        let at = spectra.bin(frequency);
        let half = spectra.bin(0.5 * f0);
        let levels: Vec<Level> = spectra
            .frames
            .iter()
            .enumerate()
            .map(|(i, db)| Level {
                time: (i * hop + length / 2) as f64 / rate.get(),
                db: level_at(db, at),
            })
            .collect();
        let early = levels.partition_point(|l| l.time <= ARRIVED);
        let Some(top) = (0..early).max_by(|&a, &b| levels[a].db.total_cmp(&levels[b].db)) else {
            continue;
        };
        let lost = |i: usize| {
            levels[i].db < levels[top].db - RANGE
                || levels[i].db < floor_at(&spectra.frames[i], at, half) + ABOVE_FLOOR
        };
        if levels[top].db < floor_at(&spectra.frames[top], at, half) + CLEAR {
            continue;
        }
        let end = (top + 1..levels.len())
            .find(|&i| lost(i))
            .unwrap_or(levels.len());
        let Some(decay) = two_lines(&levels[top..end]) else {
            continue;
        };
        out.push(Partial {
            number,
            frequency: Hz::new(frequency),
            start_level: Db::new(decay.start - decay.early * levels[top].time),
            decay,
            levels,
            fitted: top..end,
        });
    }
    out
}

/// The stiffness a note's partials show.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inharmonicity {
    /// `B` of `f_n = n f0 sqrt(1 + B n^2)`.
    pub b: f64,
    /// `f0` of it: the pitch the string would have with no stiffness.
    pub f0: Hz,
}

/// The least-squares fit of `f_n = n f0 sqrt(1 + B n^2)` (H. Fletcher, "Normal vibration
/// frequencies of a stiff piano string", JASA 36, 1964) to the frequencies of `partials`, by
/// their `number`: the line `(f_n / n)^2 = f0^2 + f0^2 B n^2` in `n^2`. `None` for fewer than two
/// partials.
#[must_use]
pub fn inharmonicity(partials: &[Partial]) -> Option<Inharmonicity> {
    if partials.len() < 2 {
        return None;
    }
    let points: Vec<Level> = partials
        .iter()
        .map(|p| {
            let n = p.number as f64;
            Level {
                time: n * n,
                db: (p.frequency.get() / n).powi(2),
            }
        })
        .collect();
    let fit = line(&points)?;
    (fit.start > 0.0).then(|| Inharmonicity {
        b: -fit.rate / fit.start,
        f0: Hz::new(fit.start.sqrt()),
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;

    const FS: f64 = 48_000.0;

    /// Partial `n` of a note of pitch `f0` and stiffness `b`, at `1 / n` of full scale, falling
    /// `rate(n)` dB/s.
    fn note(f0: f64, b: f64, count: usize, seconds: f64, rate: impl Fn(usize) -> f64) -> Vec<f64> {
        (0..(seconds * FS) as usize)
            .map(|i| {
                let t = i as f64 / FS;
                (1..=count)
                    .map(|n| {
                        let m = n as f64;
                        let f = m * f0 * (1.0 + b * m * m).sqrt();
                        (-rate(n) * t / 20.0 * 10f64.ln()).exp() / m * (TAU * f * t).sin()
                    })
                    .sum()
            })
            .collect()
    }

    /// White noise in -1..1, sample `i` of it (Steele, Lea and Flood, SplitMix64).
    fn noise(i: u64) -> f64 {
        let mut z = i.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    fn found(signal: &[f64], f0: f64, count: usize) -> Vec<Partial> {
        partials(signal, SampleRate::HZ_48000, Hz::new(f0), count)
    }

    #[test]
    fn the_frequencies_levels_and_rates_of_decaying_sines_are_found() {
        let (f0, b) = (110.0, 4e-4);
        let rate = |n: usize| 6.0 + 2.0 * n as f64;
        let got = found(&note(f0, b, 12, 3.0, rate), f0, 12);
        assert_eq!(got.len(), 12);
        for p in &got {
            let n = p.number as f64;
            let f = n * f0 * (1.0 + b * n * n).sqrt();
            assert!(
                (p.frequency.get() - f).abs() < 0.2,
                "{n}: {:?}",
                p.frequency
            );
            // At the middle of the first window of 4096 frames, the largest.
            let level = -20.0 * n.log10() - rate(p.number) * 2_048.0 / FS;
            assert!(
                (p.start_level.get() - level).abs() < 1.0,
                "{n}: {:?} {level}",
                p.start_level
            );
            assert!(
                (p.decay.early - rate(p.number)).abs() < 0.3 && p.decay.late.is_none(),
                "{n}: {:?}",
                p.decay
            );
            let t60 = p.t60_over(Seconds::new(2.0)).unwrap().get();
            assert!(
                (t60 * rate(p.number) / 60.0 - 1.0).abs() < 0.05,
                "{n}: {t60}"
            );
        }
    }

    /// One sine that falls 40 dB/s for 0.8 s and 5 dB/s after it.
    #[test]
    fn a_two_stage_decay_is_found_with_its_knee() {
        let signal: Vec<f64> = (0..(4.0 * FS) as usize)
            .map(|i| {
                let t = i as f64 / FS;
                let db = -40.0 * t.min(0.8) - 5.0 * (t - 0.8).max(0.0);
                10f64.powf(db / 20.0) * (TAU * 440.0 * t).sin()
            })
            .collect();
        let got = &found(&signal, 440.0, 1)[0];
        assert!((got.decay.early - 40.0).abs() < 2.0, "{:?}", got.decay);
        assert!(
            (got.decay.late.unwrap() - 5.0).abs() < 0.5,
            "{:?}",
            got.decay
        );
        assert!(
            (got.decay.knee.unwrap().get() - 0.8).abs() < 0.08,
            "{:?}",
            got.decay
        );
    }

    /// Two sines 0.2 Hz apart that each fall 10 dB/s, a T60 of 6 s, beat to a null at 2.5 s that
    /// is over 60 dB under the start. Over the whole beat period of 5 s the beat is as much down as
    /// up about its middle, so the line through it falls as the sines do.
    #[test]
    fn a_beats_null_is_not_the_partials_end() {
        let signal: Vec<f64> = (0..(5.5 * FS) as usize)
            .map(|i| {
                let t = i as f64 / FS;
                let each = 0.5 * 10f64.powf(-10.0 * t / 20.0);
                each * ((TAU * 440.0 * t).sin() + (TAU * 440.2 * t).sin())
            })
            .collect();
        let got = &found(&signal, 440.0, 1)[0];
        let t60 = got.t60_over(Seconds::new(5.0)).unwrap().get();
        assert!((t60 / 6.0 - 1.0).abs() < 0.03, "{t60}");
    }

    /// The fit ends where the partial is 60 dB down: a floor after it does not flatten the rate.
    #[test]
    fn a_floor_under_a_partial_is_not_fitted() {
        let mut state = 1u64;
        let signal: Vec<f64> = note(440.0, 0.0, 1, 3.0, |_| 60.0)
            .into_iter()
            .map(|x| {
                // A linear congruential generator (Knuth, MMIX).
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                x + 1e-1 * ((state >> 11) as f64 / (1u64 << 52) as f64 - 1.0)
            })
            .collect();
        let got = &found(&signal, 440.0, 1)[0];
        assert!((got.decay.early - 60.0).abs() < 3.0, "{:?}", got.decay);
        assert_eq!(got.decay.late, None, "{:?}", got.decay);
    }

    #[test]
    fn a_missing_partial_is_left_out_and_the_others_keep_their_numbers() {
        let signal: Vec<f64> = (0..48_000)
            .map(|i| {
                let t = f64::from(i) / FS;
                [1.0, 2.0, 4.0]
                    .iter()
                    .map(|m| (TAU * m * 220.0 * t).sin() / m)
                    .sum()
            })
            .collect();
        let numbers: Vec<usize> = found(&signal, 220.0, 4).iter().map(|p| p.number).collect();
        assert_eq!(numbers, [1, 2, 4]);
    }

    /// A sine that starts half a second in, over noise: its start level is its amplitude, not the
    /// fit run back to the signal's start, and the noise's own peaks are not partials.
    #[test]
    fn a_late_partial_starts_at_its_own_level_and_noise_is_no_partial() {
        let signal: Vec<f64> = (0..96_000usize)
            .map(|i| {
                let late = i.checked_sub(24_000).map_or(0.0, |j| {
                    let t = j as f64 / FS;
                    10f64.powf(-30.0 * t / 20.0) * (TAU * 440.0 * t).sin()
                });
                late + 3e-2 * noise(i as u64)
            })
            .collect();
        let got = found(&signal, 440.0, 6);
        let numbers: Vec<usize> = got.iter().map(|p| p.number).collect();
        assert_eq!(numbers, [1]);
        assert!(
            got[0].start_level.get().abs() < 3.0,
            "{:?}",
            got[0].start_level
        );
    }

    /// The fit gives back `B` and `f0` of frequencies on the stiff-string law.
    #[test]
    fn the_stiffness_of_fletchers_law_is_fitted() {
        for (f0, b) in [(65.4, 1e-4), (261.63, 3.1e-4), (1_046.5, 2.9e-3)] {
            let got = found(&note(f0, b, 8, 1.5, |_| 6.0), f0, 8);
            let fit = inharmonicity(&got).unwrap();
            assert!((fit.b / b - 1.0).abs() < 0.05, "{f0}: {fit:?}");
            assert!((fit.f0.get() / f0 - 1.0).abs() < 1e-3, "{f0}: {fit:?}");
        }
    }
}
