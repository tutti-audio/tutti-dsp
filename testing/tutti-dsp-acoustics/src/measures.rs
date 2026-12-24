//! Figures of a whole note: its brightness, its rise, its early decay and a hammer's contact.

use tutti_units::{Hz, SampleRate, Seconds};

use crate::Partial;

/// The centroid of a note's partials: their frequencies weighted by their amplitudes at the
/// start of their decays. `None` for no partials.
#[must_use]
pub fn spectral_centroid(partials: &[Partial]) -> Option<Hz> {
    let (mut weighted, mut total) = (0.0, 0.0);
    for p in partials {
        let amplitude = 10f64.powf(p.start_level.get() / 20.0);
        weighted += amplitude * p.frequency.get();
        total += amplitude;
    }
    (total > 0.0).then(|| Hz::new(weighted / total))
}

/// The RMS of `signal` in windows of `window` seconds, one every `step` seconds, each at the time
/// of its middle.
fn envelope(signal: &[f64], rate: SampleRate, window: f64, step: f64) -> Vec<(f64, f64)> {
    let length = ((window * rate.get()) as usize).max(1);
    let hop = ((step * rate.get()) as usize).max(1);
    signal
        .windows(length)
        .step_by(hop)
        .enumerate()
        .map(|(i, w)| {
            let rms = (w.iter().map(|x| x * x).sum::<f64>() / length as f64).sqrt();
            ((i * hop + length / 2) as f64 / rate.get(), rms)
        })
        .collect()
}

/// The rise of a note: the time from where its level first passes a tenth of its largest to
/// where it first passes nine tenths, the level an RMS over 5 ms every 0.5 ms. `None` for a
/// silent signal or one shorter than 5 ms.
#[must_use]
pub fn attack_time(signal: &[f64], rate: SampleRate) -> Option<Seconds> {
    let envelope = envelope(signal, rate, 5e-3, 5e-4);
    let largest = envelope.iter().fold(0.0f64, |m, &(_, v)| m.max(v));
    if largest <= 0.0 {
        return None;
    }
    let first = |part: f64| {
        envelope
            .iter()
            .find(|&&(_, v)| v >= part * largest)
            .map(|&(t, _)| t)
    };
    Some(Seconds::new(first(0.9)? - first(0.1)?))
}

/// The early decay time `T20` of a note's level, as K. Wogram read it ("The strings and the
/// soundboard", *Five Lectures on the Acoustics of the Piano*, 1990, Fig. 11): the time from the
/// largest level to the first 20 dB under it, the level an RMS over 100 ms every 10 ms. `None`
/// where the signal ends before the level falls that far.
#[must_use]
pub fn t20(signal: &[f64], rate: SampleRate) -> Option<Seconds> {
    let envelope = envelope(signal, rate, 0.1, 0.01);
    let (top, &(at, largest)) = envelope
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.1.total_cmp(&b.1.1))?;
    envelope[top..]
        .iter()
        .find(|&&(_, v)| v < 0.1 * largest)
        .map(|&(t, _)| Seconds::new(t - at))
}

/// How long a hammer is on its string: from the first frame of `force` above 0 to the last, the
/// gaps of a hammer that leaves and is met again counted. `None` for a force that is never above
/// 0.
#[must_use]
pub fn contact_time(force: &[f64], rate: SampleRate) -> Option<Seconds> {
    let first = force.iter().position(|&f| f > 0.0)?;
    let last = force.iter().rposition(|&f| f > 0.0)?;
    Some(Seconds::new((last - first + 1) as f64 / rate.get()))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use tutti_units::Db;

    use super::*;
    use crate::DecayFit;

    const FS: f64 = 48_000.0;

    fn partial(frequency: f64, level: f64) -> Partial {
        Partial {
            number: 1,
            frequency: Hz::new(frequency),
            start_level: Db::new(level),
            decay: DecayFit {
                start: level,
                early: 0.0,
                late: None,
                knee: None,
            },
            levels: Vec::new(),
            fitted: 0..0,
        }
    }

    /// Amplitudes of 1 at 100 Hz and a half at 400 Hz: the centroid is 200 Hz.
    #[test]
    fn the_centroid_weighs_by_amplitude() {
        let half = 20.0 * 0.5f64.log10();
        let got = spectral_centroid(&[partial(100.0, 0.0), partial(400.0, half)]).unwrap();
        assert!((got.get() - 200.0).abs() < 1e-9, "{got:?}");
    }

    /// A sine whose amplitude rises in a straight line over 100 ms takes 80 ms from a tenth to
    /// nine tenths of it.
    #[test]
    fn the_attack_is_from_a_tenth_to_nine_tenths() {
        let signal: Vec<f64> = (0..24_000)
            .map(|i| {
                let t = f64::from(i) / FS;
                (t / 0.1).min(1.0) * (TAU * 1_000.0 * t).sin()
            })
            .collect();
        let got = attack_time(&signal, SampleRate::HZ_48000).unwrap().get();
        assert!((got - 0.08).abs() < 1.5e-3, "{got}");
    }

    /// A level that falls 25 dB/s takes 0.8 s to fall 20 dB.
    #[test]
    fn t20_is_the_time_to_fall_20_db() {
        let signal: Vec<f64> = (0..96_000)
            .map(|i| {
                let t = f64::from(i) / FS;
                10f64.powf(-25.0 * t / 20.0) * (TAU * 1_000.0 * t).sin()
            })
            .collect();
        let got = t20(&signal, SampleRate::HZ_48000).unwrap().get();
        assert!((got - 0.8).abs() < 0.02, "{got}");
    }

    #[test]
    fn a_contact_runs_from_the_first_force_to_the_last() {
        let mut force = vec![0.0; 480];
        force[48..96].fill(1.0);
        force[144..192].fill(1.0);
        let got = contact_time(&force, SampleRate::HZ_48000).unwrap().get();
        assert!((got - 3e-3).abs() < 1e-9, "{got}");
        assert_eq!(contact_time(&[0.0; 8], SampleRate::HZ_48000), None);
    }
}
