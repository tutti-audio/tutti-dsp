use tutti_units::{Hz, Seconds};

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;

fn velvet(density: f64, length: f64, rate: SampleRate, seed: u64) -> VelvetNoise {
    VelvetNoise::new(
        VelvetDensity::new(Hz::new(density)).unwrap(),
        VelvetLength::new(Seconds::new(length)).unwrap(),
        rate,
        seed,
    )
    .unwrap()
}

/// The pulse density is the one stated: a sequence of `L` seconds at `rho` impulses a second holds
/// `floor(L rho)` impulses, one in each period of `Td = fs / rho` frames, at a position inside the
/// period `[round(k Td), round((k + 1) Td) - 1]`, so the positions are distinct and rise, and every
/// one is inside the length. Figures at several rates and densities, including a period that is not
/// whole (48000 / 3000 is 16, 44100 / 3000 is 14.7) and the densest, one impulse a frame.
#[test]
fn the_pulse_density_is_the_stated_one_in_every_period() {
    for (rho, length, hz) in [
        (2_000.0, 0.05, 48_000.0),
        (3_000.0, 1.0, 44_100.0),
        (20_000.0, 0.5, 48_000.0),
        (44_100.0f64.min(20_000.0), 0.25, 20_000.0),
        (1.0, 1.0, 8_000.0),
        (777.7, 0.9, 96_000.0),
    ] {
        let rate = SampleRate::new(hz).unwrap();
        let noise = velvet(rho, length, rate, 11);
        let count = ((length * rho).floor() as usize).max(1);
        assert_eq!(
            noise.pulses().len(),
            count,
            "{rho} per second for {length} s"
        );
        let td = hz / rho;
        for (k, p) in noise.pulses().iter().enumerate() {
            let low = (k as f64 * td).round() as usize;
            let high = ((k + 1) as f64 * td).round() as usize - 1;
            let n = p.position.get();
            assert!(
                (low..=high.max(low)).contains(&n),
                "{rho}: pulse {k} at {n}, period {low}..={high}"
            );
            assert!(p.sign == Gain::UNITY || p.sign == Gain::INVERTING);
        }
        assert!(
            noise
                .pulses()
                .windows(2)
                .all(|w| w[0].position < w[1].position || td < 1.0)
        );
        assert!(noise.pulses().iter().all(|p| p.position < noise.length()));
        // The measured density: impulses over seconds, to one impulse in the length.
        let measured = count as f64 / length;
        assert!(
            (measured - rho).abs() <= 1.0 / length,
            "{measured} for {rho}"
        );
    }
}

/// The sign is a fair coin and the position is uniform in its period: over 20000 impulses the mean
/// sign is within three standard deviations of 0 (`3 / sqrt(n)`), and the mean offset of a position
/// from its period's start is within three of half of `Td - 1` (the offset's standard deviation
/// is `(Td - 1) / sqrt(12 n)`).
#[test]
fn the_signs_are_a_fair_coin_and_the_positions_uniform_in_their_periods() {
    let noise = velvet(20_000.0, 1.0, SampleRate::new(100_000.0).unwrap(), 5);
    let n = noise.pulses().len() as f64;
    let mean_sign: f64 = noise.pulses().iter().map(|p| p.sign.get()).sum::<f64>() / n;
    assert!(mean_sign.abs() < 3.0 / n.sqrt(), "{mean_sign}");
    let td = 5.0;
    let mean_offset: f64 = noise
        .pulses()
        .iter()
        .enumerate()
        .map(|(k, p)| p.position.get() as f64 - k as f64 * td)
        .sum::<f64>()
        / n;
    // Rounding to a whole frame is part of the position: its mean is 0, its standard deviation
    // under 0.3 frame.
    let sigma = ((td - 1.0) / (12.0 * n).sqrt()).hypot(0.3 / n.sqrt());
    assert!(
        (mean_offset - (td - 1.0) / 2.0).abs() < 3.0 * sigma,
        "{mean_offset}"
    );
}

/// The same seed is the same sequence, another is another, and a density past the rate is refused.
#[test]
fn a_seed_names_a_sequence_and_a_density_past_the_rate_is_refused() {
    assert_eq!(
        velvet(2_000.0, 0.05, RATE, 3),
        velvet(2_000.0, 0.05, RATE, 3)
    );
    assert_ne!(
        velvet(2_000.0, 0.05, RATE, 3),
        velvet(2_000.0, 0.05, RATE, 4)
    );
    let slow = SampleRate::new(1_000.0).unwrap();
    let dense = VelvetDensity::new(Hz::new(2_000.0)).unwrap();
    assert_eq!(
        VelvetNoise::new(dense, VelvetLength::DEFAULT, slow, 1),
        Err(VelvetNoiseError::DensityPastRate {
            density: dense,
            rate: slow
        })
    );
}

/// The density and the length keep the range-checked shape.
#[test]
fn a_density_and_a_length_keep_the_range_checked_shape() {
    tutti_test_support::range_contract::check_range_contract(
        &tutti_test_support::range_contract::RangeContract {
            new: VelvetDensity::new,
            get: VelvetDensity::get,
            valid: &[Hz::new(1.0), Hz::new(2_000.0), Hz::new(20_000.0)],
            invalid: &[
                Hz::new(0.99),
                Hz::new(20_000.1),
                Hz::new(f64::NAN),
                Hz::new(f64::INFINITY),
                Hz::new(-5.0),
            ],
        },
    );
    tutti_test_support::range_contract::check_range_contract(
        &tutti_test_support::range_contract::RangeContract {
            new: VelvetLength::new,
            get: VelvetLength::get,
            valid: &[Seconds::new(1e-6), Seconds::new(0.05), Seconds::new(1.0)],
            invalid: &[
                Seconds::ZERO,
                Seconds::new(1.001),
                Seconds::new(f64::NAN),
                Seconds::new(-0.1),
            ],
        },
    );
}

/// A length shorter than one pulse period holds its one impulse inside it, down to a length under
/// a frame.
#[test]
fn a_length_under_one_period_holds_its_impulse_inside_it() {
    for (density, length) in [
        (1.0, 0.001),
        (1.0, 1e-6),
        (2_000.0, 1e-6),
        (1.0, 0.02),
        (30.0, 0.03),
    ] {
        for seed in 0..64 {
            let noise = velvet(density, length, SampleRate::HZ_48000, seed);
            assert_eq!(noise.pulses().len(), 1, "{density} for {length} s");
            let at = noise.pulses()[0].position;
            assert!(
                at < noise.length(),
                "{density} for {length} s, seed {seed}: {at:?}"
            );
        }
    }
}
