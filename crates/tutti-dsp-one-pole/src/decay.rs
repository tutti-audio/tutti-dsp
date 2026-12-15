//! The per-frame decay figures of a one-pole filter: the pole of a cutoff, and how long a pole
//! rings.

use tutti_units::{Db, Hz, SampleRate};

/// The pole `exp(-2 pi fc / fs)` of the one-pole low-pass of cutoff `cutoff` at `rate`: the part
/// of the state each frame keeps. The time constant is `1 / (2 pi fc)`.
#[must_use]
pub fn cutoff_pole(cutoff: Hz, rate: SampleRate) -> f64 {
    libm::exp(-cutoff.to_radians_per_frame(rate).get())
}

/// The complement `1 - exp(-2 pi fc / fs)` of [`cutoff_pole`], solved without the cancellation a
/// pole near 1 (a low cutoff at a high rate) would suffer in `1 - pole`: the coefficient a
/// one-pole's update `y += c (x - y)` runs on.
#[must_use]
pub fn cutoff_complement(cutoff: Hz, rate: SampleRate) -> f64 {
    -libm::expm1(-cutoff.to_radians_per_frame(rate).get())
}

/// The frames, fractional, for the decay `pole^n` to reach `floor`: `ln(floor) / ln(pole)`.
///
/// A pole of 0 or less decays at once (0 frames), and one of 1 or more never does (infinite); a
/// floor at or above 0 dB is already reached (0 frames). The count is fractional, which a
/// [`Samples`](tutti_units::Samples) is not: a caller rounds it up, and adds what its structure
/// adds, as it knows.
///
/// ```
/// use tutti_dsp_one_pole::ring_frames;
/// use tutti_units::Db;
///
/// // A pole of one half loses 6.02 dB a frame.
/// assert!((ring_frames(0.5, Db::new(-60.0)) - 9.966).abs() < 1e-3);
/// assert_eq!(ring_frames(1.0, Db::new(-60.0)), f64::INFINITY);
/// ```
#[must_use]
pub fn ring_frames(pole: f64, floor: Db) -> f64 {
    if pole <= 0.0 {
        return 0.0;
    }
    if pole >= 1.0 {
        return f64::INFINITY;
    }
    let target = libm::log(floor.to_amplitude().get());
    (target / libm::log(pole)).max(0.0)
}

#[cfg(test)]
mod tests;
