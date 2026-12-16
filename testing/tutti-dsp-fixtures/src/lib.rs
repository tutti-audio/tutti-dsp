//! The signals and checks that the tests of more than one tutti-dsp crate use: a signal that
//! needs more than 24 bits, a seeded noise, a sine, and a comparison that names the first frame
//! that disagrees. The crate is a dev-dependency only and is not published.
#![forbid(unsafe_code)]

use tutti_units::{Hz, Real, SampleRate};

/// `frames` of an `f64` signal that needs more than 24 significant bits: frame `k` is
/// `(0x2000_0001 + 3k) / 2^31`, an odd 29-bit integer over a power of two, so an `f32` cannot hold
/// it and a processor that narrows to `f32` anywhere returns a different value.
#[must_use]
pub fn wide_signal(frames: usize) -> Vec<f64> {
    const BASE: i64 = 0x2000_0001;
    const SCALE: f64 = 2_147_483_648.0;
    (0..frames as i64)
        .map(|k| (BASE + 3 * k) as f64 / SCALE)
        .collect()
}

/// Asserts `got` and `want` have one length and agree to `tolerance` at every frame; the failure
/// names the first frame that does not (a NaN never agrees), with both values.
///
/// # Panics
///
/// When the lengths differ or a frame disagrees.
#[track_caller]
pub fn assert_close<F: Real>(got: &[F], want: &[F], tolerance: f64) {
    assert_eq!(got.len(), want.len(), "block lengths differ");
    let diff = |i: usize| (Into::<f64>::into(got[i]) - Into::<f64>::into(want[i])).abs();
    if let Some(i) = (0..got.len()).find(|&i| diff(i).is_nan() || diff(i) > tolerance) {
        panic!(
            "frame {i}: got {} want {} (|diff| {:e} over tolerance {tolerance:e})",
            got[i],
            want[i],
            diff(i)
        );
    }
}

/// A fixed pseudo-random signal in `-1..1`, from the splitmix64 mixer: the same on every run.
#[must_use]
pub fn noise(frames: usize, seed: u64) -> Vec<f64> {
    let mut x = seed;
    (0..frames)
        .map(|_| {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}

/// A `channels`-channel `f64` signal of `frames` frames, planar: channel `c` is [`noise`] with a
/// seed of its own.
#[must_use]
pub fn planar(channels: usize, frames: usize) -> Vec<f64> {
    (0..channels)
        .flat_map(|c| noise(frames, 100 + c as u64))
        .collect()
}

/// A sine of `frames` frames at `frequency`, amplitude 1.
#[must_use]
pub fn sine(frames: usize, frequency: Hz, rate: SampleRate) -> Vec<f64> {
    let w = frequency.to_radians_per_frame(rate).get();
    (0..frames)
        .map(|n| <f64 as Real>::sin(w * n as f64))
        .collect()
}

/// A unit impulse of `frames` frames: 1 at frame 0 and 0 after it.
#[must_use]
pub fn impulse<F: Real>(frames: usize) -> Vec<F> {
    let mut x = vec![F::ZERO; frames];
    if let Some(first) = x.first_mut() {
        *first = F::ONE;
    }
    x
}

/// The DTFT `sum h[n] e^{-j w n}` of the impulse response `h` at the angular frequency `w`, in
/// radians a frame, as `(re, im)`. The response is read as finite: cut it where it has fallen far
/// below the precision the caller checks.
#[must_use]
pub fn dtft(h: &[f64], w: f64) -> (f64, f64) {
    h.iter().enumerate().fold((0.0, 0.0), |(re, im), (n, &x)| {
        let a = w * n as f64;
        (
            re + x * <f64 as Real>::cos(a),
            im - x * <f64 as Real>::sin(a),
        )
    })
}

/// The magnitude of [`dtft`].
#[must_use]
pub fn dtft_magnitude(h: &[f64], w: f64) -> f64 {
    let (re, im) = dtft(h, w);
    <f64 as Real>::sqrt(re * re + im * im)
}
