//! The signals and checks the tests of the smoother share.

use tutti_units::Real;

/// `frames` of an `f64` signal that needs more than 24 significant bits: frame `k` is
/// `(0x2000_0001 + 3k) / 2^31`, an odd 29-bit integer over a power of two, so an `f32` cannot hold
/// it and a processor that narrows to `f32` anywhere returns a different value.
pub(crate) fn wide_signal(frames: usize) -> Vec<f64> {
    const BASE: i64 = 0x2000_0001;
    const SCALE: f64 = 2_147_483_648.0;
    (0..frames as i64)
        .map(|k| (BASE + 3 * k) as f64 / SCALE)
        .collect()
}

/// Asserts `got` and `want` have one length and agree to `tolerance` at every frame; the failure
/// names the first frame that does not (a NaN never agrees), with both values.
#[track_caller]
pub(crate) fn assert_close<F: Real>(got: &[F], want: &[F], tolerance: f64) {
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

/// Runs `section` over `input` on one channel from silence and returns the output.
pub(crate) fn run<S: crate::Section<Sample = f64>>(section: &S, input: &[f64]) -> Vec<f64> {
    let mut state = S::State::default();
    input.iter().map(|&x| section.tick(&mut state, x)).collect()
}

/// The unit impulse response of `section`, `frames` long.
pub(crate) fn impulse<S: crate::Section<Sample = f64>>(section: &S, frames: usize) -> Vec<f64> {
    let mut input = vec![0.0; frames];
    input[0] = 1.0;
    run(section, &input)
}

/// A fixed pseudo-random signal in `-1..1`, from the splitmix64 mixer: the same on every run.
pub(crate) fn noise(frames: usize, seed: u64) -> Vec<f64> {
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

/// The modulus and argument of a complex number: `num-complex` has them only with its `std` or
/// `libm` feature, which this crate does not turn on.
pub(crate) trait Polar {
    fn modulus(self) -> f64;
    fn argument(self) -> f64;
}

impl Polar for num_complex::Complex64 {
    fn modulus(self) -> f64 {
        <f64 as Real>::sqrt(self.re * self.re + self.im * self.im)
    }

    fn argument(self) -> f64 {
        <f64 as Real>::atan2(self.im, self.re)
    }
}

/// A `channels`-channel `f64` signal of `frames` frames, planar: channel `c` is [`noise`] with a
/// seed of its own.
pub(crate) fn planar(channels: usize, frames: usize) -> Vec<f64> {
    (0..channels)
        .flat_map(|c| noise(frames, 100 + c as u64))
        .collect()
}

/// A sine of `frames` frames at `frequency`, amplitude 1.
pub(crate) fn sine(
    frames: usize,
    frequency: tutti_units::Hz,
    rate: tutti_units::SampleRate,
) -> Vec<f64> {
    let w = frequency.to_radians_per_frame(rate).get();
    (0..frames)
        .map(|n| <f64 as Real>::sin(w * n as f64))
        .collect()
}
