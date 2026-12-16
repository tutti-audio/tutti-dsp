//! The signals and checks that the tests of more than one tutti-dsp crate use: a signal that
//! needs more than 24 bits, a seeded noise, a sine, a Radau IIA step (the reference integrator of a model's differential equation), and a comparison that names the first frame
//! that disagrees. The crate is a dev-dependency only and is not published.
#![forbid(unsafe_code)]

mod radau;

pub use radau::radau5_step;
use tutti_units::{Db, Hz, Real, SampleRate};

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

/// The inputs a ring-out is measured after, each ending at its last frame and followed by silence: a
/// unit impulse, `burst` frames of full-scale noise in `[-1, 1)` (which fills every delay line with
/// energy of every phase) and `burst` frames of a full-scale step (every line gets the same sign at DC,
/// the loop gain's highest, and the response rises monotonically so it stops at its peak). A burst
/// longer than the longest loop is the caller's.
#[must_use]
pub fn tail_stimuli(burst: usize) -> [(&'static str, Vec<f32>); 3] {
    let noise = noise(burst, 0x7a11).iter().map(|&v| v as f32).collect();
    [
        ("impulse", impulse(1)),
        ("noise burst", noise),
        ("full-scale step", vec![1.0; burst]),
    ]
}

/// Asserts that every frame of `channels` after `tail` frames past the last of `input_frames` of
/// input is at most `floor` of the render's own peak.
///
/// The reference is the render's peak, not the input's: the floor is "below what it carried", and what
/// a loop carries is its own response (a loop builds a step up far past it). A tail of `T` after a
/// last input frame at index `n - 1` keeps frames `n ..= n - 1 + T`; the check starts at frame
/// `n + T`, the first frame past the tail, so the frame `n - 1 + T` (an exact FIR's last tap) may be
/// nonzero.
///
/// # Panics
///
/// When the render is silent (it would prove nothing), or a frame past the tail is above the floor or
/// not a number.
#[track_caller]
pub fn assert_tail_covers(
    what: &str,
    input_frames: usize,
    tail: usize,
    floor: Db,
    channels: &[&[f32]],
) {
    let top = channels
        .iter()
        .flat_map(|c| c.iter())
        .fold(0.0f64, |p, &y| p.max(f64::from(y).abs()));
    assert!(top > 0.0, "{what}: the render is silent");
    let floor = floor.to_amplitude().get() * top;
    let from = input_frames + tail;
    let above = |y: &f32| y.is_nan() || f64::from(y.abs()) > floor;
    let last = channels
        .iter()
        .filter_map(|c| c.iter().rposition(above))
        .max();
    assert!(
        last.is_none_or(|l| l < from),
        "{what}: frame {last:?} is above {floor:e} past the tail ({tail} frames after {input_frames} of input)"
    );
}

/// The decay curve of an impulse response `h`, in decibels, by Schroeder's backward integration
/// (Schroeder 1965): `10 log10 (sum over m >= n of h[m]^2 / sum of h[m]^2)` at each frame `n`. The
/// curve is 0 dB at frame 0 and falls; it has the true decay's shape to the frame where `h` is cut.
#[must_use]
pub fn schroeder_curve(h: &[f64]) -> Vec<f64> {
    let mut energy = vec![0.0; h.len()];
    let mut sum = 0.0;
    for (e, &x) in energy.iter_mut().zip(h).rev() {
        sum += x * x;
        *e = sum;
    }
    let total = sum;
    energy
        .iter()
        .map(|e| 10.0 * <f64 as Real>::log10(e / total))
        .collect()
}

/// The reverberation time that the slope of a decay `curve` (in decibels, one point a frame) has
/// between the frames where it first falls to `from` and to `to`: the seconds that slope takes to fall
/// 60 dB (a T20 or T30 extrapolated). `None` when the curve never reaches `to`.
#[must_use]
pub fn decay_time(curve: &[f64], rate: SampleRate, from: Db, to: Db) -> Option<f64> {
    let first = |level: Db| curve.iter().position(|&c| c <= level.get());
    let (a, b) = (first(from)?, first(to)?);
    Some((b - a) as f64 / rate.get() * 60.0 / (from.get() - to.get()))
}
