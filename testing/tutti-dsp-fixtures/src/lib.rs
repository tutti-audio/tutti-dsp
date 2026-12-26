//! The signals and checks that the tests of more than one tutti-dsp crate use: a signal that
//! needs more than 24 bits, a seeded noise, a sine, a Radau IIA step (the reference integrator of
//! a model's differential equation), a render of a planar signal block by block, a lock-in
//! amplifier, a Welch estimate of a spectrum, and a comparison that names the first frame that
//! disagrees. The crate is a dev-dependency only and is not published.
#![forbid(unsafe_code)]

mod radau;

use std::ops::Range;

pub use radau::radau5_step;
use tutti_buffers::{Block, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_window::{CosineWindow, Window};
use tutti_units::{Db, Hz, Real, SampleRate};

/// Renders the planar `input` of `inputs` channels into a planar output of `outputs` channels,
/// `cut` frames at a time (the last block may be shorter). `each(frames, block)` gets the range of
/// frames the block covers in the whole signal and the block, a [`Block::slice_mut`] of the one
/// block over the whole signal. Returns the planar output.
///
/// # Panics
///
/// When `input` is not a whole number of frames of `inputs` channels, or `cut` is 0.
pub fn render<F: Float>(
    inputs: ChannelCount,
    outputs: ChannelCount,
    input: &[F],
    cut: usize,
    mut each: impl FnMut(Range<usize>, &mut Block<'_, F>),
) -> Vec<F> {
    assert!(cut > 0, "a block of no frames");
    let frames = input.len() / inputs.count();
    let mut output = vec![F::ZERO; frames * outputs.count()];
    let mut whole = Block::new(
        Planes::new(input, inputs).unwrap(),
        PlanesMut::new(&mut output, outputs).unwrap(),
    )
    .unwrap();
    let mut start = 0;
    while start < frames {
        let end = (start + cut).min(frames);
        each(start..end, &mut whole.slice_mut(start..end));
        start = end;
    }
    output
}

/// Channel `c` of the planar `signal` of `width` channels.
#[must_use]
pub fn channel<F>(signal: &[F], width: ChannelCount, c: usize) -> &[F] {
    let frames = signal.len() / width.count();
    &signal[c * frames..(c + 1) * frames]
}

/// The lock-in of `x` at `frequency`: `(re, im) = 2/N sum x[n] e^{-j w n}`, so a sine `A sin(w n)`
/// over whole periods reads `(0, -A)` and a cosine `A cos(w n)` reads `(A, 0)`. A window of whole
/// periods of every line reads each without leakage.
#[must_use]
pub fn lock_in<F: Real>(x: &[F], frequency: Hz, rate: SampleRate) -> (f64, f64) {
    let w = frequency.to_radians_per_frame(rate).get();
    let x: Vec<f64> = x.iter().map(|&v| v.into()).collect();
    let (re, im) = dtft(&x, w);
    let scale = 2.0 / x.len() as f64;
    (re * scale, im * scale)
}

/// The amplitude `2 / N |sum x[n] e^{-j w n}|` of the sinusoid at `frequency` in `x`: exact over
/// whole periods of it, where every other line of the window sums to nothing.
#[must_use]
pub fn amplitude_at<F: Real>(x: &[F], frequency: Hz, rate: SampleRate) -> f64 {
    let (re, im) = lock_in(x, frequency, rate);
    <f64 as Real>::sqrt(re * re + im * im)
}

/// The convolution of `x` with `h` by its definition, `y[n] = sum_k h[k] x[n - k]`, as many frames
/// as `x`.
#[must_use]
pub fn convolve(x: &[f64], h: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|n| {
            h.iter()
                .enumerate()
                .filter(|&(k, _)| k <= n)
                .map(|(k, &h)| h * x[n - k])
                .sum()
        })
        .collect()
}

/// The mean and the variance (about the mean) of `x`.
#[must_use]
pub fn moments(x: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    (mean, var)
}

/// A Welch estimate of the power spectral density of `x` on the bins `0..=segment / 2`: periodic
/// Hann segments of `segment` frames, `hop` frames apart, each periodogram `|X_k|^2 / sum(w^2)`,
/// averaged. A white `x` of variance `v` reads `v` in every interior bin; a `hop` of `segment`
/// takes disjoint segments and half of it half-overlapping ones.
///
/// # Panics
///
/// When `segment` is odd or 0, `hop` is 0, or `x` is shorter than a segment.
#[must_use]
pub fn welch(x: &[f64], segment: usize, hop: usize) -> Vec<f64> {
    assert!(hop > 0, "a hop of no frames");
    assert!(x.len() >= segment, "less than one segment");
    let fft = realfft::RealFftPlanner::<f64>::new().plan_fft_forward(segment);
    let mut bins = fft.make_output_vec();
    let window = CosineWindow::HANN.coefficients(segment);
    let energy: f64 = window.iter().map(|w| w * w).sum();
    let mut psd = vec![0.0; bins.len()];
    let mut count = 0.0;
    for part in x.windows(segment).step_by(hop) {
        let mut windowed: Vec<f64> = part.iter().zip(&window).map(|(v, w)| v * w).collect();
        fft.process(&mut windowed, &mut bins).unwrap();
        for (p, b) in psd.iter_mut().zip(&bins) {
            *p += (b.re * b.re + b.im * b.im) / energy;
        }
        count += 1.0;
    }
    psd.iter().map(|p| p / count).collect()
}

/// The mean of `psd` over each of `bands` equal runs of its bins `0..len - 1`.
#[must_use]
pub fn band_means(psd: &[f64], bands: usize) -> Vec<f64> {
    let per = (psd.len() - 1) / bands;
    (0..bands)
        .map(|b| psd[b * per..(b + 1) * per].iter().sum::<f64>() / per as f64)
        .collect()
}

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

/// `frames` of [`noise`] with `seed`, scaled to `-level..level`, in the float `F`.
#[must_use]
pub fn scaled_noise<F: Real>(frames: usize, seed: u64, level: f64) -> Vec<F> {
    noise(frames, seed)
        .into_iter()
        .map(|v| F::from_design(v * level))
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

/// The inputs a ring-out is measured after, each ending at its last frame and followed by silence:
/// a unit impulse, `burst` frames of full-scale noise in `[-1, 1)` (which fills every delay line
/// with energy of every phase) and `burst` frames of a full-scale step (every line gets the same
/// sign at DC, the loop gain's highest, and the response rises monotonically so it stops at its
/// peak). A burst longer than the longest loop is the caller's.
#[must_use]
pub fn tail_stimuli(burst: usize) -> [(&'static str, Vec<f32>); 3] {
    let noise = noise(burst, 0x7a11).iter().map(|&v| v as f32).collect();
    [
        ("impulse", impulse(1)),
        ("noise burst", noise),
        ("full-scale step", vec![1.0; burst]),
    ]
}

/// The input of `length` frames, of peak 1, whose output rings longest past a `tail`: the signs of
/// the impulse response `h` reversed, so frame `length + tail` of a linear runner's output (the
/// first frame [`assert_tail_covers`] checks) is the sum of `|h[k]|` for `k` in
/// `tail + 1 ..= tail + length`, the whole absolute mass of the response past the tail that
/// `length` frames reach. `h` is read as zero past its end and the input is 0 where `h` is.
#[must_use]
pub fn ring_longest_input<F: Real>(h: &[F], tail: usize, length: usize) -> Vec<F> {
    (0..length)
        .map(|j| {
            let at = h.get(tail + length - j).copied().unwrap_or(F::ZERO);
            if at > F::ZERO {
                F::ONE
            } else if at < F::ZERO {
                -F::ONE
            } else {
                F::ZERO
            }
        })
        .collect()
}

/// Asserts that every frame of `channels` after `tail` frames past the end of `input` is at most
/// `floor` of the input's peak: the reference a stated tail is read against (a ring-out is "below
/// what went in"). A render's own peak is no reference: a loop builds a step up far past the input,
/// and a floor measured from that peak would hide a tail that falls short. A tail of `T` after the
/// last input frame at index `n - 1` keeps frames `n ..= n - 1 + T`; the check starts at frame
/// `n + T`, the first frame past the tail, so the frame `n - 1 + T` (an exact FIR's last tap) may
/// be nonzero.
///
/// # Panics
///
/// When `input` is silent (it would prove nothing), or a frame past the tail is above the floor or
/// not a number.
#[track_caller]
pub fn assert_tail_covers<F: Real>(
    what: &str,
    input: &[F],
    tail: usize,
    floor: Db,
    channels: &[&[F]],
) {
    let peak = input
        .iter()
        .fold(0.0f64, |p, &x| p.max(Into::<f64>::into(x).abs()));
    assert!(peak > 0.0, "{what}: the input is silent");
    let floor = floor.to_amplitude().get() * peak;
    let from = input.len() + tail;
    let above = |&y: &F| {
        let y: f64 = y.into();
        y.is_nan() || y.abs() > floor
    };
    let last = channels
        .iter()
        .filter_map(|c| c.iter().rposition(above))
        .max();
    assert!(
        last.is_none_or(|l| l < from),
        "{what}: frame {last:?} is above {floor:e} of the input's peak past the tail ({tail} frames after {} of input)",
        input.len()
    );
}

/// Asserts that a linear runner's tail covers the worst input a peak of 1 allows: for each impulse
/// response in `responses` (one a channel of its output), [`ring_longest_input`] of `length`
/// frames, followed by `tail + length` frames of silence, is passed to `run`, which resets the
/// runner, renders the input and returns the output's channels; every channel must then be under
/// `floor` of the input's peak from the first frame past the tail ([`assert_tail_covers`]); a
/// channel whose response is exactly 0 from there on is skipped, for it is silent past the tail for
/// every input. The responses must reach `tail + length` frames, and `length` frames must cover the
/// response's mass past the tail.
///
/// # Panics
///
/// As [`assert_tail_covers`].
#[track_caller]
pub fn assert_tail_covers_worst_input<F: Real>(
    what: &str,
    responses: &[&[F]],
    tail: usize,
    floor: Db,
    length: usize,
    mut run: impl FnMut(&[F]) -> Vec<Vec<F>>,
) {
    for (c, h) in responses.iter().enumerate() {
        let worst = ring_longest_input(h, tail, length);
        // A response that is exactly 0 over the frames past the tail (a runner whose store writes a
        // word under `negligible` as 0) leaves a linear runner silent past it for every input.
        if worst.iter().all(|&w| w == F::ZERO) {
            continue;
        }
        let mut padded = worst.clone();
        padded.resize(2 * length + tail, F::ZERO);
        let out = run(&padded);
        let channels: Vec<&[F]> = out.iter().map(Vec::as_slice).collect();
        assert_tail_covers(
            &format!("{what}, the worst input of channel {c}"),
            &worst,
            tail,
            floor,
            &channels,
        );
    }
}

/// Like [`assert_tail_covers_worst_input`] for a runner that is linear and changes in time (a swept
/// delay, a phaser): its response to a frame depends on where the frame is, so the response of each
/// output frame `length + tail` to each input frame is probed by an impulse at it, and the input is
/// signed as those responses. `run` renders an input from the runner's start (it builds or resets
/// the runner) and returns the output's channels; it is called `length + channels` times, on inputs
/// of `length + tail + 1` frames and then `2 length + tail` frames. A channel whose probed response
/// is exactly 0 for every input frame is skipped; the result is the number of channels that were
/// checked, which a test that must exercise the bound asserts is not 0.
///
/// # Panics
///
/// As [`assert_tail_covers`].
#[track_caller]
pub fn assert_tail_covers_probed_worst_input<F: Real>(
    what: &str,
    tail: usize,
    floor: Db,
    length: usize,
    mut run: impl FnMut(&[F]) -> Vec<Vec<F>>,
) -> usize {
    let from = length + tail;
    let mut rows: Vec<Vec<F>> = Vec::new();
    for m in 0..length {
        let mut x = vec![F::ZERO; from + 1];
        x[m] = F::ONE;
        let y = run(&x);
        rows.resize(y.len(), Vec::new());
        for (row, channel) in rows.iter_mut().zip(&y) {
            row.push(channel[from]);
        }
    }
    let mut exercised = 0;
    for (c, row) in rows.iter().enumerate() {
        let worst: Vec<F> = row
            .iter()
            .map(|&h| {
                if h > F::ZERO {
                    F::ONE
                } else if h < F::ZERO {
                    -F::ONE
                } else {
                    F::ZERO
                }
            })
            .collect();
        // A response that is exactly 0 at the probed frame for every input frame leaves a linear
        // runner silent there for every input: the channel is skipped.
        if worst.iter().all(|&w| w == F::ZERO) {
            continue;
        }
        exercised += 1;
        let mut padded = worst.clone();
        padded.resize(2 * length + tail, F::ZERO);
        let out = run(&padded);
        let channels: Vec<&[F]> = out.iter().map(Vec::as_slice).collect();
        assert_tail_covers(
            &format!("{what}, the worst input of channel {c}"),
            &worst,
            tail,
            floor,
            &channels,
        );
    }
    exercised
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
/// between the frames where it first falls to `from` and to `to`: the seconds that slope takes to
/// fall 60 dB (a T20 or T30 extrapolated). `None` when the curve never reaches `to`.
#[must_use]
pub fn decay_time(curve: &[f64], rate: SampleRate, from: Db, to: Db) -> Option<f64> {
    let first = |level: Db| curve.iter().position(|&c| c <= level.get());
    let (a, b) = (first(from)?, first(to)?);
    Some((b - a) as f64 / rate.get() * 60.0 / (from.get() - to.get()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `render` hands every frame to `each` once, in order, whatever the cut, and the output holds
    /// what `each` wrote.
    #[test]
    fn render_covers_every_frame_once_at_any_cut() {
        let width = ChannelCount::clamped(2);
        let input: Vec<f64> = (0..20).map(f64::from).collect();
        for cut in [1, 3, 10, 64] {
            let mut ranges = Vec::new();
            let out = render(width, width, &input, cut, |frames, block| {
                ranges.push(frames);
                let (input, mut output) = block.split();
                for c in 0..2 {
                    for (o, i) in output.plane_mut(c).iter_mut().zip(input.plane(c)) {
                        *o = 2.0 * i;
                    }
                }
            });
            let want: Vec<f64> = input.iter().map(|v| 2.0 * v).collect();
            assert_eq!(out, want, "cut {cut}");
            assert_eq!(ranges.first().map(|r| r.start), Some(0));
            assert_eq!(ranges.last().map(|r| r.end), Some(10));
            assert!(ranges.windows(2).all(|w| w[0].end == w[1].start));
        }
    }

    /// A unit sine of whole periods reads `(0, -1)` at its own frequency and 0 at another.
    #[test]
    fn the_lock_in_reads_a_sine_as_zero_minus_one() {
        let rate = SampleRate::HZ_48000;
        let x = sine(480, Hz::new(1_000.0), rate);
        let (re, im) = lock_in(&x, Hz::new(1_000.0), rate);
        assert!(re.abs() < 1e-12 && (im + 1.0).abs() < 1e-12, "{re} {im}");
        let (re, im) = lock_in(&x, Hz::new(2_000.0), rate);
        assert!(re.abs() < 1e-12 && im.abs() < 1e-12, "{re} {im}");
    }

    /// A sine of amplitude 0.25 over whole periods reads 0.25 at its own frequency in either float
    /// and 0 at another.
    #[test]
    fn the_amplitude_of_a_sine_is_its_own() {
        let rate = SampleRate::HZ_48000;
        let x: Vec<f64> = sine(480, Hz::new(1_000.0), rate)
            .iter()
            .map(|v| 0.25 * v)
            .collect();
        let narrow: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        assert!((amplitude_at(&x, Hz::new(1_000.0), rate) - 0.25).abs() < 1e-12);
        assert!((amplitude_at(&narrow, Hz::new(1_000.0), rate) - 0.25).abs() < 1e-6);
        assert!(amplitude_at(&x, Hz::new(2_000.0), rate) < 1e-12);
    }

    /// `[1, 2, 3]` convolved with `[1, 1]` is `[1, 3, 5]`, cut to the length of the input.
    #[test]
    fn the_convolution_is_the_definitions() {
        assert_eq!(convolve(&[1.0, 2.0, 3.0], &[1.0, 1.0]), [1.0, 3.0, 5.0]);
    }

    /// The moments of a ramp `0, 1, ..., 9` are its mean 4.5 and variance `(10^2 - 1) / 12`.
    #[test]
    fn the_moments_of_a_ramp_are_its_mean_and_variance() {
        let x: Vec<f64> = (0..10).map(f64::from).collect();
        let (mean, var) = moments(&x);
        assert_eq!(mean, 4.5);
        assert!((var - 99.0 / 12.0).abs() < 1e-12, "{var}");
    }

    /// The estimate is a density over the whole spectrum: summed over its bins (twice, for the
    /// mirrored half) and divided by the segment, it is the mean square of the signal, `A^2 / 2`
    /// for a unit sine, and the peak is the sine's own bin.
    #[test]
    fn welch_sums_to_the_mean_square_of_a_sine() {
        let rate = SampleRate::HZ_48000;
        let segment = 1024;
        // Bin 64 of 1024 at 48 kHz.
        let x = sine(8 * segment, Hz::new(48_000.0 * 64.0 / 1024.0), rate);
        let psd = welch(&x, segment, segment / 2);
        assert_eq!(psd.len(), segment / 2 + 1);
        let power: f64 = psd.iter().sum::<f64>() * 2.0 / segment as f64;
        assert!((power - 0.5).abs() < 0.02, "{power}");
        let peak = psd.iter().cloned().fold(0.0, f64::max);
        assert_eq!(psd[64], peak);
    }

    /// White noise of variance 1/3 reads about 1/3 in every band, and `band_means` splits the bins.
    #[test]
    fn welch_reads_white_noise_at_its_variance() {
        let x = noise(1 << 18, 5);
        let psd = welch(&x, 1024, 512);
        for (b, m) in band_means(&psd, 8).iter().enumerate() {
            assert!((m - 1.0 / 3.0).abs() < 0.01, "band {b}: {m}");
        }
    }

    /// The floor is read from the input's peak: a frame under the floor of the render's peak but
    /// over the floor of the input's is a failure.
    #[test]
    #[should_panic(expected = "above")]
    fn the_cover_reads_the_floor_from_the_inputs_peak() {
        let mut y = vec![0.0f32; 20];
        y[0] = 100.0;
        y[10] = 0.5;
        assert_tail_covers("a loud render", &[1.0], 5, Db::new(-20.0), &[&y]);
    }

    /// The same frame is covered when the tail reaches it, and a frame at the last frame the tail
    /// keeps is allowed.
    #[test]
    fn the_cover_allows_the_last_frame_the_tail_keeps() {
        let mut y = vec![0.0f32; 20];
        y[5] = 1.0;
        assert_tail_covers("a tail of 5", &[1.0], 5, Db::new(-20.0), &[&y]);
    }

    /// The first frame past the tail is the sum of the response's magnitudes past it.
    #[test]
    fn the_longest_ringing_input_collects_the_response_past_the_tail() {
        let h = [1.0, -0.5, 0.25, -0.125, 0.0625, 0.03];
        let (tail, length) = (2, 3);
        let x = ring_longest_input(&h, tail, length);
        assert!(x.iter().all(|v| v.abs() <= 1.0));
        let mut padded = x.clone();
        padded.resize(length + tail + 1, 0.0);
        let y_full = convolve(&padded, &h);
        let want: f64 = h[tail + 1..=tail + length].iter().map(|v| v.abs()).sum();
        assert!((y_full[length + tail] - want).abs() < 1e-12);
    }

    /// A runner whose tail is one frame short of its response fails the worst input, and its exact
    /// tail passes: the sum of the magnitudes past the tail is above the floor of the input's peak.
    #[test]
    fn the_worst_input_fails_a_tail_a_frame_short() {
        let h: Vec<f64> = (0..200)
            .map(|n| 0.9f64.powi(n) * if n % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let floor = Db::new(-60.0);
        let exact = (0..200)
            .find(|&k| h[k + 1..].iter().map(|v| v.abs()).sum::<f64>() <= 1e-3)
            .unwrap();
        let run = |x: &[f64]| vec![convolve(x, &h)];
        assert_tail_covers_worst_input("exact", &[&h], exact, floor, 150, run);
        let short = std::panic::catch_unwind(|| {
            assert_tail_covers_worst_input("short", &[&h], exact - 1, floor, 150, |x| {
                vec![convolve(x, &h)]
            });
        });
        assert!(short.is_err());
    }
}
