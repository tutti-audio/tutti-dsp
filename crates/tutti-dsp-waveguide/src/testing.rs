//! The helpers the tests of this crate share.

use core::f64::consts::TAU;
use tutti_dsp_fixtures::{assert_tail_covers_worst_input, dtft_magnitude, impulse, noise};
use tutti_units::{Db, Tail};

use crate::{DecayStretch, KarplusStrongControls, StringLoss, WaveguideControls};

/// The angular frequency in `[lo, hi]` where the Hann-windowed DTFT of `x` is largest, found by
/// golden-section search on the peak (unimodal over a band a few bins wide).
pub(crate) fn peak(x: &[f64], lo: f64, hi: f64) -> f64 {
    let len = x.len() as f64;
    let windowed: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(n, &v)| v * (0.5 - 0.5 * (TAU * n as f64 / len).cos()))
        .collect();
    let magnitude = |w: f64| dtft_magnitude(&windowed, w);
    let phi = (5.0f64.sqrt() - 1.0) / 2.0;
    let (mut a, mut b) = (lo, hi);
    for _ in 0..80 {
        let (c, d) = (b - phi * (b - a), a + phi * (b - a));
        if magnitude(c) > magnitude(d) {
            b = d;
        } else {
            a = c;
        }
    }
    (a + b) / 2.0
}

/// The amplitude of the sinusoid of angular frequency `w` in `x`, read through a Hann window.
pub(crate) fn amplitude(x: &[f64], w: f64) -> f64 {
    let len = x.len() as f64;
    let windowed: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(n, &v)| v * (0.5 - 0.5 * (TAU * n as f64 / len).cos()))
        .collect();
    4.0 * dtft_magnitude(&windowed, w) / len
}

/// The angular frequency of the strongest partial of `x` within 3 % of `w0`: a scan in half bins,
/// and [`peak`] within a bin of the largest. [`peak`] alone needs a band it is unimodal over, which
/// 3 % of a high pitch is not.
pub(crate) fn peak_near(x: &[f64], w0: f64) -> f64 {
    let bin = TAU / x.len() as f64;
    let windowed: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(n, &v)| v * (0.5 - 0.5 * (TAU * n as f64 / x.len() as f64).cos()))
        .collect();
    let steps = (0.06 * w0 / (0.5 * bin)).ceil() as usize;
    let best = (0..=steps)
        .map(|i| 0.97 * w0 + 0.5 * bin * i as f64)
        .map(|w| (w, dtft_magnitude(&windowed, w)))
        .fold((w0, 0.0), |a, b| if b.1 > a.1 { b } else { a })
        .0;
    peak(x, best - bin, best + bin)
}

/// The interval from `want` to `got` in cents.
pub(crate) fn cents(got: f64, want: f64) -> f64 {
    1200.0 * (got / want).log2()
}

/// The frames an impulse response of a loop of `period` frames and gain `rho` a trip takes to
/// fall under `1e-14` of its start.
pub(crate) fn ring_frames(rho: f64, period: f64) -> usize {
    (period * (1e-14f64.ln() / rho.ln())).ceil() as usize + 4 * period as usize
}

/// Asserts that a linear runner's tail covers the worst input of peak 1 at -60 and -120 dB: the
/// runner's impulse response `render(impulse)` is rendered out to the tail and a window past it
/// (half the tail), and the input signed as that response reversed is rendered and read against its
/// own peak ([`assert_tail_covers_worst_input`]). `tail` is the figure at a floor; `render` renders
/// an input from the runner's start.
///
/// The figure must also be near the least that covers: at most `slack` times the frame past which
/// the response's absolute sum is under the floor. A `slack` of infinity skips that, for a response
/// whose mass nearly cancels (a pickup that the two rails' waves leave almost silent).
#[track_caller]
pub(crate) fn assert_covers_worst_input(
    what: &str,
    slack: f64,
    tail: impl Fn(Db) -> Tail,
    mut render: impl FnMut(&[f64]) -> Vec<f64>,
) {
    for floor in [Db::new(-60.0), Db::new(-120.0)] {
        let Tail::Finite(frames) = tail(floor) else {
            panic!("{what}: a finite tail at {floor:?}")
        };
        let frames = frames.get();
        let window = frames / 2 + 1;
        let h = render(&impulse(frames + window + 1));
        assert_tail_covers_worst_input(
            &format!("{what}, {floor:?}"),
            &[h.as_slice()],
            frames,
            floor,
            window,
            |x| vec![render(x)],
        );
        // The least tail that covers every input: the last frame where the sum of the response from
        // it on is above the floor.
        let level = floor.to_amplitude().get();
        let mut sum = 0.0;
        let least = h
            .iter()
            .rposition(|v| {
                sum += v.abs();
                sum > level
            })
            .unwrap_or(0);
        assert!(
            frames as f64 <= slack * least.max(1) as f64,
            "{what}, {floor:?}: the tail {frames} is past {slack} times the least that covers, {least}"
        );
    }
}

/// The frames past which `y` is at most `floor` of `peak`: the last frame above it.
pub(crate) fn rings_to(y: &[f64], peak: f64, floor: Db) -> usize {
    let level = floor.to_amplitude().get() * peak;
    y.iter().rposition(|v| v.abs() > level).unwrap_or(0)
}

/// `string` fed `burst` frames of noise and then silence, in blocks of 480 frames, by `run`: the frames
/// of silence until `at_rest` says it is, which it is not at the burst's end. `None` if it is not within
/// `limit`. Run it under flush-to-zero, as the renderer does.
pub(crate) fn frames_to_rest<S>(
    string: &mut S,
    run: impl Fn(&mut S, &mut [f32]),
    at_rest: impl Fn(&S) -> bool,
    burst: usize,
    limit: usize,
) -> Option<usize> {
    let mut x: Vec<f32> = noise(burst, 21).iter().map(|&v| v as f32).collect();
    run(string, &mut x);
    assert!(!at_rest(string));
    for blocks in 0..=limit / 480 {
        if at_rest(string) {
            return Some(blocks * 480);
        }
        let mut silence = vec![0.0f32; 480];
        run(string, &mut silence);
        assert!(silence.iter().all(|y| y.is_finite()));
    }
    None
}

/// The loss of the published algorithm, the two-point average.
pub(crate) const AVERAGE: StringLoss = StringLoss::Average(DecayStretch::AVERAGE);

/// The default controls with the two-point average, for the tests of the published loop.
pub(crate) const PLAIN_KARPLUS: KarplusStrongControls = KarplusStrongControls {
    loss: AVERAGE,
    ..KarplusStrongControls::DEFAULT
};

/// The same for the two-rail string.
pub(crate) const PLAIN_WAVEGUIDE: WaveguideControls = WaveguideControls {
    loss: AVERAGE,
    ..WaveguideControls::DEFAULT
};

/// The T60 of the partial at `w` radians a frame in `y`, rendered at `rate`, from its amplitude in
/// two Hann windows `len` seconds long that start at `early` and `late` seconds: an exponential
/// decay keeps the same share of itself from one window to the other whatever the window.
pub(crate) fn t60(y: &[f64], w: f64, rate: f64, early: f64, late: f64, len: f64) -> f64 {
    let at = |start: f64| {
        let start = (start * rate) as usize;
        amplitude(&y[start..start + (len * rate) as usize], w)
    };
    let apart = ((late * rate) as usize - (early * rate) as usize) as f64 / rate;
    -60.0 * apart / (20.0 * (at(late) / at(early)).log10())
}
