use super::*;
use core::f64::consts::{FRAC_PI_2, PI};
use num_complex::Complex64;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fixtures::sine;
use tutti_dsp_section::Filter;
use tutti_units::{Db, Samples, Tail};

const RATE: SampleRate = SampleRate::HZ_48000;

/// `e^{jw}`.
fn unit(w: f64) -> Complex64 {
    Complex64::new(w.cos(), w.sin())
}

/// A chain's `H(e^{jw}) = prod (z^-2 - a^2) / (1 - a^2 z^-2)`, the closed form of its allpass
/// sections, read from the coefficients and not from the sections.
fn chain(a: &[f64; 4], w: f64) -> Complex64 {
    let z2 = unit(-2.0 * w);
    a.iter()
        .map(|a| (z2 - a * a) / (1.0 - z2 * (a * a)))
        .product()
}

/// The frequencies of `lo..=hi` of the Nyquist frequency, spaced evenly on the logarithm, as
/// radians a frame.
fn grid(lo: f64, hi: f64) -> impl Iterator<Item = f64> {
    (0..=20_000).map(move |k| PI * lo * (hi / lo).powf(f64::from(k) / 20_000.0))
}

/// Both chains have unit magnitude at every frequency, and the second leads the first (on the input
/// one frame late) by 90 degrees to within [`QUADRATURE_ERROR`] over the stated band. The bound is
/// tight: the worst error over the band is within 1% of it, so a stale figure fails.
#[test]
fn the_chains_are_in_quadrature_within_the_stated_error_over_the_stated_band() {
    let mut worst = 0.0f64;
    for w in grid(0.002, 0.998) {
        let (a, b) = (chain(&FIRST, w), chain(&SECOND, w));
        assert!(
            (a.norm_sqr().sqrt() - 1.0).abs() < 1e-12 && (b.norm_sqr().sqrt() - 1.0).abs() < 1e-12
        );
        // The first chain is fed one frame late: `e^{-jw}`.
        let lead = {
            let r = a * unit(-w) / b;
            r.im.atan2(r.re)
        } + FRAC_PI_2;
        worst = worst.max(lead.abs());
        assert!(lead.abs() <= QUADRATURE_ERROR.get(), "w = {w}: {lead} rad");
    }
    assert!(worst > 0.99 * QUADRATURE_ERROR.get(), "worst {worst}");
    let (low, high) = quadrature_band(RATE);
    assert_eq!((low.get(), high.get()), (48.0, 23_952.0));
}

/// The sections of the splitter are the closed form: each chain's response, from the coefficients
/// of its `SecondOrder` sections, is the product above (the in-phase one times the frame of delay).
#[test]
fn the_sections_are_the_allpasses_in_z_squared() {
    let splitter = PhaseSplitter::<f64>::new();
    for w in grid(0.002, 0.998).step_by(500) {
        let f = Hz::new(w * RATE.get() / (2.0 * PI));
        let product = |series: &InPhase<f64>| {
            series
                .as_slice()
                .iter()
                .map(|s| s.response(f, RATE))
                .product::<Complex64>()
        };
        let in_phase = product(&splitter.in_phase);
        let delayed = chain(&FIRST, w) * unit(-w);
        assert!((in_phase - delayed).norm_sqr().sqrt() < 1e-9, "w {w}");
        let quadrature: Complex64 = splitter
            .quadrature
            .as_slice()
            .iter()
            .map(|s| s.response(f, RATE))
            .product();
        assert!(
            (quadrature - chain(&SECOND, w)).norm_sqr().sqrt() < 1e-9,
            "w {w}"
        );
    }
}

/// `x` through `filter`, one mono block.
fn run<S: tutti_dsp_section::Section<Sample = f64>>(filter: &mut Filter<S>, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    let mut block = Block::new(Planes::mono(x), PlanesMut::mono(&mut y)).unwrap();
    filter.process(&mut block).unwrap();
    y
}

/// Run as filters over one sine, the chains' outputs have the input's amplitude and are 90 degrees
/// apart to within the error: the product of the two outputs averages to zero and their powers are
/// equal (a quadrature pair), at a frequency under, in and over the band's middle.
#[test]
fn run_over_a_sine_the_outputs_are_a_quadrature_pair() {
    let splitter = PhaseSplitter::<f64>::new();
    let mut a = Filter::new(ChannelCount::MONO, splitter.in_phase, Samples::new(1));
    let mut b = Filter::new(ChannelCount::MONO, splitter.quadrature, Samples::new(1));
    for f in [100.0, 960.0, 9_600.0, 20_000.0] {
        a.reset();
        b.reset();
        let x = sine(48_000, Hz::new(f), RATE);
        let (ya, yb) = (run(&mut a, &x), run(&mut b, &x));
        // Whole cycles of the sine: a second at 48 kHz holds 100, 960, 9 600 and 20 000 of them.
        let tail = 24_000..48_000;
        let power = |y: &[f64]| y[tail.clone()].iter().map(|v| v * v).sum::<f64>() / 24_000.0;
        let cross = ya[tail.clone()]
            .iter()
            .zip(&yb[tail.clone()])
            .map(|(p, q)| p * q)
            .sum::<f64>()
            / 24_000.0;
        assert!(
            (power(&ya) - 0.5).abs() < 1e-3 && (power(&yb) - 0.5).abs() < 1e-3,
            "{f} Hz"
        );
        // `<I Q> = (1/2) cos(phase)`: a phase of 90 degrees within the error is a cross term under
        // `sin(error) / 2`.
        assert!(
            cross.abs() <= 0.5 * (QUADRATURE_ERROR.get()).sin() + 1e-3,
            "{f} Hz: {cross}"
        );
    }
}

/// The amplitude of the component of `y` at `frequency`, by one DFT bin over whole periods.
fn amplitude(y: &[f64], frequency: f64) -> f64 {
    let w = 2.0 * PI * frequency / RATE.get();
    let (re, im) = y.iter().enumerate().fold((0.0, 0.0), |(re, im), (n, &v)| {
        let a = w * n as f64;
        (re + v * a.cos(), im - v * a.sin())
    });
    2.0 / y.len() as f64 * (re * re + im * im).sqrt()
}

/// The sign: the pair `(I, Q)` is `I - jQ`, so `I cos(Wt) + Q sin(Wt)` shifts a sine at `f` up to
/// `f + W` and `I cos(Wt) - Q sin(Wt)` down to `f - W`, each leaving the other sideband under the
/// quadrature error (about `tan(error / 2)`, 0.0062, in amplitude). The cross term of the other
/// test is the same for either sign; this one fails for the opposite.
#[test]
fn the_pair_shifts_a_sine_up_with_cosine_and_down_with_minus_sine() {
    let splitter = PhaseSplitter::<f64>::new();
    let mut a = Filter::new(ChannelCount::MONO, splitter.in_phase(), Samples::new(1));
    let mut b = Filter::new(ChannelCount::MONO, splitter.quadrature(), Samples::new(1));
    let (f, shift) = (2_000.0, 500.0);
    let x = sine(48_000, Hz::new(f), RATE);
    let (i, q) = (run(&mut a, &x), run(&mut b, &x));
    let steady = 24_000..48_000;
    for (sign, wanted, image) in [(1.0, f + shift, f - shift), (-1.0, f - shift, f + shift)] {
        let shifted: Vec<f64> = steady
            .clone()
            .map(|n| {
                let w = 2.0 * PI * shift * n as f64 / RATE.get();
                i[n] * w.cos() + sign * q[n] * w.sin()
            })
            .collect();
        // The window starts at a whole number of periods of both sidebands.
        assert!(
            (amplitude(&shifted, wanted) - 1.0).abs() < 0.01,
            "sign {sign}: {}",
            amplitude(&shifted, wanted)
        );
        assert!(
            amplitude(&shifted, image) < 0.01,
            "sign {sign}: the image is {}",
            amplitude(&shifted, image)
        );
    }
}

/// Frames of the measured responses: the slowest pole's `-120 dB` is past 12 000 frames, under 20 000.
const MEASURED: usize = 40_000;

/// The chains, by name.
const CHAINS: [&str; 2] = ["in-phase", "quadrature"];

/// `x` through the named chain, in `f64`.
fn through(name: &str, x: &[f64]) -> Vec<f64> {
    let splitter = PhaseSplitter::<f64>::new();
    if name == "quadrature" {
        let mut filter = Filter::new(ChannelCount::MONO, splitter.quadrature, Samples::new(1));
        run(&mut filter, x)
    } else {
        let mut filter = Filter::new(ChannelCount::MONO, splitter.in_phase, Samples::new(1));
        run(&mut filter, x)
    }
}

/// The impulse response of the named chain over [`MEASURED`] frames.
fn response(name: &str) -> Vec<f64> {
    let mut x = vec![0.0; MEASURED];
    x[0] = 1.0;
    through(name, &x)
}

/// The frames the named chain's ring-out takes from an input of peak 1 to fall within `floor`: the
/// most such an input leaves `j` frames after its last is `sum |h[k]|` for `k >= j`, so this is the
/// last `j` where that sum is above `floor`.
fn measured(h: &[f64], floor: Db) -> usize {
    let amplitude = floor.to_amplitude().get();
    let mut sum = 0.0;
    for j in (1..h.len()).rev() {
        sum += h[j].abs();
        if sum > amplitude {
            return j;
        }
    }
    panic!("the floor is above the whole response");
}

fn stated(floor: Db) -> usize {
    PhaseSplitter::<f64>::new()
        .tail(floor)
        .samples()
        .unwrap()
        .get()
}

/// The output `j` frames after the last frame of the input of peak 1 that favours that frame: the
/// signs of `h` reversed, so the output is `sum |h[k]|` for `k >= j`.
fn worst_output(name: &str, h: &[f64], j: usize) -> f64 {
    const LEN: usize = 20_000;
    let x: Vec<f64> = (0..LEN).map(|t| h[LEN - 1 + j - t].signum()).collect();
    let mut padded = x;
    padded.resize(LEN + j, 0.0);
    through(name, &padded)[LEN - 1 + j].abs()
}

/// The stated tail is at or past the measured ring-out of each chain, at `-60` and `-120 dB`: the
/// worst input a peak allows leaves the floor exceeded at the measured frame (so the measurement is a
/// real output) and is under it from the frame after the stated tail. The tail is in frames, the
/// same at 44.1, 48 and 96 kHz.
#[test]
fn the_tail_covers_the_worst_input() {
    for name in CHAINS {
        let h = response(name);
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let amplitude = floor.to_amplitude().get();
            let (stated, measured) = (stated(floor), measured(&h, floor));
            assert!(
                stated >= measured,
                "{name} {floor:?}: {stated} < {measured}"
            );
            assert!(
                worst_output(name, &h, measured) > amplitude,
                "{name} {floor:?}"
            );
            assert!(
                worst_output(name, &h, stated + 1) <= amplitude,
                "{name} {floor:?}"
            );
        }
    }
}

/// The stated tail is within 1.5 times the longer of the two chains' measured ring-outs, so a node
/// that goes idle on it does not wait long.
#[test]
fn the_tail_is_within_one_and_a_half_times_the_measured_ring_out() {
    let responses = CHAINS.map(response);
    for floor in [Db::new(-60.0), Db::new(-120.0)] {
        let longest = responses.iter().map(|h| measured(h, floor)).max().unwrap();
        let stated = stated(floor);
        let ratio = stated as f64 / longest as f64;
        assert!(ratio < 1.5, "{floor:?}: {stated} / {longest} = {ratio}");
    }
}

/// A floor that is NaN has no finite tail.
#[test]
fn a_nan_floor_is_unbounded() {
    let splitter = PhaseSplitter::<f64>::new();
    assert_eq!(splitter.tail(Db::new(f64::NAN)), Tail::Unbounded);
}
