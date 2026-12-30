use alloc::vec::Vec;

use num_complex::Complex64;
use tutti_buffers::ChannelIndex;
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{noise, sine};
use tutti_dsp_lti::ResponseError;
use tutti_units::{Db, Hz, Latency, Real, SampleRate, Tail};

use super::*;
use crate::Fir;
use crate::{FirDesign, FirResponse};

fn low_pass() -> Fir {
    FirDesign::new(
        FirResponse::LowPass {
            cutoff: Hz::new(4_000.0),
        },
        Hz::new(1_000.0),
    )
    .design(SampleRate::HZ_48000)
    .unwrap()
}

/// `x` through `filter` in calls of the given lengths, repeated until `x` is used up.
fn run<F: Float>(filter: &mut FirFilter<F>, x: &[F], cuts: &[usize]) -> Vec<F> {
    let mut y = vec![F::ZERO; x.len()];
    let (mut at, mut i) = (0, 0);
    while at < x.len() {
        let end = (at + cuts[i % cuts.len()]).min(x.len());
        let mut block =
            Block::new(Planes::mono(&x[at..end]), PlanesMut::mono(&mut y[at..end])).unwrap();
        filter.process(&mut block).unwrap();
        at = end;
        i += 1;
    }
    y
}

/// The impulse response of a direct-form filter is its taps: the one product at each frame is
/// `h[k] * 1`, summed with zeros, exact in both widths.
#[test]
fn the_impulse_response_is_the_taps() {
    let fir = low_pass();
    let len = fir.taps().len();
    let mut x = vec![0.0f64; len + 20];
    x[0] = 1.0;
    let y = run(
        &mut FirFilter::<f64>::new(ChannelCount::MONO, &fir),
        &x,
        &[len + 20],
    );
    assert_eq!(&y[..len], fir.taps());
    assert!(y[len..].iter().all(|&v| v == 0.0));

    let x: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let y = run(
        &mut FirFilter::<f32>::new(ChannelCount::MONO, &fir),
        &x,
        &[7],
    );
    for (got, &want) in y.iter().zip(fir.taps()) {
        assert_eq!(*got, want as f32);
    }
}

/// Cutting the stream anywhere gives the bits of one call: each output frame sums the same products
/// in the same order, whatever block it falls in, including blocks shorter than the filter.
#[test]
fn the_output_does_not_depend_on_how_the_stream_is_cut() {
    let fir = low_pass();
    let x = noise(1_000, 3);
    let whole = run(
        &mut FirFilter::<f64>::new(ChannelCount::MONO, &fir),
        &x,
        &[1_000],
    );
    for cuts in [
        &[1][..],
        &[7],
        &[64],
        &[1, 2, 3, 500],
        &[fir.taps().len()],
        &[999],
    ] {
        let cut = run(
            &mut FirFilter::<f64>::new(ChannelCount::MONO, &fir),
            &x,
            cuts,
        );
        let same = whole
            .iter()
            .zip(&cut)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "{cuts:?}");
    }
    let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let whole = run(
        &mut FirFilter::<f32>::new(ChannelCount::MONO, &fir),
        &x32,
        &[1_000],
    );
    let cut = run(
        &mut FirFilter::<f32>::new(ChannelCount::MONO, &fir),
        &x32,
        &[5, 31],
    );
    assert!(
        whole
            .iter()
            .zip(&cut)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

/// Linear phase (Smith, *Introduction to Digital Filters*, "Linear Phase Filters"): the response is
/// `A(w) e^(-jw(N-1)/2)` with `A` real, so a sine in the passband comes out as the sine delayed by
/// exactly `(N - 1) / 2` frames and scaled by `A`. `A` is read off the response of the taps.
#[test]
fn a_sine_is_delayed_by_the_group_delay() {
    let fir = low_pass();
    let delay = fir.delay().get();
    let len = fir.taps().len();
    let f = 1_000.0;
    let w = f / 48_000.0 * core::f64::consts::TAU;
    // A(w) = h[c] + 2 sum_{k < c} h[k] cos(w (c - k)), the real amplitude of a symmetric filter.
    let c = delay;
    let amplitude = fir.taps()[c]
        + 2.0
            * (0..c)
                .map(|k| fir.taps()[k] * Real::cos(w * (c - k) as f64))
                .sum::<f64>();
    let x = sine(4 * len, Hz::new(f), SampleRate::HZ_48000);
    let y = run(
        &mut FirFilter::<f64>::new(ChannelCount::MONO, &fir),
        &x,
        &[100],
    );
    // After the filter has filled, y[n] = A x[n - delay].
    for n in len..x.len() {
        assert!(
            (y[n] - amplitude * x[n - delay]).abs() < 1e-12,
            "frame {n}: {} vs {}",
            y[n],
            amplitude * x[n - delay]
        );
    }
    assert_eq!(
        FirFilter::<f64>::new(ChannelCount::MONO, &fir)
            .latency()
            .get()
            .get(),
        delay
    );
}

#[test]
fn the_latency_and_tail_are_the_firs() {
    let fir = low_pass();
    let filter = FirFilter::<f32>::new(ChannelCount::STEREO, &fir);
    assert_eq!(filter.latency(), fir.latency());
    assert_eq!(
        filter.tail(tutti_units::Db::new(-60.0)),
        fir.tail(TAIL_FLOOR)
    );
    assert_eq!(filter.width(), ChannelCount::STEREO);
}

#[test]
fn channels_are_independent() {
    let fir = low_pass();
    let (a, b) = (noise(300, 1), noise(300, 2));
    let mut out = vec![0.0; 600];
    let mut filter = FirFilter::<f64>::new(ChannelCount::STEREO, &fir);
    for (xs, ys) in [(0, 100), (100, 300)] {
        // Two calls per channel pair: the cut is the same for both channels.
        let mut x = a[xs..ys].to_vec();
        x.extend_from_slice(&b[xs..ys]);
        let mut y = vec![0.0; x.len()];
        let mut block = Block::new(
            Planes::new(&x, ChannelCount::STEREO).unwrap(),
            PlanesMut::new(&mut y, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
        filter.process(&mut block).unwrap();
        let n = ys - xs;
        out[xs..ys].copy_from_slice(&y[..n]);
        out[300 + xs..300 + ys].copy_from_slice(&y[n..]);
    }
    let alone = |x: &[f64]| {
        run(
            &mut FirFilter::<f64>::new(ChannelCount::MONO, &fir),
            x,
            &[300],
        )
    };
    assert_eq!(&out[..300], &alone(&a)[..]);
    assert_eq!(&out[300..], &alone(&b)[..]);
}

#[test]
fn a_block_of_another_width_is_refused() {
    let mut filter = FirFilter::<f32>::new(ChannelCount::STEREO, &low_pass());
    let x = [0.5f32; 8];
    let mut y = [0.0f32; 8];
    let mut block = Block::new(Planes::mono(&x), PlanesMut::mono(&mut y)).unwrap();
    assert!(filter.process(&mut block).is_err());
    assert!(y.iter().all(|&v| v == 0.0));
}

#[test]
fn a_reset_silences_the_history_and_keeps_the_taps() {
    let fir = low_pass();
    let mut filter = FirFilter::<f64>::new(ChannelCount::MONO, &fir);
    run(&mut filter, &noise(200, 9), &[50]);
    filter.reset();
    let mut x = vec![0.0; fir.taps().len()];
    x[0] = 1.0;
    assert_eq!(run(&mut filter, &x, &[10]), fir.taps());
}

/// A NaN is passed on to the frames whose sum contains it, `len` of them, and leaves with them:
/// `len` finite frames after it the output is exact silence again.
#[test]
fn a_nan_is_not_latched() {
    let fir = low_pass();
    let len = fir.taps().len();
    let mut filter = FirFilter::<f64>::new(ChannelCount::MONO, &fir);
    let mut x = vec![0.0; 5 + 2 * len];
    x[5] = f64::NAN;
    let y = run(&mut filter, &x, &[32]);
    assert!(y[5..5 + len].iter().all(|v| v.is_nan()));
    assert!(y[..5].iter().all(|&v| v == 0.0));
    assert!(y[5 + len..].iter().all(|&v| v == 0.0));
}

/// The direct sum and the partitioned FFT convolution of the same taps differ only by the
/// transforms' rounding: a few epsilon of the sum of `N` products.
#[cfg(feature = "fft")]
#[test]
fn direct_form_equals_the_convolver_on_the_same_taps() {
    use tutti_units::Samples;

    use crate::{Convolver, PartitionedResponse};

    let fir = low_pass();
    let x = noise(2_000, 4);
    let taps: Vec<f64> = fir.taps().to_vec();
    let response = PartitionedResponse::zero_latency(
        &Planes::mono(&taps),
        SampleRate::HZ_48000,
        Samples::new(64),
    )
    .unwrap();
    let mut convolver =
        Convolver::<f64>::new(ChannelCount::MONO, SampleRate::HZ_48000, &response).unwrap();
    let mut want = vec![0.0; x.len()];
    let mut block = Block::new(Planes::mono(&x), PlanesMut::mono(&mut want)).unwrap();
    convolver.process(&response, &mut block).unwrap();
    let got = run(
        &mut FirFilter::<f64>::new(ChannelCount::MONO, &fir),
        &x,
        &[128],
    );
    for (n, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= 1e-12, "frame {n}: {g} vs {w}");
    }
}

/// An `Lti` of no taps: its output is the empty sum.
struct NoTaps;

impl AsRef<[f64]> for NoTaps {
    fn as_ref(&self) -> &[f64] {
        &[]
    }
}

impl Lti for NoTaps {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }

    fn tail(&self, _floor: Db) -> Tail {
        Tail::None
    }

    fn frequency_response(
        &self,
        output: ChannelIndex,
        frequencies: &[Hz],
        gain: &mut [Complex64],
    ) -> Result<(), ResponseError> {
        self.check_response(output, frequencies, gain)?;
        gain.fill(Complex64::new(0.0, 0.0));
        Ok(())
    }

    fn spectral_radius(&self) -> Option<f64> {
        Some(0.0)
    }

    fn l1_norm(&self) -> Option<f64> {
        Some(0.0)
    }
}

/// A filter of no taps runs and writes silence.
#[test]
fn a_filter_of_no_taps_is_silent() {
    let mut filter = FirFilter::<f32>::new(ChannelCount::MONO, &NoTaps);
    let y = run(&mut filter, &[1.0; 100], &[7]);
    assert_eq!(y, [0.0; 100]);
}

/// Every channel has its own line: sound in either one of a pair keeps the filter from rest.
#[test]
fn sound_in_any_channel_keeps_it_from_rest() {
    let frames = 16;
    for heard in 0..2 {
        let mut filter = FirFilter::<f32>::new(ChannelCount::STEREO, &low_pass());
        assert!(filter.is_at_rest());
        let mut input = vec![0.0; 2 * frames];
        input[heard * frames..(heard + 1) * frames].fill(1.0);
        let mut output = vec![0.0; 2 * frames];
        let mut block = Block::new(
            Planes::new(&input, ChannelCount::STEREO).unwrap(),
            PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
        filter.process(&mut block).unwrap();
        assert!(!filter.is_at_rest(), "channel {heard}");
    }
}
