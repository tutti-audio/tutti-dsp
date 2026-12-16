//! The helpers the tests of this crate share.

use alloc::vec::Vec;
use num_complex::Complex64;
use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_units::{Drive, Hz, Real, Resonance, SampleRate};

use crate::{LadderControls, LadderSaturation, LadderType};

pub(crate) const RATE: SampleRate = SampleRate::HZ_48000;

/// Controls at `cutoff` and `resonance`, unity drive.
pub(crate) fn controls(
    ty: LadderType,
    cutoff: f64,
    resonance: f64,
    saturation: LadderSaturation,
) -> LadderControls {
    LadderControls {
        ty,
        cutoff: Hz::new(cutoff),
        resonance: Resonance::new(resonance).unwrap(),
        drive: Drive::UNITY,
        saturation,
    }
}

/// Renders the planar `input` of `width` channels through `process`, `cut` frames at a time (the
/// last block may be shorter), and returns the planar output.
pub(crate) fn render<F: Float>(
    width: ChannelCount,
    input: &[F],
    cut: usize,
    mut process: impl FnMut(&mut Block<'_, F>) -> Result<(), BlockMismatch>,
) -> Vec<F> {
    let channels = width.count();
    let frames = input.len() / channels;
    let mut output = alloc::vec![F::ZERO; input.len()];
    let mut start = 0;
    while start < frames {
        let n = cut.min(frames - start);
        let block_in: Vec<F> = (0..channels)
            .flat_map(|c| {
                input[c * frames + start..c * frames + start + n]
                    .iter()
                    .copied()
            })
            .collect();
        let mut block_out = alloc::vec![F::ZERO; n * channels];
        let mut block = Block::new(
            Planes::new(&block_in, width).unwrap(),
            PlanesMut::new(&mut block_out, width).unwrap(),
        )
        .unwrap();
        process(&mut block).unwrap();
        for c in 0..channels {
            output[c * frames + start..c * frames + start + n]
                .copy_from_slice(&block_out[c * n..(c + 1) * n]);
        }
        start += n;
    }
    output
}

/// The analog ladder `1 / ((1 + s)^4 + k)` and its taps at `s = j tan(pi f / fs) / tan(pi fc / fs)`:
/// the bilinear transform with its corner prewarped at the cutoff (Zavalishin, section 3.8 and
/// chapter 5), times `drive`. With `L = 1 / (1 + s)` and `u = (1 + s)^4 / ((1 + s)^4 + k)` the taps are `L^2
/// u`, `L^4 u`, `(1 - L)^2 u` and `(1 - L)^4 u`.
pub(crate) fn analog(
    ty: LadderType,
    cutoff: f64,
    resonance: f64,
    drive: f64,
    f: f64,
    rate: SampleRate,
) -> Complex64 {
    let warp = |hz: f64| <f64 as Real>::tan(core::f64::consts::PI * hz / rate.get());
    let s = Complex64::new(0.0, warp(f) / warp(cutoff));
    let p = Complex64::new(1.0, 0.0) + s;
    let p2 = p * p;
    let den = p2 * p2 + 4.0 * resonance;
    let h = match ty {
        LadderType::LP12 => p2 / den,
        LadderType::LP24 => Complex64::new(1.0, 0.0) / den,
        LadderType::HP12 => (s * s) * p2 / den,
        LadderType::HP24 => (s * s) * (s * s) / den,
    };
    h * drive
}

/// The complex amplitude of the `hz` component of `y`: `2 / N sum y[n] e^(-j w n)` over `y`, whole
/// periods of `hz` (a unit sine at phase 0 reads `(0, -1)`).
pub(crate) fn lock_in(y: &[f64], hz: f64, rate: SampleRate) -> Complex64 {
    let w = core::f64::consts::TAU * hz / rate.get();
    let (mut re, mut im) = (0.0, 0.0);
    for (n, &v) in y.iter().enumerate() {
        re += v * <f64 as Real>::cos(w * n as f64);
        im -= v * <f64 as Real>::sin(w * n as f64);
    }
    Complex64::new(re, im) * (2.0 / y.len() as f64)
}

/// The modulus of `z`.
pub(crate) fn magnitude(z: Complex64) -> f64 {
    <f64 as Real>::sqrt(z.norm_sqr())
}
