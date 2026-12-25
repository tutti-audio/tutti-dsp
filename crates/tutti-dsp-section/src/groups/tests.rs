//! The channels of a runner are independent: at every width it gives each channel what a mono
//! runner gives that channel alone, bit for bit.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fixtures::noise;
use tutti_units::{Hz, Q, SampleRate, Samples};

use crate::{Filter, SecondOrder, Series, SeriesFilter};

const RATE: SampleRate = SampleRate::HZ_48000;
const RAMP: Samples = Samples::new(48);
/// Every group size, alone and after the larger ones.
const WIDTHS: [usize; 6] = [2, 3, 4, 5, 7, 9];
/// Blocks that end inside the ramp, on it and past the frames chosen at a time.
const BLOCKS: [usize; 8] = [1, 7, 33, 5, 64, 129, 3, 71];
/// The blocks that start a ramp; the others run at rest or carry a ramp on.
const RETARGETS: [(usize, f64); 3] = [(1, 4_000.0), (2, 250.0), (5, 900.0)];
/// The block that carries a NaN into one channel and an infinity into another.
const BAD_BLOCK: usize = 4;

fn low(cutoff: f64) -> SecondOrder {
    SecondOrder::lowpass(Hz::new(cutoff), Q::new(3.0).unwrap(), RATE).unwrap()
}

fn series(cutoff: f64, len: usize) -> Series<SecondOrder> {
    let mut series = Series::with_capacity(4);
    for i in 0..len {
        series.push(low(cutoff * (i + 1) as f64)).unwrap();
    }
    series
}

/// Block `b` of `width` planar channels of `n` frames.
fn input(width: usize, n: usize, b: usize) -> Vec<f64> {
    let mut x: Vec<f64> = (0..width)
        .flat_map(|c| noise(n, (100 * b + c + 1) as u64))
        .collect();
    if b == BAD_BLOCK {
        x[(width - 2) * n + n / 3] = f64::NAN;
        x[n / 2] = f64::INFINITY;
    }
    x
}

/// Runs a runner of `width` channels and `width` mono ones over the same blocks, `step` taking a
/// runner, its block number, its input and its width, and compares every channel.
fn assert_each_channel_is_a_mono_runner<R: Clone>(
    what: &str,
    new: impl Fn(ChannelCount) -> R,
    mut step: impl FnMut(&mut R, usize, &[f64], ChannelCount) -> Vec<f64>,
) {
    for width in WIDTHS {
        let count = ChannelCount::clamped(width);
        let mut wide = new(count);
        let mut mono = vec![new(ChannelCount::MONO); width];
        for (b, &n) in BLOCKS.iter().enumerate() {
            let x = input(width, n, b);
            let got = step(&mut wide, b, &x, count);
            for (c, mono) in mono.iter_mut().enumerate() {
                let range = c * n..(c + 1) * n;
                let alone = step(mono, b, &x[range.clone()], ChannelCount::MONO);
                let bits = |y: &[f64]| y.iter().map(|y| y.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&got[range]),
                    bits(&alone),
                    "{what}: channel {c} of {width}, block {b}"
                );
            }
        }
    }
}

fn retarget_of(b: usize) -> Option<f64> {
    RETARGETS
        .iter()
        .find(|(at, _)| *at == b)
        .map(|&(_, cutoff)| cutoff)
}

fn apart(x: &[f64], width: ChannelCount, process: impl FnOnce(&mut Block<'_, f64>)) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    process(
        &mut Block::new(
            Planes::new(x, width).unwrap(),
            PlanesMut::new(&mut y, width).unwrap(),
        )
        .unwrap(),
    );
    y
}

fn filter(width: ChannelCount) -> Filter<SecondOrder> {
    Filter::new(width, low(700.0), RAMP)
}

#[test]
fn each_channel_of_a_filter_is_a_mono_filter() {
    assert_each_channel_is_a_mono_runner("process", filter, |f, b, x, width| {
        if let Some(cutoff) = retarget_of(b) {
            f.retarget(low(cutoff));
        }
        apart(x, width, |block| f.process(block).unwrap())
    });
    assert_each_channel_is_a_mono_runner("in place", filter, |f, b, x, width| {
        if let Some(cutoff) = retarget_of(b) {
            f.retarget(low(cutoff));
        }
        let mut y = x.to_vec();
        f.process_in_place(&mut PlanesMut::new(&mut y, width).unwrap())
            .unwrap();
        y
    });
    assert_each_channel_is_a_mono_runner("choosing", filter, |f, b, x, width| {
        if let Some(cutoff) = retarget_of(b) {
            f.retarget(low(cutoff));
        }
        let other = low(2_000.0);
        apart(x, width, |block| {
            f.process_choosing(block, |i, ramped| if i % 5 == 2 { other } else { ramped })
                .unwrap();
        })
    });
}

#[test]
fn each_channel_of_a_series_filter_is_a_mono_series_filter() {
    let new = |width| SeriesFilter::new(width, &series(700.0, 2), RAMP);
    // The count of sections goes up and down with the retargets.
    let design = |b| retarget_of(b).map(|cutoff| series(cutoff, 1 + b % 3));
    assert_each_channel_is_a_mono_runner("process", new, |f, b, x, width| {
        if let Some(design) = design(b) {
            f.retarget(&design).unwrap();
        }
        apart(x, width, |block| f.process(block).unwrap())
    });
    assert_each_channel_is_a_mono_runner("in place", new, |f, b, x, width| {
        if let Some(design) = design(b) {
            f.retarget(&design).unwrap();
        }
        let mut y = x.to_vec();
        f.process_in_place(&mut PlanesMut::new(&mut y, width).unwrap())
            .unwrap();
        y
    });
}
