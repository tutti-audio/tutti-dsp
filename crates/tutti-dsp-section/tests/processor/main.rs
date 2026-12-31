//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_processor::{StatefulProcessor, check_stateful_processor};
use tutti_dsp_section::{
    Filter, FirstOrder, ModulatedSvf, ModulatedSvfSignals, SecondOrder, Series, SeriesFilter,
    SvfControls, SvfShape,
};
use tutti_units::{Db, Hz, Q, SampleRate, Samples};

const RATE: SampleRate = SampleRate::HZ_48000;
const FLOOR: Db = Db::new(-90.0);

fn mono<'a>(input: &'a [f32], output: &'a mut [f32]) -> Block<'a, f32> {
    Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length")
}

fn low_pass(cutoff: f64) -> SecondOrder {
    SecondOrder::lowpass(Hz::new(cutoff), Q::new(4.0).unwrap(), RATE).expect("under Nyquist")
}

#[test]
fn filter() {
    check_stateful_processor(
        || Filter::new(ChannelCount::MONO, low_pass(300.0), Samples::new(960)),
        |filter, input, output| filter.process(&mut mono(input, output)).expect("mono"),
    )
    .changes(|filter| filter.retarget(low_pass(3_000.0)))
    .changes_back(|filter| filter.retarget(low_pass(300.0)))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn series_filter() {
    let design = |cutoff: f64| {
        let mut design = Series::with_capacity(2);
        let first = FirstOrder::<f32>::lowpass(Hz::new(cutoff), RATE).expect("under Nyquist");
        for _ in 0..2 {
            design.push(first).expect("room for two");
        }
        design
    };
    check_stateful_processor(
        || SeriesFilter::new(ChannelCount::MONO, &design(200.0), Samples::new(960)),
        |filter, input, output| filter.process(&mut mono(input, output)).expect("mono"),
    )
    .changes(|filter| filter.retarget(&design(2_000.0)).expect("two sections"))
    .changes_back(|filter| filter.retarget(&design(200.0)).expect("two sections"))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn modulated_svf() {
    let controls = |cutoff: f64| SvfControls {
        shape: SvfShape::LowPass,
        cutoff: Hz::new(cutoff),
        q: Q::new(4.0).unwrap(),
    };
    check_stateful_processor(
        || ModulatedSvf::<f32>::new(ChannelCount::MONO, controls(300.0), RATE, Samples::new(960)),
        |filter, input, output| {
            // The signals move nothing while the input is silent, as a runner that skips gives.
            let moves = [500.0f32; 64];
            let zeros = [0.0f32; 64];
            let cutoff = if input.iter().all(|&x| x == 0.0) {
                &zeros
            } else {
                &moves
            };
            let signals = ModulatedSvfSignals {
                cutoff: Modulation {
                    law: Offset::Linear,
                    frames: cutoff,
                },
                q: Modulation {
                    law: Offset::Linear,
                    frames: &zeros[..],
                },
            };
            filter
                .process(signals, &mut mono(input, output))
                .expect("mono");
        },
    )
    .changes(|filter| filter.retarget(controls(3_000.0)))
    .floor(FLOOR)
    .run()
    .unwrap();
}

/// A node that skips calls `advance` alone, and the filter comes to rest by it.
#[test]
fn a_skipped_modulated_svf_comes_to_rest() {
    let controls = SvfControls {
        shape: SvfShape::LowPass,
        cutoff: Hz::new(1_000.0),
        q: Q::new(core::f64::consts::FRAC_1_SQRT_2).unwrap(),
    };
    let mut filter = ModulatedSvf::<f32>::new(ChannelCount::MONO, controls, RATE, Samples::new(16));
    let still = [0.0f32; 64];
    let run = |filter: &mut ModulatedSvf<f32>, level: f32| {
        let (input, mut output) = ([level; 64], [0.0f32; 64]);
        let signal = Modulation {
            law: Offset::Linear,
            frames: &still[..],
        };
        let signals = ModulatedSvfSignals {
            cutoff: signal,
            q: signal,
        };
        filter
            .process(signals, &mut mono(&input, &mut output))
            .expect("mono");
    };
    run(&mut filter, 0.5);
    let tail = filter
        .tail(Db::new(-120.0))
        .samples()
        .expect("a figure")
        .get();
    for _ in 0..tail.div_ceil(64) {
        run(&mut filter, 0.0);
    }
    StatefulProcessor::advance(&mut filter, Samples::new(64 * 4_000));
    assert!(filter.is_at_rest());
}
