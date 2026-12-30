//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_processor::check_stateful_processor;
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
