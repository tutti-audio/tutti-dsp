use alloc::vec;
use alloc::vec::Vec;

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::{Db, Hz, Q, SampleRate, Samples, Tail};

use crate::carried::Carried;
use crate::{
    Filter, FirstOrder, ModulatedSvf, ModulatedSvfSignals, OrthogonalAllPass, SecondOrder, Section,
    Series, SeriesFilter, Svf, SvfCoefficients, SvfControls, SvfShape, TptFirstOrder,
};

const RATE: SampleRate = SampleRate::HZ_48000;

fn hz(f: f64) -> Hz {
    Hz::new(f)
}

fn run<S: Section<Sample = f64>>(filter: &mut Filter<S>, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    let mono = ChannelCount::MONO;
    let mut block = Block::new(
        Planes::new(x, mono).unwrap(),
        PlanesMut::new(&mut y, mono).unwrap(),
    )
    .unwrap();
    filter.process(&mut block).unwrap();
    y
}

fn sine(f: f64, peak: f64, frames: usize) -> Vec<f64> {
    (0..frames)
        .map(|i| peak * (core::f64::consts::TAU * f * i as f64 / 48_000.0).sin())
        .collect()
}

/// The frames to the last output over `floor` of `peak`.
fn rung(out: &[f64], floor: Db, peak: f64) -> usize {
    let level = floor.to_amplitude().get() * peak;
    out.iter()
        .rposition(|y| y.abs() > level)
        .map_or(0, |last| last + 1)
}

fn frames(tail: Tail) -> usize {
    match tail {
        Tail::Finite(n) => n.get(),
        Tail::None => 0,
        other => panic!("{other:?}"),
    }
}

/// Feeds `from` a sine at `f`, takes `to`, and asserts the figure covers what rings on: past the
/// design's own where `beyond`, and within `loose` times the ring-out.
fn assert_covers<S: Section<Sample = f64>>(
    name: &str,
    [from, to]: [S; 2],
    f: f64,
    beyond: bool,
    loose: f64,
) {
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        for peak in [1.0, 0.01] {
            let mut filter = Filter::new(ChannelCount::MONO, from, Samples::new(16));
            run(&mut filter, &sine(f, peak, 96_000));
            filter.retarget(to);
            filter.jump_to_target();
            let stated = frames(filter.tail(floor));
            let rung = rung(&run(&mut filter, &vec![0.0; 200_000]), floor, peak);
            let design = frames(to.tail(floor));
            assert!(rung <= stated, "{name} {floor:?}: {rung} against {stated}");
            assert!(
                !beyond || rung > design,
                "{name} {floor:?}: {rung} is within {design}"
            );
            assert!(
                (stated as f64) <= loose * rung.max(design) as f64,
                "{name} {floor:?}: {stated} for {rung}"
            );
        }
    }
}

/// A resonance left in the states rings past the figure of the milder design that follows it.
#[test]
fn the_tail_counts_what_a_resonant_design_left_in_the_states() {
    let svf =
        |f, q| SvfCoefficients::<f64>::from(Svf::lowpass(hz(f), Q::new(q).unwrap(), RATE).unwrap());
    let biquad = |f, q| SecondOrder::lowpass(hz(f), Q::new(q).unwrap(), RATE).unwrap();
    for (from, to, f) in [
        ((100.0, 30.0), (100.0, 0.707), 100.0),
        ((100.0, 30.0), (1_000.0, 0.707), 100.0),
        ((1_000.0, 30.0), (100.0, 0.707), 1_000.0),
        ((2_000.0, 10.0), (2_000.0, 0.5), 2_000.0),
    ] {
        assert_covers("svf", [svf(from.0, from.1), svf(to.0, to.1)], f, true, 1.25);
        assert_covers(
            "biquad",
            [biquad(from.0, from.1), biquad(to.0, to.1)],
            f,
            false,
            2.0,
        );
    }
}

/// The one-pole sections and the all-pass: whatever their states carry is counted.
#[test]
fn the_tail_after_a_change_covers_a_first_order_state() {
    let rate = RATE;
    for (from, to) in [(5.0, 2_000.0), (2_000.0, 50.0)] {
        let tpt = |f| TptFirstOrder::<f64>::lowpass(hz(f), rate).unwrap();
        let first = |f| FirstOrder::<f64>::highpass(hz(f), rate).unwrap();
        let turn = |f| OrthogonalAllPass::<f64>::new(hz(f), rate).unwrap();
        assert_covers("tpt", [tpt(from), tpt(to)], from, false, 3.0);
        assert_covers("first order", [first(from), first(to)], from, false, 3.0);
        assert_covers("all-pass", [turn(from), turn(to)], from, false, 3.0);
    }
}

fn series(q: f64, f: f64) -> Series<SvfCoefficients<f64>> {
    let mut series = Series::with_capacity(4);
    for _ in 0..4 {
        let section = Svf::lowpass(hz(f), Q::new(q).unwrap(), RATE).unwrap();
        series.push(SvfCoefficients::from(section)).unwrap();
    }
    series
}

/// A cascade's states are counted through the sections after each.
#[test]
fn the_tail_counts_what_an_earlier_series_left() {
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        let (from, to) = (series(30.0, 200.0), series(0.707, 200.0));
        let mut filter = SeriesFilter::new(ChannelCount::MONO, &from, Samples::new(16));
        let mono = ChannelCount::MONO;
        let go = |filter: &mut SeriesFilter<SvfCoefficients<f64>>, x: &[f64]| {
            let mut y = vec![0.0; x.len()];
            let mut block = Block::new(
                Planes::new(x, mono).unwrap(),
                PlanesMut::new(&mut y, mono).unwrap(),
            )
            .unwrap();
            filter.process(&mut block).unwrap();
            y
        };
        go(&mut filter, &sine(200.0, 1.0, 96_000));
        filter.retarget(&to).unwrap();
        filter.jump_to_target();
        let stated = frames(filter.tail(floor));
        let rung = rung(&go(&mut filter, &vec![0.0; 100_000]), floor, 1.0);
        let design = frames(to.tail(floor));
        // The cascade's own figure is loose enough to cover at the deeper floor.
        assert!(
            floor != TAIL_FLOOR || rung > design,
            "{floor:?}: {rung} is within {design}"
        );
        assert!(rung <= stated, "{floor:?}: {rung} against {stated}");
        assert!(stated <= 3 * rung, "{floor:?}: {stated} for {rung}");
    }
}

/// The figure from the states is counted from the last sound, so silence does not shorten it; it is
/// the design's again once the states are all 0, and a reset forgets it.
#[test]
fn the_figure_of_an_earlier_design_ends_with_its_states() {
    let svf = |q| {
        SvfCoefficients::<f64>::from(Svf::lowpass(hz(100.0), Q::new(q).unwrap(), RATE).unwrap())
    };
    let (from, to) = (svf(30.0), svf(0.707));
    let fed = |frames_in| {
        let mut filter = Filter::new(ChannelCount::MONO, from, Samples::new(16));
        run(&mut filter, &sine(100.0, 1.0, frames_in));
        filter.retarget(to);
        filter.jump_to_target();
        filter
    };
    let mut filter = fed(96_000);
    let stated = frames(filter.tail(TAIL_FLOOR));
    run(&mut filter, &[0.0; 100]);
    assert_eq!(frames(filter.tail(TAIL_FLOOR)), stated);
    run(&mut filter, &vec![0.0; 100_000]);
    run(&mut filter, &[0.0; 1]);
    assert!(filter.is_at_rest());
    assert_eq!(filter.tail(TAIL_FLOOR), to.tail(TAIL_FLOOR));
    // Input after the rest makes states of the design in force only.
    run(&mut filter, &[1.0; 8]);
    assert_eq!(filter.tail(TAIL_FLOOR), to.tail(TAIL_FLOOR));

    let mut filter = fed(96_000);
    filter.reset();
    assert_eq!(filter.tail(TAIL_FLOOR), to.tail(TAIL_FLOOR));

    // A retarget before any input leaves the states nothing to carry.
    assert_eq!(fed(0).tail(TAIL_FLOOR), to.tail(TAIL_FLOOR));
}

/// Offsets move the coefficients as a retarget does: what the states carry after them is counted.
#[test]
fn the_tail_counts_what_modulation_left_in_the_states() {
    let controls = SvfControls {
        cutoff: hz(100.0),
        q: Q::new(0.707).unwrap(),
        shape: SvfShape::LowPass,
    };
    let mut filter = ModulatedSvf::<f64>::new(ChannelCount::MONO, controls, RATE, Samples::new(16));
    let mono = ChannelCount::MONO;
    let go = |filter: &mut ModulatedSvf<f64>, x: &[f64], q: Option<&[f64]>| {
        let mut y = vec![0.0; x.len()];
        let mut block = Block::new(
            Planes::new(x, mono).unwrap(),
            PlanesMut::new(&mut y, mono).unwrap(),
        )
        .unwrap();
        let still = vec![0.0; x.len()];
        let offsets = |frames| Modulation {
            law: Offset::Linear,
            frames,
        };
        let signals = ModulatedSvfSignals {
            cutoff: offsets(&still),
            q: offsets(q.unwrap_or(&still)),
        };
        filter.process(signals, &mut block).unwrap();
        y
    };
    let x = sine(100.0, 1.0, 96_000);
    go(&mut filter, &x, Some(&vec![29.0; x.len()]));
    go(&mut filter, &[0.0; 16], None);
    let stated = frames(filter.tail(TAIL_FLOOR));
    let rung = rung(&go(&mut filter, &vec![0.0; 100_000], None), TAIL_FLOOR, 1.0);
    let design = frames(SvfCoefficients::<f64>::from(controls.design(RATE)).tail(TAIL_FLOOR));
    assert!(rung > design, "{rung} is within {design}");
    assert!(rung <= stated, "{rung} against {stated}");
}

/// A skipper compares the figure with all the silent frames since the last sound or change, so it is
/// the whole of them: one that goes to sleep where it says leaves nothing over the floor.
#[test]
fn the_tail_after_a_change_is_counted_from_the_last_sound() {
    let biquad = |f, q| SecondOrder::lowpass(hz(f), Q::new(q).unwrap(), RATE).unwrap();
    for db in [-20.0, -60.0] {
        let floor = Db::new(db);
        let mut filter = Filter::new(ChannelCount::MONO, biquad(100.0, 200.0), Samples::new(1));
        run(&mut filter, &sine(100.0, 1.0, 48_000));
        filter.retarget(biquad(105.0, 2.0));
        filter.jump_to_target();
        let mut silent = 0;
        while frames(filter.tail(floor)) > silent {
            run(&mut filter, &[0.0; 64]);
            silent += 64;
        }
        let over = rung(&run(&mut filter, &vec![0.0; 100_000]), floor, 1.0);
        assert_eq!(over, 0, "{floor:?}: asleep at {silent}");
    }
}

/// The figure from the states is counted from them as they are, and the tail from where the input
/// fell silent: the silence in between is added.
#[test]
fn the_figure_from_the_states_is_counted_from_where_the_input_fell_silent() {
    let mut carried = Carried::default();
    carried.block(false, Samples::new(64));
    carried.input(&[1.0_f64; 64]);
    carried.change();
    for _ in 0..5 {
        carried.block(false, Samples::new(64));
        carried.input(&[0.0_f64; 64]);
    }
    let tail = carried.tail(
        Db::new(-60.0),
        |_| Tail::Finite(Samples::new(10)),
        |_| Tail::Finite(Samples::new(500)),
    );
    assert_eq!(tail, Tail::Finite(Samples::new(5 * 64 + 500)));
}
