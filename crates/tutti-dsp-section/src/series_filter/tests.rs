use super::*;
use crate::{Cascade, Filter, FirstOrder, SecondOrder};
use tutti_buffers::Planes;
use tutti_dsp_fixtures::noise;
use tutti_dsp_interpolation::Lerp;
use tutti_units::{Hz, Q, SampleRate};

const RATE: SampleRate = SampleRate::HZ_48000;
const RAMP: Samples = Samples::new(48);

fn low(f: f64) -> SecondOrder<f64> {
    SecondOrder::lowpass(Hz::new(f), Q::new(3.0).unwrap(), RATE).unwrap()
}

fn series<const N: usize>(f: [f64; N], capacity: usize) -> Series<SecondOrder<f64>> {
    let mut series = Series::with_capacity(capacity);
    for f in f {
        series.push(low(f)).unwrap();
    }
    series
}

fn block(filter: &mut SeriesFilter<SecondOrder<f64>>, x: &[f64]) -> Vec<f64> {
    let width = filter.width();
    let mut y = vec![0.0; x.len()];
    let mut block = Block::new(
        Planes::new(x, width).unwrap(),
        PlanesMut::new(&mut y, width).unwrap(),
    )
    .unwrap();
    filter.process(&mut block).unwrap();
    y
}

/// One channel of the ramp worked out here: at frame `f` after a retarget each section is its
/// ends blended `min(f + 1, n) / n` of the way, a section one end lacks being the identity, and a
/// section neither end has keeping no state.
struct Reference {
    from: Vec<SecondOrder<f64>>,
    to: Vec<SecondOrder<f64>>,
    step: u32,
    states: [crate::SecondOrderState<f64>; 8],
}

impl Reference {
    fn now(&self) -> Vec<SecondOrder<f64>> {
        let n = RAMP.get() as u32;
        if self.step >= n {
            return self.to.clone();
        }
        if self.step == 0 {
            return self.from.clone();
        }
        (0..self.from.len().max(self.to.len()))
            .map(|i| {
                let at = |s: &[SecondOrder<f64>]| *s.get(i).unwrap_or(&SecondOrder::IDENTITY);
                at(&self.from).lerp(&at(&self.to), self.step, n)
            })
            .collect()
    }

    fn retarget(&mut self, to: &Series<SecondOrder<f64>>) {
        self.from = self.now();
        self.to = to.as_slice().to_vec();
        self.step = 0;
    }

    fn tick(&mut self, x: f64) -> f64 {
        self.step = self.step.saturating_add(1);
        let sections = self.now();
        let mut y = x;
        for (i, state) in self.states.iter_mut().enumerate() {
            match sections.get(i) {
                Some(section) => y = section.tick(state, y),
                None => *state = Default::default(),
            }
        }
        y
    }
}

/// Designs of 1, 3, 2, 0 and 4 sections, retargeted mid-ramp and after it, in blocks that cut the
/// ramps anywhere, are the blend computed here, bit for bit, in each channel.
#[test]
fn a_ramp_between_series_of_different_lengths_is_the_blend_of_their_sections() {
    let designs = [
        series([500.0], 4),
        series([900.0, 1_700.0, 3_100.0], 4),
        series([200.0, 6_000.0], 4),
        series([], 4),
        series([150.0, 300.0, 600.0, 1_200.0], 4),
        series([4_000.0, 90.0], 4),
    ];
    let mut filter = SeriesFilter::new(ChannelCount::STEREO, &designs[0].clone(), RAMP);
    let start = designs[0].as_slice().to_vec();
    let mut reference = [0, 1].map(|_| Reference {
        from: start.clone(),
        to: start.clone(),
        step: RAMP.get() as u32,
        states: Default::default(),
    });
    let x = noise(2 * 2_000, 4);
    let mut at = 0;
    // The frames of each block: under, at and over the ramp's 48 steps.
    for (i, frames) in [30, 7, 100, 48, 1, 0, 47, 5, 90, 33, 120, 2, 64]
        .into_iter()
        .enumerate()
    {
        let design = &designs[i % designs.len()];
        if *design != *filter.target() {
            filter.retarget(design).unwrap();
            reference.iter_mut().for_each(|r| r.retarget(design));
        }
        // Planar: a channel after the other.
        let mut input = x[at..at + frames].to_vec();
        input.extend_from_slice(&x[2_000 + at..2_000 + at + frames]);
        let got = block(&mut filter, &input);
        for (c, reference) in reference.iter_mut().enumerate() {
            for f in 0..frames {
                let want = reference.tick(input[c * frames + f]);
                assert_eq!(
                    got[c * frames + f],
                    want,
                    "block {i}, channel {c}, frame {f}"
                );
            }
        }
        at += frames;
    }
}

/// Over designs of one count it is a `Filter` over a `Cascade`, bit for bit, through retargets mid
/// ramp; `process_in_place` is `process`.
#[test]
fn a_series_of_one_count_is_a_filter_over_a_cascade() {
    let ends = [[300.0, 700.0, 2_000.0], [5_000.0, 90.0, 400.0]];
    let mut filter = SeriesFilter::new(ChannelCount::MONO, &series(ends[0], 3), RAMP);
    let mut in_place = filter.clone();
    let mut reference = Filter::new(ChannelCount::MONO, Cascade::new(ends[0].map(low)), RAMP);
    let x = noise(600, 8);
    for (i, chunk) in x.chunks(20).enumerate() {
        let end = ends[(i / 2) % 2];
        filter.retarget(&series(end, 3)).unwrap();
        in_place.retarget(&series(end, 3)).unwrap();
        reference.retarget(Cascade::new(end.map(low)));
        let got = block(&mut filter, chunk);
        let mut want = chunk.to_vec();
        reference
            .process_in_place(&mut PlanesMut::new(&mut want, ChannelCount::MONO).unwrap())
            .unwrap();
        let mut same = chunk.to_vec();
        in_place
            .process_in_place(&mut PlanesMut::new(&mut same, ChannelCount::MONO).unwrap())
            .unwrap();
        assert_eq!(got, want, "block {i}");
        assert_eq!(same, want, "block {i} in place");
    }
}

#[test]
fn a_design_past_the_room_is_refused_and_one_that_is_not_finite_is_ignored() {
    let start = series([500.0], 2);
    let mut filter = SeriesFilter::new(ChannelCount::MONO, &start, RAMP);
    assert_eq!(filter.capacity(), 2);
    assert_eq!(
        filter.retarget(&series([1.0e3, 2.0e3, 3.0e3], 3)),
        Err(DesignError::Sections { needed: 3, room: 2 })
    );
    let mut bad = series([900.0], 2);
    bad.push(SecondOrder {
        b0: f64::NAN,
        ..low(900.0)
    })
    .unwrap();
    assert_eq!(filter.retarget(&bad), Ok(()));
    assert_eq!(*filter.target(), start);
    assert!(!filter.is_ramping());
}

#[test]
fn the_tail_is_the_targets_once_the_ramp_has_arrived() {
    let floor = Db::new(-60.0);
    let to = series([100.0, 250.0], 2);
    let mut filter = SeriesFilter::new(ChannelCount::MONO, &series([3_000.0], 2), RAMP);
    assert_eq!(filter.tail(floor), low(3_000.0).tail(floor));
    filter.retarget(&to).unwrap();
    assert_eq!(filter.tail(floor), Tail::Unknown);
    filter.jump_to_target();
    assert_eq!(filter.tail(floor), to.tail(floor));
    assert_ne!(filter.tail(Db::new(-120.0)), to.tail(floor));
    assert_eq!(filter.latency(), Latency::ZERO);
}

#[test]
fn a_nan_does_not_latch_and_reset_returns_to_rest() {
    let design = series([500.0, 900.0], 2);
    let mut filter = SeriesFilter::new(ChannelCount::STEREO, &design, RAMP);
    let mut input = noise(128, 2);
    input[10] = f64::NAN;
    let first = block(&mut filter, &input);
    assert!(first[10..64].iter().all(|y| y.is_nan()));
    assert!(
        first[64..].iter().all(|y| y.is_finite()),
        "the other channel"
    );
    let clean = noise(128, 3);
    let mut fresh = SeriesFilter::new(ChannelCount::STEREO, &design, RAMP);
    assert_eq!(
        block(&mut filter, &clean)[..64],
        block(&mut fresh, &clean)[..64]
    );
    assert!(!filter.is_at_rest());
    filter.reset();
    assert!(filter.is_at_rest());
}

/// `advance` leaves the ramp where running that many frames leaves it.
#[test]
fn advance_is_a_run_over_silence() {
    let mut run = SeriesFilter::new(ChannelCount::MONO, &series([500.0], 3), RAMP);
    run.retarget(&series([900.0, 1_500.0, 2_500.0], 3)).unwrap();
    let mut skipped = run.clone();
    block(&mut run, &[0.0; 31]);
    skipped.advance(Samples::new(31));
    let x = noise(40, 6);
    assert_eq!(block(&mut skipped, &x), block(&mut run, &x));
}

#[test]
fn a_filter_of_no_room_passes_its_input() {
    let empty = Series::<FirstOrder<f64>>::with_capacity(0);
    let mut filter = SeriesFilter::new(ChannelCount::STEREO, &empty, RAMP);
    let mut x = noise(20, 1);
    let want = x.clone();
    filter
        .process_in_place(&mut PlanesMut::new(&mut x, ChannelCount::STEREO).unwrap())
        .unwrap();
    assert_eq!(x, want);
}
