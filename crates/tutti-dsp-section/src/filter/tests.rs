use super::*;
use crate::testing::run;
use crate::{FirstOrder, SecondOrder};
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{noise, planar};
use tutti_dsp_interpolation::Lerp;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::{Db, Hz, Q, SampleRate};

const RATE: SampleRate = SampleRate::HZ_48000;
const RAMP: Samples = Samples::new(16);

fn lowpass(fc: f64) -> FirstOrder<f64> {
    FirstOrder::lowpass(Hz::new(fc), RATE).unwrap()
}

/// Runs `input` (planar, `channels` wide) through `filter` in blocks of the given lengths, which
/// sum to the signal's frames, and returns the planar output.
fn run_blocks(
    filter: &mut Filter<impl Section<Sample = f64>>,
    channels: ChannelCount,
    input: &[f64],
    cuts: &[usize],
) -> Vec<f64> {
    let frames = input.len() / channels.count();
    assert_eq!(cuts.iter().sum::<usize>(), frames);
    let mut output = vec![0.0; input.len()];
    let mut start = 0;
    for &len in cuts {
        let chunk = |signal: &[f64], c: usize| signal[c * frames + start..][..len].to_vec();
        let x: Vec<f64> = (0..channels.count())
            .flat_map(|c| chunk(input, c))
            .collect();
        let mut y = vec![0.0; x.len()];
        let mut block = Block::new(
            Planes::new(&x, channels).unwrap(),
            PlanesMut::new(&mut y, channels).unwrap(),
        )
        .unwrap();
        filter.process(&mut block).unwrap();
        for c in 0..channels.count() {
            output[c * frames + start..][..len].copy_from_slice(&y[c * len..][..len]);
        }
        start += len;
    }
    output
}

/// A channel through a filter at rest is the section's own `tick` on that channel.
#[test]
fn a_runner_at_rest_runs_each_channel_through_the_section() {
    let section = lowpass(900.0);
    let input = planar(3, 200);
    let mut filter = Filter::new(ChannelCount::from_count(3), section, RAMP);
    let got = run_blocks(&mut filter, ChannelCount::from_count(3), &input, &[200]);
    for c in 0..3 {
        let want = run(&section, &input[c * 200..][..200]);
        assert_eq!(&got[c * 200..][..200], &want[..], "channel {c}");
    }
}

/// Step `k` of an `n`-step ramp is `from.lerp(to, k, n)` for the frames from the retarget on, and the
/// target after; the output is the section ticked with exactly those coefficients.
#[test]
fn a_retarget_moves_the_coefficients_a_step_a_frame_and_lands_on_the_design() {
    let (from, to) = (lowpass(200.0), lowpass(6_000.0));
    let input = planar(1, 40);
    let mut filter = Filter::new(ChannelCount::MONO, from, RAMP);
    filter.retarget(to);
    let got = run_blocks(&mut filter, ChannelCount::MONO, &input, &[40]);
    let mut state = Default::default();
    for (n, &x) in input.iter().enumerate() {
        let coefficients = if n < 16 {
            from.lerp(&to, n as u32 + 1, 16)
        } else {
            to
        };
        let want = coefficients.tick(&mut state, x);
        assert_eq!(got[n], want, "frame {n}");
    }
}

/// The ramp is read in closed form, so the render does not depend on where the blocks are cut.
#[test]
fn the_render_is_the_same_for_any_cut_of_the_blocks() {
    let input = planar(2, 300);
    let stereo = ChannelCount::STEREO;
    let fresh_filter = || {
        let mut r = Filter::new(stereo, lowpass(300.0), RAMP);
        r.retarget(lowpass(7_000.0));
        r
    };
    let whole = run_blocks(&mut fresh_filter(), stereo, &input, &[300]);
    for cuts in [
        &[1usize, 299][..],
        &[7, 5, 100, 188],
        &[16, 16, 268],
        &[150, 150],
        &[299, 1],
    ] {
        let cut = run_blocks(&mut fresh_filter(), stereo, &input, cuts);
        assert_eq!(whole, cut, "{cuts:?}");
    }
}

/// A design sent again while the ramp runs leaves it alone: the retarget every block of a control
/// that has not moved does not stretch the ramp.
#[test]
fn retargeting_the_same_design_does_not_restart_the_ramp() {
    let input = planar(1, 32);
    let fresh_filter = || {
        let mut r = Filter::new(ChannelCount::MONO, lowpass(300.0), RAMP);
        r.retarget(lowpass(7_000.0));
        r
    };
    let mut once = fresh_filter();
    let want = run_blocks(&mut once, ChannelCount::MONO, &input, &[8, 8, 16]);
    let mut again = fresh_filter();
    let mut got = Vec::new();
    for chunk in input.chunks(8).take(2) {
        again.retarget(lowpass(7_000.0));
        got.extend(run_blocks(&mut again, ChannelCount::MONO, chunk, &[8]));
    }
    again.retarget(lowpass(7_000.0));
    got.extend(run_blocks(
        &mut again,
        ChannelCount::MONO,
        &input[16..],
        &[16],
    ));
    assert_eq!(got, want);
}

/// A design with a coefficient that is not finite leaves the ramp and the target as they were
/// (the ramp's guard, not the filter's): the render continues as if it had not been sent.
#[test]
fn a_design_that_is_not_finite_is_ignored() {
    let input = planar(1, 32);
    let fresh_filter = || {
        let mut r = Filter::new(ChannelCount::MONO, lowpass(300.0), RAMP);
        r.retarget(lowpass(7_000.0));
        r
    };
    let want = run_blocks(&mut fresh_filter(), ChannelCount::MONO, &input, &[8, 24]);
    let mut filter = fresh_filter();
    let mut got = run_blocks(&mut filter, ChannelCount::MONO, &input[..8], &[8]);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        filter.retarget(FirstOrder {
            b0: bad,
            ..lowpass(50.0)
        });
        assert_eq!(filter.target(), lowpass(7_000.0), "{bad}");
    }
    got.extend(run_blocks(
        &mut filter,
        ChannelCount::MONO,
        &input[8..],
        &[24],
    ));
    assert_eq!(got, want);
    assert!(got.iter().all(|y| y.is_finite()));
}

/// A filter of a second-order section passes a sine at the gain of its response (Smith, "Frequency
/// Response Analysis"): the steady-state amplitude is `|H|` at that frequency.
#[test]
fn a_sine_comes_out_at_the_gain_of_the_response() {
    let section =
        SecondOrder::<f64>::peaking(Hz::new(1_000.0), Q::new(2.0).unwrap(), Db::new(9.0), RATE)
            .unwrap();
    for f in [250.0, 1_000.0, 3_000.0] {
        let x = tutti_dsp_fixtures::sine(48_000, Hz::new(f), RATE);
        let mut filter = Filter::new(ChannelCount::MONO, section, RAMP);
        let y = run_blocks(&mut filter, ChannelCount::MONO, &x, &[48_000]);
        // The last 24 000 frames hold whole cycles of each frequency: the amplitude is `sqrt(2)`
        // times the root mean square.
        let tail = &y[24_000..];
        let peak = (2.0 * tail.iter().map(|v| v * v).sum::<f64>() / tail.len() as f64).sqrt();
        let want = {
            let h = section.response(Hz::new(f), RATE);
            (h.re * h.re + h.im * h.im).sqrt()
        };
        assert!(
            (peak - want).abs() < 1e-3 * want,
            "{f} Hz: {peak} against {want}"
        );
    }
}

#[test]
fn a_block_of_another_width_is_refused_and_not_processed() {
    let mut filter = Filter::new(ChannelCount::STEREO, lowpass(500.0), RAMP);
    let input = [1.0f64; 8];
    let mut output = [7.0f64; 8];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    let want = BlockMismatch::Input {
        expected: ChannelCount::STEREO,
        found: ChannelCount::MONO,
    };
    assert_eq!(filter.process(&mut block), Err(want));
    assert_eq!(output, [7.0; 8]);

    // A mono filter given a stereo output.
    let mut filter = Filter::new(ChannelCount::MONO, lowpass(500.0), RAMP);
    let mut stereo_out = [7.0f64; 8];
    let mut block = Block::new(
        Planes::new(&input[..4], ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut stereo_out, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    let want = BlockMismatch::Output {
        expected: ChannelCount::MONO,
        found: ChannelCount::STEREO,
    };
    assert_eq!(filter.process(&mut block), Err(want));
    assert_eq!(stereo_out, [7.0; 8]);
}

/// A NaN or an infinity in the input must not latch: the block that carried it is passed on, and
/// after it the recursion is silent, so a block of zeros comes out as a fresh filter's.
fn assert_no_latch<S: Section<Sample = f64>>(section: S) {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let stereo = ChannelCount::STEREO;
        let mut poisoned = Filter::new(stereo, section, RAMP);
        let mut input = planar(2, 64);
        input[10] = bad;
        let first = run_blocks(&mut poisoned, stereo, &input, &[64]);
        assert!(
            first[10..64].iter().any(|y| !y.is_finite()),
            "the block carries it"
        );
        assert!(
            first[64..].iter().all(|y| y.is_finite()),
            "the other channel is clean"
        );
        let zeros = vec![0.0; 128];
        let after = run_blocks(&mut poisoned, stereo, &zeros, &[64]);
        // The channel that took it starts from silence, as a fresh filter's does.
        let fresh = run_blocks(
            &mut Filter::new(stereo, section, RAMP),
            stereo,
            &zeros,
            &[64],
        );
        assert_eq!(after[..64], fresh[..64]);
        // The other keeps its own recursion: the same as a filter that was never poisoned.
        let mut clean_input = planar(2, 64);
        clean_input[10] = 0.5;
        let mut clean = Filter::new(stereo, section, RAMP);
        run_blocks(&mut clean, stereo, &clean_input, &[64]);
        let clean_after = run_blocks(&mut clean, stereo, &zeros, &[64]);
        assert_eq!(after[64..], clean_after[64..]);
    }
}

#[test]
fn a_nan_or_an_infinity_does_not_latch() {
    assert_no_latch(FirstOrder::<f64>::dc_blocker(Hz::new(20.0), RATE).unwrap());
    assert_no_latch(lowpass(1_000.0));
    let q = Q::BUTTERWORTH;
    assert_no_latch(SecondOrder::<f64>::peaking(Hz::new(900.0), q, Db::new(6.0), RATE).unwrap());
    let svf = crate::Svf::<f64>::lowpass(Hz::new(400.0), q, RATE).unwrap();
    assert_no_latch(crate::SvfCoefficients::from(svf));
    assert_no_latch(crate::Cascade::new([lowpass(2_000.0), lowpass(300.0)]));
}

#[test]
fn reset_silences_the_recursion_and_keeps_the_target() {
    let mut filter = Filter::new(ChannelCount::MONO, lowpass(300.0), RAMP);
    let input = planar(1, 50);
    run_blocks(&mut filter, ChannelCount::MONO, &input, &[50]);
    filter.retarget(lowpass(5_000.0));
    filter.reset();
    assert_eq!(filter.target(), lowpass(5_000.0));
    filter.jump_to_target();
    let got = run_blocks(&mut filter, ChannelCount::MONO, &input, &[50]);
    assert_eq!(got, run(&lowpass(5_000.0), &input));
}

#[test]
fn a_runner_has_no_latency_and_the_tail_of_its_target() {
    let mut filter = Filter::new(ChannelCount::MONO, lowpass(300.0), RAMP);
    assert_eq!(filter.latency(), Latency::ZERO);
    let before = filter.tail(TAIL_FLOOR);
    filter.retarget(lowpass(6_000.0));
    filter.jump_to_target();
    assert_eq!(filter.tail(TAIL_FLOOR), lowpass(6_000.0).tail(TAIL_FLOOR));
    assert_ne!(filter.tail(TAIL_FLOOR), before);
    assert_eq!(filter.width(), ChannelCount::MONO);
}

/// Runs `frames` frames of noise through a mono filter over `a`, retargeted between `a` and `b`
/// at the start of every block of `period` frames, the ramp being `period` frames long. Returns
/// the largest absolute output and whether every output frame was finite.
fn alternate<S: Section<Sample = f64>>(a: S, b: S, period: usize, frames: usize) -> (f64, bool) {
    let input = noise(frames, 7);
    let mut filter = Filter::new(ChannelCount::MONO, a, Samples::new(period));
    let (mut peak, mut finite) = (0.0f64, true);
    for (n, x) in input.chunks(period).enumerate() {
        filter.retarget(if n % 2 == 0 { b } else { a });
        let mut y = vec![0.0; x.len()];
        let mut block = Block::new(
            Planes::new(x, ChannelCount::MONO).unwrap(),
            PlanesMut::new(&mut y, ChannelCount::MONO).unwrap(),
        )
        .unwrap();
        filter.process(&mut block).unwrap();
        for v in y {
            finite &= v.is_finite();
            peak = peak.max(v.abs());
        }
    }
    (peak, finite)
}

/// Two designs far apart: the corners, and the `Q` of both.
type Pair = (f64, f64, f64);

const SVF_CASES: [Pair; 4] = [
    (500.0, 2_000.0, 5.0),
    (150.0, 9_000.0, 2.0),
    (150.0, 9_000.0, 5.0),
    (500.0, 2_000.0, 100.0),
];

const PERIODS: [usize; 3] = [2, 4, 8];

fn lowpass_pair<S: Section<Sample = f64>>(
    design: impl Fn(Hz, Q) -> S,
    (lo, hi, q): Pair,
) -> (S, S) {
    let q = Q::new(q).unwrap();
    (design(Hz::new(lo), q), design(Hz::new(hi), q))
}

/// `SvfCoefficients` retargeted every 2, 4 and 8 frames between far-apart lowpass designs, on
/// noise in `-1..1`, stays finite and its output stays under 4. Measured over 50,000 frames the
/// largest output is 1.98 at `Q` 2 and 5 and 3.10 at `Q` 100 (500 to 2000 Hz); 4 leaves a quarter
/// above the largest.
#[test]
fn an_svf_retargeted_every_few_frames_stays_finite_and_bounded() {
    for case in SVF_CASES.into_iter().chain([(150.0, 9_000.0, 100.0)]) {
        let (a, b) = lowpass_pair(
            |f, q| crate::SvfCoefficients::from(crate::Svf::<f64>::lowpass(f, q, RATE).unwrap()),
            case,
        );
        for period in PERIODS {
            let (peak, finite) = alternate(a, b, period, 50_000);
            assert!(finite, "{case:?} every {period} frames");
            assert!(peak < 4.0, "{case:?} every {period} frames: peak {peak}");
        }
    }
}

/// The biquad of the same designs does not: a direct-form section whose coefficients move every
/// few frames diverges, though every blend of the two sets is stable when fixed. At these
/// periods the output is non-finite or past 1e6 (measured: infinity at `Q` 5 every 8 frames and
/// at `Q` 2 every 2, 1.7e133 at `Q` 5 every 4). The signal is a fixed-seed noise and the
/// arithmetic is `f64`, so the figures are the same on every run; the margin is many orders of
/// magnitude, so a last-place difference in a `tan` or `sin` does not change the verdict.
#[test]
fn a_biquad_retargeted_every_few_frames_can_diverge() {
    for (case, period) in [
        ((500.0, 2_000.0, 5.0), 8),
        ((150.0, 9_000.0, 2.0), 2),
        ((150.0, 9_000.0, 5.0), 2),
        ((150.0, 9_000.0, 5.0), 4),
    ] {
        let (a, b) = lowpass_pair(
            |f, q| SecondOrder::<f64>::lowpass(f, q, RATE).unwrap(),
            case,
        );
        let (peak, finite) = alternate(a, b, period, 50_000);
        assert!(
            !finite || peak > 1e6,
            "{case:?} every {period} frames: peak {peak}"
        );
    }
}

/// `design` at rest, run over each tail stimulus followed by silence in `f32`: the ring-out of the
/// design measured, and the figure `Filter::tail` gives at `floor` for it covers it (below the
/// floor from the last frame the tail keeps).
fn assert_tail_covers<S: Section<Sample = f32>>(name: &str, design: S, floor: Db) {
    let asked = Filter::new(ChannelCount::MONO, design, RAMP).tail(floor);
    let Tail::Finite(tail) = asked else {
        panic!("{name}: {asked:?} is not finite");
    };
    for (stimulus, input) in tutti_dsp_fixtures::tail_stimuli(64) {
        let mut x = input.clone();
        x.resize(x.len() + tail.get() + 4_096, 0.0);
        let mut y = vec![0.0f32; x.len()];
        let mut filter = Filter::new(ChannelCount::MONO, design, RAMP);
        let mut block = Block::new(Planes::mono(&x), PlanesMut::mono(&mut y)).unwrap();
        filter.process(&mut block).unwrap();
        tutti_dsp_fixtures::assert_tail_covers(
            &format!("{name}, {stimulus}"),
            &input,
            tail.get(),
            floor,
            &[&y],
        );
    }
    let run = |x: &[f32]| {
        let mut filter = Filter::new(ChannelCount::MONO, design, RAMP);
        let mut y = vec![0.0f32; x.len()];
        let mut block = Block::new(Planes::mono(x), PlanesMut::mono(&mut y)).unwrap();
        filter.process(&mut block).unwrap();
        vec![y]
    };
    let h = run(&tutti_dsp_fixtures::impulse::<f32>(2 * tail.get() + 1)).remove(0);
    tutti_dsp_fixtures::assert_tail_covers_worst_input(
        name,
        &[&h],
        tail.get(),
        floor,
        tail.get(),
        run,
    );
}

/// The tail of a filter at a floor covers what its design rings to that floor, at -60 dB and at
/// -120 dB.
#[test]
fn the_tail_of_a_filter_covers_its_measured_ring_out_at_each_floor() {
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        assert_tail_covers(
            "first order, 200 Hz",
            FirstOrder::<f32>::lowpass(Hz::new(200.0), RATE).unwrap(),
            floor,
        );
        assert_tail_covers(
            "second order, Q 20",
            SecondOrder::<f32>::lowpass(Hz::new(1_000.0), Q::new(20.0).unwrap(), RATE).unwrap(),
            floor,
        );
    }
}

/// A deeper floor gives a longer tail, and the tail follows the target the filter is retargeted
/// to, not the design it was built with.
#[test]
fn a_deeper_floor_rings_longer_and_the_tail_is_the_targets() {
    let mut filter = Filter::new(ChannelCount::MONO, lowpass(6_000.0), RAMP);
    let deep = Db::new(-120.0);
    let (fast, fast_deep) = (filter.tail(TAIL_FLOOR), filter.tail(deep));
    filter.retarget(lowpass(300.0));
    filter.jump_to_target();
    let (slow, slow_deep) = (filter.tail(TAIL_FLOOR), filter.tail(deep));
    assert!(fast.samples() < fast_deep.samples());
    assert!(slow.samples() < slow_deep.samples());
    assert!(fast.samples() < slow.samples());
    assert!(fast_deep.samples() < slow_deep.samples());
}

fn bits(signal: &[f64]) -> Vec<u64> {
    signal.iter().map(|x| x.to_bits()).collect()
}

/// Filtering a buffer in place is `process` over a copy of it, bit for bit: across a retarget
/// that ramps over the blocks, through a block with a NaN in one channel (the channel resets
/// after it, the other is untouched) and a block after it.
#[test]
fn in_place_is_process_over_a_copy_at_a_ramp_and_after_a_nan() {
    let stereo = ChannelCount::STEREO;
    let fresh_filter = || {
        let svf = crate::Svf::<f64>::lowpass(Hz::new(300.0), Q::BUTTERWORTH, RATE).unwrap();
        Filter::new(stereo, crate::SvfCoefficients::from(svf), RAMP)
    };
    let (mut copied, mut in_place) = (fresh_filter(), fresh_filter());
    let targets = [300.0, 4_000.0, 4_000.0, 90.0];
    for (block, &cutoff) in targets.iter().enumerate() {
        let svf = crate::Svf::<f64>::lowpass(Hz::new(cutoff), Q::new(4.0).unwrap(), RATE).unwrap();
        let design = crate::SvfCoefficients::from(svf);
        copied.retarget(design);
        in_place.retarget(design);
        let mut x = noise(2 * 40, 11 + block as u64);
        if block == 2 {
            x[10] = f64::NAN;
            x[40 + 20] = f64::INFINITY;
        }
        let mut expected = vec![0.0; x.len()];
        let mut run = Block::new(
            Planes::new(&x, stereo).unwrap(),
            PlanesMut::new(&mut expected, stereo).unwrap(),
        )
        .unwrap();
        copied.process(&mut run).unwrap();
        let mut got = x.clone();
        in_place
            .process_in_place(&mut PlanesMut::new(&mut got, stereo).unwrap())
            .unwrap();
        assert_eq!(bits(&got), bits(&expected), "block {block}");
    }
}

/// A buffer narrowed with `slice_mut` is filtered over that range alone, and a filter retargeted
/// at the start of every range gives what `process` over `Block::slice_mut` gives.
#[test]
fn in_place_over_a_slice_leaves_the_rest_and_matches_process_over_a_block_slice() {
    let mono = ChannelCount::MONO;
    let x = noise(64, 5);
    let (mut a, mut b) = (
        Filter::new(mono, lowpass(200.0), RAMP),
        Filter::new(mono, lowpass(200.0), RAMP),
    );
    let mut in_place = x.clone();
    let mut copied = vec![0.0; x.len()];
    let mut block = Block::new(
        Planes::new(&x, mono).unwrap(),
        PlanesMut::new(&mut copied, mono).unwrap(),
    )
    .unwrap();
    let mut planes = PlanesMut::new(&mut in_place, mono).unwrap();
    for (start, cutoff) in [(8, 500.0), (24, 3_000.0), (40, 100.0)] {
        a.retarget(lowpass(cutoff));
        b.retarget(lowpass(cutoff));
        a.process_in_place(&mut planes.slice_mut(start..start + 16))
            .unwrap();
        b.process(&mut block.slice_mut(start..start + 16)).unwrap();
    }
    assert_eq!(bits(&in_place[8..56]), bits(&copied[8..56]));
    assert_eq!(bits(&in_place[..8]), bits(&x[..8]));
    assert_eq!(bits(&in_place[56..]), bits(&x[56..]));
}

#[test]
fn in_place_refuses_a_buffer_of_another_width_and_leaves_it() {
    let mut filter = Filter::new(ChannelCount::STEREO, lowpass(300.0), RAMP);
    let x = noise(32, 2);
    let mut got = x.clone();
    let result =
        filter.process_in_place(&mut PlanesMut::new(&mut got, ChannelCount::MONO).unwrap());
    assert_eq!(
        result,
        Err(BlockMismatch::Output {
            expected: ChannelCount::STEREO,
            found: ChannelCount::MONO,
        })
    );
    assert_eq!(bits(&got), bits(&x));
}

thread_local! {
    /// The tails the counting section has worked out on this thread.
    static TAILS_WORKED_OUT: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// A first-order section that counts how often its tail is worked out.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Counting(FirstOrder<f64>);

impl Lerp for Counting {
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self(self.0.lerp(&to.0, k, n))
    }

    fn distance(&self, to: &Self) -> f64 {
        self.0.distance(&to.0)
    }
}

impl Section for Counting {
    type Sample = f64;
    type State = <FirstOrder<f64> as Section>::State;
    const IDENTITY: Self = Self(FirstOrder::<f64>::IDENTITY);

    fn tick(&self, state: &mut Self::State, x: f64) -> f64 {
        self.0.tick(state, x)
    }

    fn is_finite(state: &Self::State) -> bool {
        FirstOrder::<f64>::is_finite(state)
    }

    fn tail(&self, floor: Db) -> Tail {
        TAILS_WORKED_OUT.with(|n| n.set(n.get() + 1));
        self.0.tail(floor)
    }

    fn radius(&self) -> f64 {
        self.0.radius()
    }

    fn weight(&self, s: f64) -> f64 {
        self.0.weight(s)
    }

    fn state_weight(&self, state: &Self::State, s: f64) -> f64 {
        self.0.state_weight(state, s)
    }
}

/// A filter asked for its tail again at the same floor and target works it out once; a new floor
/// or a new target works it out again, and each answer is the design's own.
#[test]
fn the_tail_of_a_target_is_worked_out_once() {
    let worked = || TAILS_WORKED_OUT.with(core::cell::Cell::get);
    let mut filter = Filter::new(ChannelCount::MONO, Counting(lowpass(200.0)), RAMP);
    let first = filter.tail(TAIL_FLOOR);
    for _ in 0..100 {
        assert_eq!(filter.tail(TAIL_FLOOR), first);
    }
    assert_eq!(worked(), 1);
    assert_eq!(first, lowpass(200.0).tail(TAIL_FLOOR));

    let deeper = filter.tail(Db::new(-120.0));
    assert_eq!(deeper, lowpass(200.0).tail(Db::new(-120.0)));
    assert_eq!(worked(), 2);

    // While the ramp is in flight nothing is worked out: the answer is unknown.
    filter.retarget(Counting(lowpass(50.0)));
    assert_eq!(filter.tail(TAIL_FLOOR), Tail::Unknown);
    assert_eq!(worked(), 2);
    // Once it has arrived the answer is the target's, worked out once.
    run_blocks(&mut filter, ChannelCount::MONO, &[1.0; 16], &[16]);
    let slower = filter.tail(TAIL_FLOOR);
    assert_eq!(slower, lowpass(50.0).tail(TAIL_FLOOR));
    assert_ne!(slower, first);
    assert_eq!(worked(), 3);
    assert_eq!(filter.tail(TAIL_FLOOR), slower);
    // The same target again leaves the answer.
    filter.retarget(Counting(lowpass(50.0)));
    assert_eq!(filter.tail(TAIL_FLOOR), slower);
    assert_eq!(worked(), 3);
}

/// `advance` on a filter whose states are zero is a run of silence, bit for bit, with the ramp in
/// flight: the input that follows meets the same coefficients at every frame.
#[test]
fn advance_matches_rendering_silence_with_the_ramp_in_flight() {
    let x = noise(64, 3);
    for skipped in [0usize, 1, 7, 15, 16, 17, 1_000] {
        let mut ran = Filter::new(ChannelCount::MONO, lowpass(200.0), RAMP);
        ran.retarget(lowpass(8_000.0));
        let mut skip = ran.clone();
        for cut in vec![1.0; skipped].chunks(5) {
            run_blocks(
                &mut ran,
                ChannelCount::MONO,
                &vec![0.0; cut.len()],
                &[cut.len()],
            );
        }
        skip.advance(Samples::new(skipped));
        assert_eq!(skip.is_ramping(), ran.is_ramping(), "{skipped}");
        assert_eq!(
            run_blocks(&mut skip, ChannelCount::MONO, &x, &[64]),
            run_blocks(&mut ran, ChannelCount::MONO, &x, &[64]),
            "{skipped}"
        );
    }
}
