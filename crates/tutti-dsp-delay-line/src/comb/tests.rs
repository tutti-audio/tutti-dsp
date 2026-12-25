use super::*;
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{assert_tail_covers, assert_tail_covers_worst_input, impulse, planar};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::Db;
use tutti_units::SampleRate;

const STEPS: Samples = Samples::new(16);

fn non_zero(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn bipolar(g: f64) -> Bipolar {
    Bipolar::new(g).unwrap()
}

/// Runs `input` (planar, `width` wide) through `comb` in blocks of the given lengths, which sum to
/// the signal's frames, and returns the planar output.
fn run_blocks(
    comb: &mut Comb<f32>,
    width: ChannelCount,
    input: &[f32],
    cuts: &[usize],
) -> Vec<f32> {
    let frames = input.len() / width.count();
    assert_eq!(cuts.iter().sum::<usize>(), frames);
    let mut output = vec![0.0; input.len()];
    let mut start = 0;
    for &len in cuts {
        let x: Vec<f32> = (0..width.count())
            .flat_map(|c| input[c * frames + start..][..len].to_vec())
            .collect();
        let mut y = vec![0.0; x.len()];
        let mut block = Block::new(
            Planes::new(&x, width).unwrap(),
            PlanesMut::new(&mut y, width).unwrap(),
        )
        .unwrap();
        comb.process(&mut block).unwrap();
        for c in 0..width.count() {
            output[c * frames + start..][..len].copy_from_slice(&y[c * len..][..len]);
        }
        start += len;
    }
    output
}

fn impulse_planar(width: ChannelCount, frames: usize) -> Vec<f32> {
    let mut x = vec![0.0f32; width.count() * frames];
    for c in 0..width.count() {
        x[c * frames] = 1.0;
    }
    x
}

/// A comb runs one filter per channel and takes a new coefficient on every channel: after the
/// ramp has landed, the echoes of a feedback comb are the coefficient set last, `1, g, g^2`.
#[test]
fn a_comb_retargets_every_channel() {
    let width = ChannelCount::STEREO;
    let mut comb = Comb::<f32>::new(width, CombForm::Feedback, non_zero(4), bipolar(0.5), STEPS);
    assert_eq!(comb.delay().get(), 4);
    comb.retarget(bipolar(0.25));
    comb.jump_to_target();
    let y = run_blocks(&mut comb, width, &impulse_planar(width, 16), &[16]);
    for ch in y.chunks(16) {
        assert_eq!((ch[4], ch[8], ch[12]), (1.0, 0.25, 0.0625));
    }
}

/// A coefficient that moves lands in `steps` frames, counted on the stream: the first echo is
/// `1` (the impulse itself) and the echo at `2 D` has the coefficient of its own frame, step `D + 1`
/// of `n`: with `D = 100` of 240 steps from 0.2 to 0.8 it is `0.2 + 0.6 * 101 / 240`, and one past
/// the ramp, `D = 300`, is 0.8.
#[test]
fn a_coefficient_ramps_over_its_steps_counted_on_the_stream() {
    let rate = SampleRate::new(48_000.0).unwrap();
    let steps = Samples::new((0.005 * rate.get()) as usize);
    assert_eq!(steps, Samples::new(240));
    for (d, want) in [(100usize, 0.2 + 0.6 * 101.0 / 240.0), (300, 0.8)] {
        let mut comb = Comb::<f32>::new(
            ChannelCount::MONO,
            CombForm::Feedback,
            non_zero(d),
            bipolar(0.2),
            steps,
        );
        comb.retarget(bipolar(0.8));
        let y = run_blocks(
            &mut comb,
            ChannelCount::MONO,
            &impulse_planar(ChannelCount::MONO, 2 * d + 8),
            &[2 * d + 8],
        );
        let got = f64::from(y[2 * d]);
        assert!((got - want).abs() < 1e-5, "D {d}: {got}, want {want}");
    }
}

/// The render is a function of the stream, not of where its blocks fall: a coefficient in flight
/// gives the same bits in any split, for both forms and with damping.
#[test]
fn any_split_of_the_stream_renders_the_same_bits() {
    let len = 600;
    let width = ChannelCount::STEREO;
    let x: Vec<f32> = planar(2, len).iter().map(|&v| v as f32).collect();
    for form in [CombForm::Feedback, CombForm::Feedforward] {
        let render = |cuts: &[usize]| {
            let mut comb =
                Comb::<f32>::new(width, form, non_zero(23), bipolar(0.2), Samples::new(300));
            comb.retarget_damping(OnePole::from_coefficient(0.6));
            comb.retarget(bipolar(0.8));
            run_blocks(&mut comb, width, &x, cuts)
        };
        let whole = render(&[len]);
        for block in [1usize, 7, 16, 64, 333] {
            let cuts: Vec<usize> = (0..len / block)
                .map(|_| block)
                .chain((len % block != 0).then_some(len % block))
                .collect();
            assert_eq!(render(&cuts), whole, "{form:?}, blocks of {block}");
        }
        assert!(whole.iter().any(|&s| s != 0.0));
    }
}

/// A block of another width is refused and nothing is processed.
#[test]
fn a_block_of_another_width_is_refused() {
    let mut comb = Comb::<f32>::new(
        ChannelCount::STEREO,
        CombForm::Feedback,
        non_zero(4),
        bipolar(0.5),
        STEPS,
    );
    let input = [1.0f32; 8];
    let mut output = [9.0f32; 8];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        comb.process(&mut block),
        Err(BlockMismatch::Input { .. })
    ));
    assert_eq!(output, [9.0; 8]);
}

/// A NaN in one channel does not reach another, and does not latch: one at frame `k` of channel 0,
/// then a block of zeros, gives channel 0 a fresh comb's output bit for bit and leaves channel 1's
/// echoes untouched.
#[test]
fn a_non_finite_input_resets_its_channel_alone() {
    let width = ChannelCount::STEREO;
    let fresh_comb =
        || Comb::<f32>::new(width, CombForm::Feedback, non_zero(5), bipolar(0.7), STEPS);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut comb = fresh_comb();
        let mut first = vec![0.25f32; 2 * 24];
        first[7] = bad;
        run_blocks(&mut comb, width, &first.clone(), &[24]);
        let second = run_blocks(&mut comb, width, &vec![0.0; 2 * 40], &[40]);
        let fresh = run_blocks(&mut fresh_comb(), width, &vec![0.0; 2 * 40], &[40]);
        assert_eq!(
            &second[..40],
            &fresh[..40],
            "{bad}: channel 0 is a fresh comb's"
        );
        // Channel 1 kept the echoes of its own input.
        assert!(second[40..].iter().any(|&s| s != 0.0));
        assert!(second.iter().all(|s| s.is_finite()));
    }
}

/// The declared tail covers the ring-out of both forms for every input of peak 1, as the filter's
/// does (the block runs the same loop), and a feedforward comb's is its delay.
#[test]
fn the_tail_covers_the_ring_out() {
    for (d, g) in [(100usize, 0.9), (7, 0.99), (1, 0.5)] {
        let comb = Comb::<f64>::new(
            ChannelCount::MONO,
            CombForm::Feedback,
            non_zero(d),
            bipolar(g),
            STEPS,
        );
        let Tail::Finite(tail) = comb.tail(TAIL_FLOOR) else {
            panic!("finite");
        };
        let tail = tail.get();
        let own = CombFilter::<f64>::new(CombForm::Feedback, non_zero(d), bipolar(g));
        assert_eq!(own.tail(TAIL_FLOOR), Tail::Finite(Samples::new(tail)));
        let run = |x: &[f64]| {
            let mut comb = comb.clone();
            comb.reset();
            comb.jump_to_target();
            let mut y = vec![0.0; x.len()];
            let mut block = Block::new(
                Planes::new(x, ChannelCount::MONO).unwrap(),
                PlanesMut::new(&mut y, ChannelCount::MONO).unwrap(),
            )
            .unwrap();
            comb.process(&mut block).unwrap();
            vec![y]
        };
        let h = run(&impulse::<f64>(2 * tail + 1)).remove(0);
        let what = format!("D {d} g {g}");
        assert_tail_covers(&what, &[1.0], tail, TAIL_FLOOR, &[&h]);
        assert_tail_covers_worst_input(&what, &[&h], tail, TAIL_FLOOR, tail, run);
    }
    let ff = Comb::<f64>::new(
        ChannelCount::MONO,
        CombForm::Feedforward,
        non_zero(100),
        bipolar(0.9),
        STEPS,
    );
    assert_eq!(ff.tail(TAIL_FLOOR), Tail::Finite(Samples::new(100)));
    assert_eq!(ff.latency(), Latency::ZERO);
}

/// The block's figure is its filter's at whatever floor it is asked.
#[test]
fn the_tail_takes_the_floor_to_its_filters() {
    let comb = Comb::<f64>::new(
        ChannelCount::MONO,
        CombForm::Feedback,
        non_zero(13),
        bipolar(0.9),
        STEPS,
    );
    let own = CombFilter::<f64>::new(CombForm::Feedback, non_zero(13), bipolar(0.9));
    for floor in [-20.0, -120.0].map(Db::new) {
        assert_eq!(comb.tail(floor), own.tail(floor), "{floor:?}");
    }
    assert_ne!(comb.tail(Db::new(-20.0)), comb.tail(Db::new(-120.0)));
}

/// While the coefficient ramps down the loop still runs near the gain it left, so the figure is the
/// longer end of the ramp's: a step fills a comb at 0.99, the coefficient is aimed at 0.1 over 20,000
/// frames, and the ring-out under that ramp stays inside the tail asked as the input stops.
#[test]
fn the_tail_covers_a_coefficient_on_its_way_down() {
    let width = ChannelCount::MONO;
    let mut comb = Comb::<f64>::new(
        width,
        CombForm::Feedback,
        non_zero(50),
        bipolar(0.99),
        Samples::new(20_000),
    );
    let run = |comb: &mut Comb<f64>, x: &[f64]| {
        let mut y = vec![0.0; x.len()];
        let mut block = Block::new(
            Planes::new(x, width).unwrap(),
            PlanesMut::new(&mut y, width).unwrap(),
        )
        .unwrap();
        comb.process(&mut block).unwrap();
        y
    };
    let input = vec![1.0f64; 40_000];
    run(&mut comb, &input);
    comb.retarget(bipolar(0.1));
    let Tail::Finite(tail) = comb.tail(TAIL_FLOOR) else {
        panic!("finite");
    };
    let mut all = vec![0.0; input.len()];
    all.extend(run(&mut comb, &vec![0.0; tail.get() + 40_000]));
    assert_tail_covers("ramping down", &input, tail.get(), TAIL_FLOOR, &[&all]);
}

/// The tail follows `retarget`: aimed higher, the figure is longer at once.
#[test]
fn the_tail_follows_the_target() {
    let mut comb = Comb::<f32>::new(
        ChannelCount::MONO,
        CombForm::Feedback,
        non_zero(100),
        bipolar(0.1),
        STEPS,
    );
    let low = comb.tail(TAIL_FLOOR);
    comb.retarget(bipolar(0.9));
    assert_ne!(comb.tail(TAIL_FLOOR), low);
    let Tail::Finite(a) = low else { panic!() };
    let Tail::Finite(b) = comb.tail(TAIL_FLOOR) else {
        panic!()
    };
    assert!(b > a);
}

/// A stereo comb at the highest gain with the coefficient ramping reaches [`Comb::is_at_rest`] after
/// its input stops, under flush-to-zero, and gives exactly 0 from then on.
#[test]
fn a_comb_reaches_rest_with_its_coefficient_ramping() {
    let width = ChannelCount::STEREO;
    for form in [CombForm::Feedback, CombForm::Feedforward] {
        let mut comb = Comb::<f32>::new(width, form, non_zero(40), bipolar(0.5), STEPS);
        assert!(comb.is_at_rest());
        comb.retarget(bipolar(0.99));
        flush_denormals::with_no_denormals(|| {
            let burst = planar(2, 300);
            let burst: Vec<f32> = burst.iter().map(|&v| v as f32).collect();
            run_blocks(&mut comb, width, &burst, &[100, 200]);
            assert!(!comb.is_at_rest());
            let mut frames = 0;
            while !comb.is_at_rest() {
                assert!(frames < 400_000, "{form:?}: still ringing");
                run_blocks(&mut comb, width, &[0.0f32; 128], &[64]);
                frames += 64;
            }
            let silence = run_blocks(&mut comb, width, &vec![0.0f32; 2 * 256], &[256]);
            assert!(silence.iter().all(|v| v.to_bits() == 0));
        });
    }
}

/// `advance` on a comb at rest is a run of silence, bit for bit, with its coefficient ramping.
#[test]
fn advance_matches_rendering_silence_with_the_coefficient_ramping() {
    let width = ChannelCount::STEREO;
    let x: Vec<f32> = planar(width.count(), 64)
        .iter()
        .map(|&v| v as f32)
        .collect();
    for skipped in [0usize, 1, 7, 15, 16, 17, 1_000] {
        let mut ran = Comb::<f32>::new(width, CombForm::Feedback, non_zero(4), bipolar(0.2), STEPS);
        ran.retarget(bipolar(0.9));
        let mut skip = ran.clone();
        for _ in 0..skipped {
            run_blocks(&mut ran, width, &vec![0.0; width.count()], &[1]);
        }
        skip.advance(Samples::new(skipped));
        assert_eq!(
            run_blocks(&mut skip, width, &x, &[64]),
            run_blocks(&mut ran, width, &x, &[64]),
            "{skipped}"
        );
    }
}

/// The same for the comb: its loop keeps what the higher coefficient built up.
#[test]
fn the_tail_counts_what_an_earlier_higher_coefficient_left_in_the_loops() {
    let mut comb = Comb::<f64>::new(
        ChannelCount::MONO,
        CombForm::Feedback,
        NonZeroUsize::new(100).unwrap(),
        Bipolar::new(0.9).unwrap(),
        Samples::new(16),
    );
    let through = |comb: &mut Comb<f64>, input: &[f64]| {
        let mut output = vec![0.0; input.len()];
        let mut block = Block::new(Planes::mono(input), PlanesMut::mono(&mut output)).unwrap();
        comb.process(&mut block).unwrap();
        output
    };
    through(&mut comb, &vec![1.0; 100_000]);
    comb.retarget(Bipolar::new(0.5).unwrap());
    through(&mut comb, &[1.0; 17]);
    let tail = comb.tail(TAIL_FLOOR).samples().unwrap().get();
    let out = through(&mut comb, &vec![0.0; 4 * tail]);
    let floor = TAIL_FLOOR.to_amplitude().get();
    let last = out
        .iter()
        .rposition(|y| y.abs() > floor)
        .map_or(0, |i| i + 1);
    assert!(last <= tail, "{last} against {tail}");
    through(&mut comb, &vec![0.0; 1_000_000]);
    let fresh = Comb::<f64>::new(
        ChannelCount::MONO,
        CombForm::Feedback,
        NonZeroUsize::new(100).unwrap(),
        Bipolar::new(0.5).unwrap(),
        Samples::new(16),
    );
    assert_eq!(comb.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
    through(&mut comb, &[1.0; 8]);
    assert_eq!(comb.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
}

/// The channels of a comb are independent: each channel of several is a mono comb of that channel,
/// bit for bit, with the coefficient still and ramping, over blocks of odd sizes, through a NaN in
/// one channel and after it.
#[test]
fn each_channel_of_a_comb_is_a_mono_comb() {
    for width in [2, 3, 4, 5, 7, 9] {
        let count = ChannelCount::clamped(width);
        let new =
            |width| Comb::<f32>::new(width, CombForm::Feedback, non_zero(5), bipolar(0.7), STEPS);
        let mut wide = new(count);
        let mut mono = vec![new(ChannelCount::MONO); width];
        for (block, &n) in [1, 33, 300, 7, 65].iter().enumerate() {
            if block == 1 || block == 4 {
                let gain = bipolar(-0.2 * block as f64);
                wide.retarget(gain);
                mono.iter_mut().for_each(|comb| comb.retarget(gain));
            }
            let mut x: Vec<f32> = (0..width * n)
                .map(|i| ((i * 7919 + block) % 200) as f32 / 100.0 - 1.0)
                .collect();
            if block == 2 {
                x[(width - 2) * n + n / 3] = f32::NAN;
            }
            let bits = |y: &[f32]| y.iter().map(|y| y.to_bits()).collect::<Vec<_>>();
            let got = run_blocks(&mut wide, count, &x, &[n]);
            for (c, mono) in mono.iter_mut().enumerate() {
                let range = c * n..(c + 1) * n;
                let alone = run_blocks(mono, ChannelCount::MONO, &x[range.clone()], &[n]);
                assert_eq!(
                    bits(&got[range]),
                    bits(&alone),
                    "channel {c} of {width}, block {block}"
                );
            }
        }
    }
}
