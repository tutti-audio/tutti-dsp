//! A pole steps per sample without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_section::{OnePole, OnePoleState};
use tutti_units::{SampleRate, Seconds};

#[test]
fn smoothing_steps_without_allocating() {
    let pole = OnePole::<f32>::from_time_constant(Seconds::new(0.01), SampleRate::HZ_48000);
    let mut smoothed = OnePoleState::ZERO;
    assert_no_alloc(|| {
        for i in 0..10_000 {
            let target = if (i / 500) % 2 == 0 { 1.0 } else { 0.0 };
            pole.step(&mut smoothed, target);
        }
    });
    assert!(smoothed.get() > 0.0);
}

mod filter {
    use assert_no_alloc::assert_no_alloc;
    use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
    use tutti_dsp_section::{
        Filter, FirstOrder, Parallel, SecondOrder, Series, Svf, SvfCoefficients,
    };
    use tutti_units::{Db, Hz, Q, SampleRate, Samples};

    const FRAMES: usize = 64;
    const RATE: SampleRate = SampleRate::HZ_48000;

    /// A filter processes, retargets, resets after a NaN and reports its tail without allocating.
    #[test]
    fn a_runner_processes_and_retargets_without_allocating() {
        let q = Q::BUTTERWORTH;
        let low = SecondOrder::<f32>::lowpass(Hz::new(300.0), q, RATE).unwrap();
        let high = SecondOrder::<f32>::highpass(Hz::new(6_000.0), q, RATE).unwrap();
        let mut filter = Filter::new(ChannelCount::STEREO, low, Samples::new(16));
        let mut input = [0.25f32; 2 * FRAMES];
        input[FRAMES + 3] = f32::NAN;
        let mut output = [0.0f32; 2 * FRAMES];
        assert_no_alloc(|| {
            for round in 0..200 {
                filter.retarget(if round % 2 == 0 { high } else { low });
                let mut block = Block::new(
                    Planes::new(&input, ChannelCount::STEREO).unwrap(),
                    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
                filter.process(&mut block).unwrap();
                let _ = filter.tail();
            }
        });
        assert!(output[..FRAMES].iter().all(|y| y.is_finite()));
    }

    /// The sections of a series and of a parallel run inside a filter without allocating.
    #[test]
    fn composed_sections_run_without_allocating() {
        let rate = RATE;
        let mut series = Series::<FirstOrder<f32>, 3>::new();
        series
            .push(FirstOrder::highpass(Hz::new(80.0), rate).unwrap())
            .unwrap();
        series
            .push(FirstOrder::low_shelf(Hz::new(500.0), Db::new(4.0), rate).unwrap())
            .unwrap();
        let mut modes = Parallel::<SecondOrder<f32>, 2>::new();
        modes
            .push(SecondOrder::resonator(Hz::new(300.0), 0.99, rate).unwrap())
            .unwrap();
        let svf =
            Svf::<f32>::low_shelf(Hz::new(120.0), Q::BUTTERWORTH, Db::new(5.0), rate).unwrap();
        let mut c = Filter::new(
            ChannelCount::MONO,
            SvfCoefficients::from(svf),
            Samples::new(16),
        );
        let mut a = Filter::new(ChannelCount::MONO, series, Samples::new(16));
        let mut b = Filter::new(ChannelCount::MONO, modes, Samples::new(16));
        let input = [0.5f32; FRAMES];
        let (mut out_a, mut out_b, mut out_c) =
            ([0.0f32; FRAMES], [0.0f32; FRAMES], [0.0f32; FRAMES]);
        assert_no_alloc(|| {
            for _ in 0..100 {
                let mut block =
                    Block::new(Planes::mono(&input), PlanesMut::mono(&mut out_a)).unwrap();
                a.process(&mut block).unwrap();
                let mut block =
                    Block::new(Planes::mono(&input), PlanesMut::mono(&mut out_b)).unwrap();
                b.process(&mut block).unwrap();
                let mut block =
                    Block::new(Planes::mono(&input), PlanesMut::mono(&mut out_c)).unwrap();
                c.process(&mut block).unwrap();
            }
        });
        assert!(
            [out_a, out_b, out_c]
                .iter()
                .all(|o| o[FRAMES - 1].is_finite())
        );
    }
}
