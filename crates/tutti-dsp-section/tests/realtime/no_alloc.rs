//! A pole steps per sample without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_section::{OnePole, OnePoleState};
use tutti_units::{SampleRate, Seconds};

#[test]
fn smoothing_steps_without_allocating() {
    let pole = OnePole::<f32>::from_time_constant(Some(Seconds::new(0.01)), SampleRate::HZ_48000);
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
        Filter, FirstOrder, Parallel, SecondOrder, Series, SeriesFilter, Svf, SvfCoefficients,
    };
    use tutti_units::{Db, Hz, Q, SampleRate, Samples};

    const FRAMES: usize = 64;
    const RATE: SampleRate = SampleRate::HZ_48000;

    /// A filter processes, retargets, resets after a NaN and reports its tail without allocating.
    #[test]
    fn a_runner_processes_and_retargets_without_allocating() {
        let q = Q::BUTTERWORTH;
        let low = SecondOrder::lowpass(Hz::new(300.0), q, RATE).unwrap();
        let high = SecondOrder::highpass(Hz::new(6_000.0), q, RATE).unwrap();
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
                let _ = filter.tail(Db::new(-60.0));
            }
        });
        assert!(output[..FRAMES].iter().all(|y| y.is_finite()));
    }

    /// A filter and a series filter of seven channels, which run in groups of four, two and one,
    /// process and choose without allocating.
    #[test]
    fn groups_of_channels_run_without_allocating() {
        let seven = ChannelCount::from_count(7);
        let low = SecondOrder::lowpass(Hz::new(300.0), Q::BUTTERWORTH, RATE).unwrap();
        let high = SecondOrder::highpass(Hz::new(6_000.0), Q::BUTTERWORTH, RATE).unwrap();
        let mut filter = Filter::new(seven, low, Samples::new(16));
        let mut series = Series::with_capacity(2);
        series.push(low).unwrap();
        let mut cascade = SeriesFilter::new(seven, &series, Samples::new(16));
        series.push(high).unwrap();
        let input = [0.25f32; 7 * FRAMES];
        let mut output = [0.0f32; 7 * FRAMES];
        assert_no_alloc(|| {
            filter.retarget(high);
            cascade.retarget(&series).unwrap();
            let mut block = Block::new(
                Planes::new(&input, seven).unwrap(),
                PlanesMut::new(&mut output, seven).unwrap(),
            )
            .unwrap();
            filter.process(&mut block).unwrap();
            filter
                .process_choosing(&mut block, |_, ramped| ramped)
                .unwrap();
            cascade.process(&mut block).unwrap();
        });
        assert!(output[7 * FRAMES - 1] != 0.0);
    }

    /// A filter processes a buffer in place, over a slice of it, retargeting every few frames,
    /// without allocating.
    #[test]
    fn a_runner_processes_in_place_without_allocating() {
        let low = SecondOrder::lowpass(Hz::new(300.0), Q::BUTTERWORTH, RATE).unwrap();
        let high = SecondOrder::highpass(Hz::new(6_000.0), Q::BUTTERWORTH, RATE).unwrap();
        let mut filter = Filter::new(ChannelCount::STEREO, low, Samples::new(16));
        let mut buffer = [0.25f32; 2 * FRAMES];
        buffer[FRAMES + 3] = f32::NAN;
        assert_no_alloc(|| {
            for round in 0..200 {
                let mut planes = PlanesMut::new(&mut buffer, ChannelCount::STEREO).unwrap();
                for start in (0..FRAMES).step_by(16) {
                    filter.retarget(if (round + start) % 2 == 0 { high } else { low });
                    filter
                        .process_in_place(&mut planes.slice_mut(start..start + 16))
                        .unwrap();
                }
            }
        });
    }

    /// The sections of a series and of a parallel run inside a filter without allocating.
    #[test]
    fn composed_sections_run_without_allocating() {
        let rate = RATE;
        let mut series = Series::<FirstOrder<f32>>::with_capacity(3);
        series
            .push(FirstOrder::highpass(Hz::new(80.0), rate).unwrap())
            .unwrap();
        series
            .push(FirstOrder::low_shelf(Hz::new(500.0), Db::new(4.0), rate).unwrap())
            .unwrap();
        let mut modes = Parallel::<SecondOrder, 2>::new();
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
        let mut a = SeriesFilter::new(ChannelCount::MONO, &series, Samples::new(16));
        let shelf = series.clone();
        series
            .push(FirstOrder::lowpass(Hz::new(9_000.0), rate).unwrap())
            .unwrap();
        let mut b = Filter::new(ChannelCount::MONO, modes, Samples::new(16));
        let input = [0.5f32; FRAMES];
        let (mut out_a, mut out_b, mut out_c) =
            ([0.0f32; FRAMES], [0.0f32; FRAMES], [0.0f32; FRAMES]);
        assert_no_alloc(|| {
            for round in 0..100 {
                // Ramps between two and three sections, mid-ramp retargets included.
                a.retarget(if round % 2 == 0 { &series } else { &shelf })
                    .unwrap();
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

    /// The methods the other tests leave out run without allocating or freeing: the designs, the
    /// reads of a section, the all-pass, the free functions and the filter's own setup calls
    /// other than `new` (which allocates and is documented to).
    #[test]
    fn the_remaining_methods_run_without_allocating() {
        use num_complex::Complex64;
        use tutti_dsp_interpolation::Lerp;
        use tutti_dsp_section::{
            Decay, OnePole, OrthogonalAllPass, OrthogonalAllPassState, Section, SvfParts, prewarp,
            ring,
        };
        use tutti_units::{Seconds, Tail};

        let rate = RATE;
        let mut series = Series::<FirstOrder<f32>>::with_capacity(3);
        series
            .push(FirstOrder::highpass(Hz::new(80.0), rate).unwrap())
            .unwrap();
        let mut modes = Parallel::<SecondOrder, 2>::new();
        modes
            .push(SecondOrder::resonator(Hz::new(300.0), 0.99, rate).unwrap())
            .unwrap();
        let svf = SvfCoefficients::from(
            Svf::<f32>::peaking(Hz::new(900.0), Q::BUTTERWORTH, Db::new(6.0), rate).unwrap(),
        );
        let mut filter = Filter::new(ChannelCount::MONO, svf, Samples::new(16));
        let mut state = OrthogonalAllPassState::<f32>::default();
        let mut checksum = 0.0f64;
        assert_no_alloc(|| {
            for round in 0..100 {
                let f = Hz::new(100.0 + 10.0 * f64::from(round));
                checksum += FirstOrder::<f32>::lowpass(f, rate)
                    .unwrap()
                    .spectral_radius();
                checksum += FirstOrder::<f32>::high_shelf(f, Db::new(3.0), rate)
                    .unwrap()
                    .response(f, rate)
                    .re;
                checksum += f64::from(FirstOrder::<f32>::dc_blocker(f, rate).unwrap().pole());
                checksum += SecondOrder::notch(f, Q::BUTTERWORTH, rate).unwrap().poles()[0].re;
                checksum += SecondOrder::low_shelf(f, Q::BUTTERWORTH, Db::new(3.0), rate)
                    .unwrap()
                    .spectral_radius();
                let design = Svf::<f32>::bandpass(f, Q::BUTTERWORTH, rate).unwrap();
                checksum += design.spectral_radius() + design.response(f, rate).re;
                let parts = SvfParts {
                    g: prewarp(f, rate).unwrap(),
                    k: 0.5,
                    m0: 0.0,
                    m1: 0.0,
                    m2: 1.0,
                };
                checksum += Svf::<f32>::from_parts(parts).unwrap().poles()[0].re;
                // A refusal is a value, not an allocation.
                assert!(Svf::<f32>::from_parts(SvfParts { k: 0.0, ..parts }).is_err());
                let allpass = OrthogonalAllPass::<f32>::new(f, rate).unwrap();
                checksum += f64::from(allpass.tick(&mut state, 0.5));
                checksum += allpass.spectral_radius();
                let blended = allpass.lerp(
                    &OrthogonalAllPass::new(Hz::new(5_000.0), rate).unwrap(),
                    3,
                    8,
                );
                checksum += blended.distance(&allpass);
                assert_ne!(allpass.tail(Db::new(-60.0)), Tail::None);
                checksum += series.weight(1.0) + series.radius() + series.head();
                checksum += modes.distance(&Parallel::new());
                let _ = (series.tail(Db::new(-60.0)), modes.tail(Db::new(-60.0)));
                series.push(FirstOrder::lowpass(f, rate).unwrap()).unwrap();
                let _ = series.tail(Db::new(-120.0));
                series.clear();
                series
                    .push(FirstOrder::highpass(Hz::new(80.0), rate).unwrap())
                    .unwrap();
                let _ = (svf.tail(Db::new(-60.0)), svf.tail(Db::new(-120.0)));
                filter.retarget(svf);
                filter.jump_to_target();
                filter.reset();
                let _ = (
                    filter.tail(Db::new(-120.0)),
                    filter.latency(),
                    filter.target(),
                );
                checksum += ring(0.5 + f64::from(round) * 0.004, Db::new(-60.0)).get();
                let _ = Decay::second_order(0.1, 0.2, 0.1, -1.5, 0.7).tail(Db::new(-60.0));
                let _ =
                    Decay::rational(&[1.0, 0.5], &[Complex64::new(0.9, 0.1)]).tail(Db::new(-60.0));
                let step = OnePole::<f32>::from_cutoff(f, rate);
                let _ = (step.coefficient(), step.decay());
                let _ = OnePole::<f32>::from_time_constant(Some(Seconds::new(0.01)), rate);
            }
        });
        assert!(checksum.is_finite());
    }
}

/// A cutoff moved every sample (the gain, the redesign, the conversion and the tick) allocates and
/// frees nothing.
#[test]
fn a_per_sample_svf_retarget_runs_without_allocating() {
    use tutti_dsp_section::{IntegratorGain, Svf, SvfCoefficients, SvfState};
    use tutti_units::{Hz, Q};

    let rate = SampleRate::HZ_48000;
    let svf = Svf::<f32>::lowpass(Hz::new(1_000.0), Q::BUTTERWORTH, rate).unwrap();
    let mut state = SvfState::default();
    let mut last = 0.0f32;
    assert_no_alloc(|| {
        for n in 0..1_000 {
            let cutoff = Hz::new(if n % 2 == 0 { 100.0 } else { 9_000.0 });
            let g = IntegratorGain::from_cutoff(cutoff, rate).unwrap();
            let coefficients = SvfCoefficients::from(svf.with_integrator_gain(g));
            last = coefficients.tick(&mut state, 0.5);
        }
    });
    assert!(last.is_finite());
}

mod modulated {
    use assert_no_alloc::assert_no_alloc;
    use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
    use tutti_dsp_interpolation::{Modulation, Offset};
    use tutti_dsp_section::{ModulatedSvf, ModulatedSvfSignals, SvfControls, SvfShape};
    use tutti_units::{Db, Hz, Q, SampleRate, Samples};

    const FRAMES: usize = 256;

    /// A modulated filter renders with and without offsets, retargets, advances and reports its
    /// tail without allocating.
    #[test]
    fn a_modulated_filter_runs_without_allocating() {
        let controls = |cutoff: f64| SvfControls {
            shape: SvfShape::Peaking { gain: Db::new(6.0) },
            cutoff: Hz::new(cutoff),
            q: Q::BUTTERWORTH,
        };
        let mut filter = ModulatedSvf::<f32>::new(
            ChannelCount::STEREO,
            controls(300.0),
            SampleRate::HZ_48000,
            Samples::new(16),
        );
        let input = [0.25f32; 2 * FRAMES];
        let mut output = [0.0f32; 2 * FRAMES];
        let moving: [f32; FRAMES] = core::array::from_fn(|i| (i % 32) as f32 * 0.05);
        let still = [0.0f32; FRAMES];
        assert_no_alloc(|| {
            for round in 0..50 {
                filter.retarget(controls(if round % 2 == 0 { 3_000.0 } else { 300.0 }));
                let offsets = if round % 3 == 0 { &still } else { &moving };
                let signals = ModulatedSvfSignals {
                    cutoff: Modulation {
                        law: Offset::Octaves,
                        frames: offsets,
                    },
                    q: Modulation {
                        law: Offset::Linear,
                        frames: &still,
                    },
                };
                let mut block = Block::new(
                    Planes::new(&input, ChannelCount::STEREO).unwrap(),
                    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
                filter.process(signals, &mut block).unwrap();
                filter.advance(Samples::new(5));
                let _ = filter.tail(Db::new(-60.0));
            }
        });
        assert!(output.iter().all(|y| y.is_finite()));
    }
}
