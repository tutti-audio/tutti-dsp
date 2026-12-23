//! A cascade is designed, narrowed and run without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_recursive_design::{Butterworth, FilterType, Order};
use tutti_dsp_section::{Section, Series, SeriesFilter};
use tutti_units::{Hz, SampleRate, Samples, Tail};

const FRAMES: usize = 64;
const RATE: SampleRate = SampleRate::HZ_48000;

fn process<S: Section<Sample = f32>>(
    filter: &mut SeriesFilter<S>,
    input: &[f32],
    output: &mut [f32],
) {
    let mut block = Block::new(
        Planes::new(input, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(output, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    filter.process(&mut block).unwrap();
}

/// A design is plain data: remaking it for each block, narrowing it to both forms and running it in
/// a filter that ramps to it allocates nothing, and a NaN in the block is dropped with the state.
#[test]
fn a_design_remade_every_block_runs_without_allocating() {
    let butterworth = Butterworth::new(FilterType::LowPass, Order::new(8).unwrap());
    let first = butterworth.design(Hz::new(500.0), RATE).unwrap();
    let mut svf = Series::with_capacity(4);
    let mut second_order = Series::with_capacity(4);
    first.to_svf_into::<f32>(&mut svf).unwrap();
    first
        .to_second_order_into::<f32>(&mut second_order)
        .unwrap();
    let mut state_variable = SeriesFilter::new(ChannelCount::STEREO, &svf, Samples::new(16));
    let mut direct = SeriesFilter::new(ChannelCount::STEREO, &second_order, Samples::new(16));
    let mut input = [0.25f32; 2 * FRAMES];
    input[FRAMES + 3] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..100 {
            let sos = butterworth
                .design(Hz::new(300.0 + 20.0 * f64::from(round)), RATE)
                .unwrap();
            sos.to_svf_into(&mut svf).unwrap();
            sos.to_second_order_into(&mut second_order).unwrap();
            state_variable.retarget(&svf).unwrap();
            direct.retarget(&second_order).unwrap();
            process(&mut state_variable, &input, &mut output);
            process(&mut direct, &input, &mut output);
        }
    });
    assert!(output[..FRAMES].iter().all(|y| y.is_finite()));
}

/// Every design family is plain data: remade on a changing cutoff it allocates nothing.
#[test]
fn every_family_designs_without_allocating() {
    use tutti_dsp_recursive_design::{
        BellGain, ChebyshevI, ChebyshevII, Elliptic, EllipticTolerances, GraphicBands,
        LinkwitzRiley, LinkwitzRileyOrder, MatchedBell, PassbandRipple, StopbandAttenuation, Tilt,
    };
    use tutti_units::{Db, Q};
    let order = Order::new(6).unwrap();
    let ripple = PassbandRipple::new(Db::new(1.0)).unwrap();
    let attenuation = StopbandAttenuation::new(Db::new(60.0)).unwrap();
    let tolerances = EllipticTolerances::new(ripple, attenuation).unwrap();
    let elliptic = Elliptic::new(FilterType::LowPass, order, tolerances).unwrap();
    let bell = MatchedBell::new(Q::BUTTERWORTH, BellGain::new(9.0).unwrap());
    let gains = [Db::new(3.0); 31];
    assert_no_alloc(|| {
        for round in 0..50 {
            let fc = Hz::new(200.0 + 50.0 * f64::from(round));
            let _ = ChebyshevI::new(FilterType::LowPass, order, ripple)
                .design(fc, RATE)
                .unwrap();
            let _ = ChebyshevII::new(FilterType::HighPass, order, attenuation)
                .design(fc, RATE)
                .unwrap();
            let _ = elliptic.design(fc, RATE).unwrap();
            let _ = LinkwitzRiley::new(FilterType::LowPass, LinkwitzRileyOrder::new(12).unwrap())
                .design(fc, RATE)
                .unwrap();
            let sos = bell.design(fc, RATE).unwrap();
            let _ = tutti_dsp_lti::Lti::spectral_radius(&sos);
            let _ = Tilt::new(Db::new(6.0)).design(fc, RATE).unwrap();
            let _ = GraphicBands::ThirdOctave.design(&gains, RATE).unwrap();
        }
    });
}

/// The methods the other tests leave out allocate nothing: the crossover's setup calls after
/// `new`, its design's reads, the cascade's reads and its narrowing, the cut design and the
/// elliptic reads, and a refusal, which is a value.
#[test]
fn the_remaining_methods_run_without_allocating() {
    use tutti_dsp_lti::Lti;
    use tutti_dsp_recursive_design::{
        Crossover, CrossoverDesign, CutAlignment, CutDesign, Elliptic, EllipticTolerances,
        GraphicBands, PassbandRipple, StopbandAttenuation,
    };
    use tutti_units::Db;

    let design = |a: f64| CrossoverDesign::new(&[Hz::new(a), Hz::new(4.0 * a)], RATE).unwrap();
    let mut crossover = Crossover::<f32>::new(
        ChannelCount::STEREO,
        design(300.0),
        Samples::new(16),
        Samples::new(16),
    )
    .unwrap();
    let order = Order::new(6).unwrap();
    let ripple = PassbandRipple::new(Db::new(1.0)).unwrap();
    let attenuation = StopbandAttenuation::new(Db::new(60.0)).unwrap();
    let tolerances = EllipticTolerances::new(ripple, attenuation).unwrap();
    let elliptic = Elliptic::new(FilterType::LowPass, order, tolerances).unwrap();
    let cut = CutDesign::new(
        FilterType::HighPass,
        CutAlignment::Elliptic { order, tolerances },
    )
    .unwrap();
    let sos = Butterworth::new(FilterType::LowPass, order)
        .design(Hz::new(700.0), RATE)
        .unwrap();
    let mut checksum = 0.0f64;
    let mut wide = Series::with_capacity(4);
    let mut narrow = Series::with_capacity(1);
    let mut second_order = Series::with_capacity(4);
    assert_no_alloc(|| {
        for round in 0..100 {
            let a = 200.0 + 5.0 * f64::from(round);
            crossover.retarget(design(a)).unwrap();
            crossover.jump_to_target();
            let d = crossover.target();
            let _ = (crossover.width(), crossover.outputs(), crossover.latency());
            let _ = crossover.tail_at(&d, TAIL_FLOOR);
            crossover.reset();
            checksum +=
                d.frequency(1).unwrap().get() + d.spectral_radius().unwrap() + d.l1_norm().unwrap();
            checksum += f64::from(u8::from(d.band(2).is_some()));
            let _ = (d.bands(), d.rate(), d.latency(), d.outputs());
            checksum +=
                sos.spectral_radius().unwrap() + sos.l1_norm().unwrap() + sos.hinf_norm().unwrap();
            let _ = (
                sos.len(),
                sos.rate(),
                sos.is_empty(),
                sos.sections().count(),
            );
            sos.to_svf_into::<f32>(&mut wide).unwrap();
            sos.to_second_order_into::<f32>(&mut second_order).unwrap();
            // A cascade that does not fit is refused by value.
            assert!(sos.to_svf_into::<f32>(&mut narrow).is_err());
            checksum += f64::from(u8::from(
                tutti_dsp_lti::Lti::tail(&sos, TAIL_FLOOR) != Tail::None,
            ));
            checksum += elliptic.selectivity().get();
            checksum += elliptic.stopband_edge(Hz::new(a), RATE).unwrap().get();
            let _ = (
                elliptic.order(),
                elliptic.tolerances(),
                elliptic.filter_type(),
            );
            let _ = cut.design(Hz::new(a), RATE).unwrap();
            let _ = (cut.alignment(), cut.filter_type());
            assert!(
                GraphicBands::Octave
                    .design(&[Db::new(1.0); 3], RATE)
                    .is_err()
            );
        }
    });
    assert!(checksum.is_finite());
}
