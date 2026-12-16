//! A cascade is designed, narrowed and run without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_recursive_design::{Butterworth, Order, Response};
use tutti_dsp_section::{Filter, Section};
use tutti_units::{Hz, SampleRate, Samples};

const FRAMES: usize = 64;
const RATE: SampleRate = SampleRate::HZ_48000;

fn process<S: Section<Sample = f32>>(filter: &mut Filter<S>, input: &[f32], output: &mut [f32]) {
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
    let butterworth = Butterworth::new(Response::LowPass, Order::new(8).unwrap());
    let first = butterworth.design(Hz::new(500.0), RATE).unwrap();
    let mut state_variable = Filter::new(
        ChannelCount::STEREO,
        first.svf::<f32, 4>().unwrap(),
        Samples::new(16),
    );
    let mut direct = Filter::new(
        ChannelCount::STEREO,
        first.second_order::<f32, 4>().unwrap(),
        Samples::new(16),
    );
    let mut input = [0.25f32; 2 * FRAMES];
    input[FRAMES + 3] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..100 {
            let sos = butterworth
                .design(Hz::new(300.0 + 20.0 * f64::from(round)), RATE)
                .unwrap();
            state_variable.retarget(sos.svf::<f32, 4>().unwrap());
            direct.retarget(sos.second_order::<f32, 4>().unwrap());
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
        ChebyshevI, ChebyshevII, Elliptic, EllipticTolerances, GraphicBands, LinkwitzRiley,
        LinkwitzRileyOrder, MatchedBell, PassbandRipple, StopbandAttenuation, Tilt,
    };
    use tutti_units::{Db, Q};
    let order = Order::new(6).unwrap();
    let ripple = PassbandRipple::new(Db::new(1.0)).unwrap();
    let attenuation = StopbandAttenuation::new(Db::new(60.0)).unwrap();
    let tolerances = EllipticTolerances::new(ripple, attenuation).unwrap();
    let elliptic = Elliptic::new(Response::LowPass, order, tolerances).unwrap();
    let bell = MatchedBell::new(Q::BUTTERWORTH, Db::new(9.0)).unwrap();
    let gains = [Db::new(3.0); GraphicBands::MAX_COUNT];
    assert_no_alloc(|| {
        for round in 0..50 {
            let fc = Hz::new(200.0 + 50.0 * f64::from(round));
            let _ = ChebyshevI::new(Response::LowPass, order, ripple)
                .design(fc, RATE)
                .unwrap();
            let _ = ChebyshevII::new(Response::HighPass, order, attenuation)
                .design(fc, RATE)
                .unwrap();
            let _ = elliptic.design(fc, RATE).unwrap();
            let _ = LinkwitzRiley::new(Response::LowPass, LinkwitzRileyOrder::new(12).unwrap())
                .design(fc, RATE)
                .unwrap();
            let sos = bell.design(fc, RATE).unwrap();
            let _ = tutti_dsp_lti::Lti::spectral_radius(&sos);
            let _ = Tilt::new(Db::new(6.0)).design(fc, RATE).unwrap();
            let _ = GraphicBands::ThirdOctave.design(&gains, RATE).unwrap();
        }
    });
}
