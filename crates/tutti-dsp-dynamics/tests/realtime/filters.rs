//! The dynamic equalizer, the envelope filter and the multiband compressor process, retarget, report
//! their tail and reset without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::ChannelCount;
use tutti_dsp_dynamics::{
    BandControls, CompressorCurve, DynamicEq, DynamicEqControls, DynamicEqSignals, DynamicMode,
    DynamicsControls, DynamicsSignals, EnvelopeFilter, EnvelopeFilterControls,
    EnvelopeFilterSignals, FilterResponse, Multiband, MultibandControls, MultibandSignals,
};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_recursive_design::{CrossoverDesign, MAX_SPLITS};
use tutti_units::{CompressionRatio, Db, Hz, Q, SampleRate, Samples, Semitones};

use crate::{FRAMES, block, stereo_input};

const RATE: SampleRate = SampleRate::HZ_48000;

#[test]
fn a_dynamic_eq_runs_without_allocating() {
    let mut eq = DynamicEq::<f32>::new(ChannelCount::STEREO, RATE, Samples::new(16)).unwrap();
    let input = stereo_input();
    let mut output = vec![0.0f32; 2 * FRAMES];
    let zeros = vec![0.0f32; FRAMES];
    let octaves: Vec<f32> = (0..FRAMES).map(|i| (i % 7) as f32 * 0.1).collect();
    assert_no_alloc(|| {
        for round in 0..100 {
            let still = Modulation {
                law: Offset::Linear,
                frames: &zeros[..],
            };
            let moving = Modulation {
                law: Offset::Octaves,
                frames: &octaves[..],
            };
            let driven = if round % 2 == 0 { moving } else { still };
            let signals = DynamicEqSignals {
                centre: driven,
                q: driven,
                threshold: driven,
                attack: driven,
                release: driven,
                range: driven,
            };
            let controls = DynamicEqControls {
                centre: Hz::new(500.0 + f64::from(round) * 20.0),
                q: Q::new(1.0 + f64::from(round % 4)).unwrap(),
                mode: if round % 2 == 0 {
                    DynamicMode::Downward
                } else {
                    DynamicMode::Upward
                },
                threshold: Db::new(-40.0 + f64::from(round % 10)),
                ratio: Some(CompressionRatio::new(2.0 + f64::from(round % 3)).unwrap()),
                ..DynamicEqControls::default()
            };
            let _ = eq.tail_at(&controls, TAIL_FLOOR);
            eq.retarget(&controls).unwrap();
            let mut block = block(&input, &mut output);
            let key = block.input();
            eq.process(signals, key, &mut block).unwrap();
            let _ = (eq.gain(), eq.tail(TAIL_FLOOR), eq.latency());
        }
        eq.jump_to_target();
        eq.reset();
    });
}

#[test]
fn an_envelope_filter_runs_without_allocating() {
    let mut wah = EnvelopeFilter::<f32>::new(
        ChannelCount::STEREO,
        RATE,
        FilterResponse::BandPass,
        Samples::new(16),
    )
    .unwrap();
    let input = stereo_input();
    let mut output = vec![0.0f32; 2 * FRAMES];
    let zeros = vec![0.0f32; FRAMES];
    let octaves: Vec<f32> = (0..FRAMES).map(|i| (i % 7) as f32 * 0.1).collect();
    assert_no_alloc(|| {
        for round in 0..100 {
            let still = Modulation {
                law: Offset::Linear,
                frames: &zeros[..],
            };
            let moving = Modulation {
                law: Offset::Octaves,
                frames: &octaves[..],
            };
            let driven = if round % 2 == 0 { moving } else { still };
            let signals = EnvelopeFilterSignals {
                base: driven,
                depth: driven,
                q: driven,
                attack: driven,
                release: driven,
            };
            let controls = EnvelopeFilterControls {
                base: Hz::new(300.0 + f64::from(round) * 10.0),
                depth: Semitones::new(f64::from(round % 36)),
                ..EnvelopeFilterControls::default()
            };
            let _ = wah.tail_at(&controls, TAIL_FLOOR);
            wah.retarget(&controls).unwrap();
            let mut block = block(&input, &mut output);
            wah.process(signals, &mut block).unwrap();
            let _ = (wah.tail(TAIL_FLOOR), wah.latency());
        }
        wah.jump_to_target();
        wah.reset();
    });
}

#[test]
fn a_multiband_runs_without_allocating() {
    let design = |a: f64| CrossoverDesign::new(&[Hz::new(a), Hz::new(4.0 * a)], RATE).unwrap();
    let mut multiband = Multiband::<f32>::new(
        ChannelCount::STEREO,
        design(200.0),
        Samples::new(240),
        Samples::new(16),
    )
    .unwrap();
    let input = stereo_input();
    let mut output = vec![0.0f32; 2 * FRAMES];
    // A threshold offset for band 1 with a NaN in it.
    let mut threshold = vec![-4.0f32; FRAMES];
    threshold[5] = f32::NAN;
    let zeros = vec![0.0f32; FRAMES];
    // A split offset in octaves with a NaN in it.
    let mut octaves = vec![0.5f32; FRAMES];
    octaves[9] = f32::NAN;
    assert_no_alloc(|| {
        for round in 0..100 {
            let mut controls = MultibandControls::new(design(150.0 + f64::from(round) * 5.0));
            controls.bands[1] = BandControls {
                compressor: DynamicsControls::new(
                    CompressorCurve::new(
                        Db::new(-30.0 + f64::from(round % 9)),
                        Some(CompressionRatio::new(3.0).unwrap()),
                        Db::new(0.0),
                    )
                    .unwrap(),
                ),
                bypass: round % 7 == 0,
                solo: round % 11 == 0,
            };
            let _ = multiband.tail_at(&controls, TAIL_FLOOR);
            multiband.retarget(&controls).unwrap();
            let mut block = block(&input, &mut output);
            let zeros = Modulation {
                law: Offset::Linear,
                frames: &zeros[..],
            };
            let still = DynamicsSignals {
                threshold: zeros,
                makeup: zeros,
                attack: zeros,
                release: zeros,
            };
            let mut bands = [still; CrossoverDesign::MAX_BANDS];
            bands[1].threshold.frames = &threshold;
            let swung = Modulation {
                law: Offset::Octaves,
                frames: &octaves[..],
            };
            let splits = [swung; MAX_SPLITS];
            let signals = MultibandSignals { splits, bands };
            multiband.process(signals, &mut block).unwrap();
            let _ = (multiband.take_deepest(), multiband.tail(TAIL_FLOOR));
        }
        multiband.jump_to_target();
        multiband.reset();
    });
}
