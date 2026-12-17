//! The detector, the key levels and the two meters measure, answer and reset without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{ChannelCount, Planes};
use tutti_dsp_dynamics::{
    ChannelWeight, ChannelWeights, LoudnessMeter, PeakDetector, TruePeakMeter, expect_key,
    key_levels,
};
use tutti_units::{Ballistics, SampleRate, Seconds};

use crate::{FRAMES, block, stereo_input};

const RATE: SampleRate = SampleRate::HZ_48000;

#[test]
fn a_detector_and_the_key_levels_run_without_allocating() {
    let times = Ballistics::new(Seconds::new(0.001), Seconds::new(0.1)).unwrap();
    let mut detector = PeakDetector::<f32>::new(times, RATE);
    let input = stereo_input();
    let mut output = vec![0.0f32; 2 * FRAMES];
    let mut levels = [0.0f32; FRAMES];
    assert_no_alloc(|| {
        for _ in 0..100 {
            let block = block(&input, &mut output);
            let key = block.input();
            expect_key(&block, &key).unwrap();
            key_levels(&key, 0..FRAMES, &mut levels);
            detector.follow_key(&key, 0..FRAMES, &mut levels);
            detector.retarget(times, RATE);
        }
        detector.reset();
    });
}

#[test]
fn a_loudness_meter_runs_without_allocating() {
    let weights = ChannelWeights::new([ChannelWeight::Unity, ChannelWeight::Surround]).unwrap();
    let mut meter = LoudnessMeter::<f32>::new(RATE, &weights, Seconds::new(60.0)).unwrap();
    let input = stereo_input();
    assert_no_alloc(|| {
        // Enough calls for the 3 s window to fill and its loudness to be counted: 100 frames each,
        // a hop of 4800.
        for _ in 0..3_200 {
            meter
                .process(&Planes::new(&input, ChannelCount::STEREO).unwrap())
                .unwrap();
            // `integrated` is a pass over the blocks stored, bounded by the history: it allocates
            // nothing, though it is a call for a display and not for each block.
            let _ = (
                meter.width(),
                meter.momentary(),
                meter.short_term(),
                meter.integrated(),
                meter.loudness_range(),
                meter.dropped_blocks(),
            );
        }
        assert!(meter.loudness_range().is_some());
        meter.reset();
    });
}

#[test]
fn a_true_peak_meter_runs_without_allocating() {
    let mut meter = TruePeakMeter::<f32>::new(ChannelCount::STEREO);
    let input = stereo_input();
    assert_no_alloc(|| {
        for _ in 0..100 {
            meter
                .process(&Planes::new(&input, ChannelCount::STEREO).unwrap())
                .unwrap();
            let _ = (meter.width(), meter.peak());
        }
        meter.reset();
    });
}
