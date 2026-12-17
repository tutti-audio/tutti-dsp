//! A frame of audio, voiced, unvoiced or not finite, is read without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_fixtures::{noise, sine};
use tutti_dsp_pitch::{PitchReading, Yin, YinConfig};
use tutti_units::{Hz, SampleRate};

#[test]
fn a_frame_is_read_without_allocating() {
    let rate = SampleRate::new(48_000.0).unwrap();
    let mut yin = Yin::new(YinConfig::new(rate)).unwrap();
    let len = yin.frame_len().get();
    let tone: Vec<f32> = sine(len, Hz::new(440.0), rate)
        .iter()
        .map(|&s| s as f32)
        .collect();
    let hiss: Vec<f32> = noise(len, 3).iter().map(|&s| s as f32).collect();
    let mut broken = tone.clone();
    broken[len / 2] = f32::NAN;
    let mut voiced = 0;
    assert_no_alloc(|| {
        for _ in 0..4 {
            for frame in [&tone, &hiss, &broken] {
                if let Ok(PitchReading::Voiced { .. }) = yin.process(frame) {
                    voiced += 1;
                }
            }
        }
    });
    assert_eq!(voiced, 4);
}
