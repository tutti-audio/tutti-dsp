//! Everything a vocoder does after `new` allocates nothing: asking what a block needs, retargeting,
//! streaming at every stretch (the frames, the phase solution, the transforms and the overlap-add),
//! and resetting.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_fixtures::noise;
use tutti_dsp_stft::{
    ColaGeometry, HopSize, PhaseVocoder, StftGeometry, StretchFactor, WindowLength,
};
use tutti_dsp_window::CosineWindow;
use tutti_units::{SampleRate, Samples};

fn geometry() -> ColaGeometry {
    ColaGeometry::try_from(
        StftGeometry::new(
            SampleRate::new(48_000.0).unwrap(),
            WindowLength::new(Samples::new(1_024)).unwrap(),
            HopSize::new(Samples::new(256)).unwrap(),
        )
        .with_window(CosineWindow::HANN),
    )
    .unwrap()
}

fn run<F: tutti_buffers::Float + rustfft::FftNum>(width: ChannelCount, convert: fn(f64) -> F) {
    let channels = width.count();
    let frames = 512;
    let mut vocoder = PhaseVocoder::<F>::new(width, geometry());
    let input: Vec<F> = (0..channels)
        .flat_map(|c| noise(4 * frames, 40 + c as u64))
        .map(convert)
        .collect();
    let mut output = vec![convert(0.0); channels * frames];
    let mut total = 0usize;
    assert_no_alloc(|| {
        for (round, factor) in [1.0, 0.5, 2.0, 1.3, 4.0, 0.25, 1.0].into_iter().enumerate() {
            vocoder.retarget(StretchFactor::new(factor).unwrap());
            for _ in 0..8 {
                let needed = vocoder
                    .input_needed(Samples::new(frames))
                    .get()
                    .min(4 * frames);
                let planes = Planes::with_stride(
                    &input,
                    width,
                    Samples::new(needed),
                    Samples::new(4 * frames),
                )
                .unwrap();
                let counts = vocoder.process(planes, PlanesMut::new(&mut output, width).unwrap());
                total += counts.produced.get();
            }
            if round == 3 {
                vocoder.reset();
            }
        }
    });
    assert_eq!(total, 7 * 8 * frames);
}

#[test]
fn streaming_allocates_nothing_in_f32() {
    run::<f32>(ChannelCount::STEREO, |x| x as f32);
}

#[test]
fn streaming_allocates_nothing_in_f64() {
    run::<f64>(ChannelCount::MONO, |x| x);
}
