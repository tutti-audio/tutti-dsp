//! Everything a vocoder, a shifter or a transform does after `new` allocates nothing: asking what a
//! block needs, retargeting, streaming at every stretch and shift (the frames, the phase solution, the
//! transforms and the overlap-add), the hook of a transform, finishing and resetting.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_fixtures::noise;
use tutti_dsp_stft::{
    ColaGeometry, FftFloat, HopOffset, HopSize, PhaseVocoder, PitchShift, PitchShifter,
    PlacedVocoder, Stft, StftGeometry, TransientDetector, WindowLength,
};
use tutti_dsp_window::CosineWindow;
use tutti_units::{SampleRate, Samples, StretchFactor};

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

fn run<F: Float + FftFloat>(width: ChannelCount, convert: fn(f64) -> F) {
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
                let counts = vocoder
                    .process(planes, PlanesMut::new(&mut output, width).unwrap())
                    .unwrap();
                total += counts.produced.get();
            }
            if round == 3 {
                vocoder.restart();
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

/// A shifter at every stretch and shift, with a reset between, and its finish.
fn shifter<F: Float + FftFloat>(width: ChannelCount, convert: fn(f64) -> F) {
    let channels = width.count();
    let frames = 512;
    let mut shifter = PitchShifter::<F>::new(width, geometry());
    let input: Vec<F> = (0..channels)
        .flat_map(|c| noise(16 * frames, 60 + c as u64))
        .map(convert)
        .collect();
    let mut output = vec![convert(0.0); channels * frames];
    let mut total = 0usize;
    assert_no_alloc(|| {
        for (round, (factor, cents)) in [
            (1.0, 0.0),
            (0.5, 700.0),
            (2.0, -1_200.0),
            (4.0, 2_400.0),
            (0.25, -2_400.0),
            (1.3, 100.0),
        ]
        .into_iter()
        .enumerate()
        {
            shifter.retarget(
                StretchFactor::new(factor).unwrap(),
                PitchShift::new(cents).unwrap(),
            );
            for _ in 0..4 {
                let needed = shifter
                    .input_needed(Samples::new(frames))
                    .get()
                    .min(16 * frames);
                let planes = Planes::with_stride(
                    &input,
                    width,
                    Samples::new(needed),
                    Samples::new(16 * frames),
                )
                .unwrap();
                let counts = shifter
                    .process(planes, PlanesMut::new(&mut output, width).unwrap())
                    .unwrap();
                total += counts.produced.get();
            }
            if round == 2 {
                shifter.reset();
            }
        }
        let finish = shifter.finish_len().get().min(frames);
        shifter
            .finish(PlanesMut::new(&mut output, width).unwrap())
            .unwrap();
        total += finish;
    });
    assert!(total >= 6 * 4 * frames);
}

#[test]
fn shifting_allocates_nothing_in_f32() {
    shifter::<f32>(ChannelCount::STEREO, |x| x as f32);
}

#[test]
fn shifting_allocates_nothing_in_f64() {
    shifter::<f64>(ChannelCount::MONO, |x| x);
}

/// A transform with a hook that changes bins, its finish and its reset.
#[test]
fn transforming_allocates_nothing() {
    let width = ChannelCount::STEREO;
    let frames = 512;
    let mut stft = Stft::<f32>::new(width, geometry());
    let input: Vec<f32> = noise(2 * 4 * frames, 70)
        .into_iter()
        .map(|x| x as f32)
        .collect();
    let mut output = vec![0.0f32; 2 * frames];
    let mut produced = 0usize;
    assert_no_alloc(|| {
        for round in 0..6 {
            let planes = Planes::with_stride(
                &input,
                width,
                Samples::new(frames),
                Samples::new(4 * frames),
            )
            .unwrap();
            let counts = stft
                .process(
                    planes,
                    PlanesMut::new(&mut output, width).unwrap(),
                    |_, mut spectra| {
                        for mut row in spectra.rows_mut() {
                            for bin in row.iter_mut().skip(100) {
                                *bin *= 0.5;
                            }
                        }
                    },
                )
                .unwrap();
            produced += counts.produced.get();
            if round == 3 {
                stft.restart();
            }
        }
        let needed = stft.input_needed(Samples::new(frames));
        assert!(needed.get() <= 4 * frames);
        stft.finish(PlanesMut::new(&mut output, width).unwrap(), |_, _| {})
            .unwrap();
    });
    assert_eq!(produced, 6 * frames);
}

/// The calls a seek makes (`start_at_history`, `discard`), the finish, a refused block and a NaN in the input
/// allocate nothing, in the transform, the vocoder and the shifter.
fn seeking<F: Float + FftFloat>(width: ChannelCount, convert: fn(f64) -> F) {
    let channels = width.count();
    let frames = 512;
    let stride = 8 * frames;
    let mut input: Vec<F> = (0..channels)
        .flat_map(|c| noise(stride, 80 + c as u64))
        .map(convert)
        .collect();
    // A NaN in the last channel.
    input[(channels - 1) * stride + 300] = convert(f64::NAN);
    let mut output = vec![convert(0.0); channels * frames];
    let mut stft = Stft::<F>::new(width, geometry());
    let mut vocoder = PhaseVocoder::<F>::new(width, geometry());
    let mut shifter = PitchShifter::<F>::new(width, geometry());
    let wide = ChannelCount::clamped(channels + 1);
    let wide_input = vec![convert(0.0); (channels + 1) * frames];
    assert_no_alloc(|| {
        let planes = || {
            Planes::with_stride(
                &input,
                width,
                Samples::new(2 * frames),
                Samples::new(stride),
            )
            .unwrap()
        };
        for _ in 0..2 {
            stft.start_at_history();
            vocoder.start_at_history();
            shifter.start_at_history();
            stft.discard(planes(), Samples::new(frames), |_, _| {})
                .unwrap();
            vocoder.discard(planes(), Samples::new(frames)).unwrap();
            shifter.discard(planes(), Samples::new(frames)).unwrap();
            stft.process(
                planes(),
                PlanesMut::new(&mut output, width).unwrap(),
                |_, _| {},
            )
            .unwrap();
            vocoder
                .process(planes(), PlanesMut::new(&mut output, width).unwrap())
                .unwrap();
            shifter
                .process(planes(), PlanesMut::new(&mut output, width).unwrap())
                .unwrap();
            let _ = (
                stft.finish_len(),
                vocoder.finish_len(),
                shifter.finish_len(),
            );
            stft.finish(PlanesMut::new(&mut output, width).unwrap(), |_, _| {})
                .unwrap();
            vocoder
                .finish(PlanesMut::new(&mut output, width).unwrap())
                .unwrap();
            shifter
                .finish(PlanesMut::new(&mut output, width).unwrap())
                .unwrap();
            // A refused block allocates nothing either.
            assert!(
                vocoder
                    .discard(
                        Planes::new(&wide_input, wide).unwrap(),
                        Samples::new(frames)
                    )
                    .is_err()
            );
        }
    });
}

#[test]
fn seeking_and_a_nan_allocate_nothing_in_f32() {
    seeking::<f32>(ChannelCount::STEREO, |x| x as f32);
}

#[test]
fn seeking_and_a_nan_allocate_nothing_in_f64() {
    seeking::<f64>(ChannelCount::MONO, |x| x);
}

/// Starting, placing, running, reading and relocating a placed vocoder allocate nothing, refused
/// positions and a hold included.
#[test]
fn placing_frames_allocates_nothing() {
    let width = ChannelCount::STEREO;
    let mut vocoder = PlacedVocoder::<f32>::new(width, geometry(), HopOffset::spread(1));
    let window: Vec<f32> = noise(2 * 1_024, 90).into_iter().map(|x| x as f32).collect();
    let mut output = vec![0.0f32; 2 * 512];
    let mut produced = 0usize;
    assert_no_alloc(|| {
        for round in 0..4 {
            vocoder.start(round * 1_000);
            let mut position = -2_000i64;
            for k in 0..24 {
                let Some(frame) = vocoder.next_frame() else {
                    let read = vocoder
                        .read(PlanesMut::new(&mut output, width).unwrap())
                        .unwrap();
                    produced += read.get();
                    continue;
                };
                // Forward, then the same position, then back, which is refused.
                position += [256, 0, 700][k % 3];
                let placed = frame.at(position).unwrap();
                placed
                    .analyse(Planes::new(&window, width).unwrap())
                    .unwrap();
                if k == 11 {
                    vocoder.relocate();
                }
            }
            if let Some(frame) = vocoder.next_frame() {
                assert!(frame.at(-1_000_000).is_err());
            }
        }
    });
    assert!(produced > 0);
}

/// Detecting onsets and placing the frames over them allocate nothing, a refused transient
/// included.
#[test]
fn keeping_transients_allocates_nothing() {
    let width = ChannelCount::STEREO;
    let mut detector = TransientDetector::<f32>::new(width, geometry());
    let mut vocoder = PlacedVocoder::<f32>::new(width, geometry(), HopOffset::spread(0));
    // Two channels of silence with a click each, close enough for the short frames to tell them
    // apart.
    let mut signal = vec![0.0f32; 2 * 8_192];
    signal[3_000] = 1.0;
    signal[8_192 + 3_500] = 1.0;
    let window = vec![0.0f32; 2 * 1_024];
    let mut output = vec![0.0f32; 2 * 512];
    let mut found = 0;
    assert_no_alloc(|| {
        for _ in 0..2 {
            detector.start(0);
            vocoder.start(0);
            let mut at = 0;
            while at < 8_192 {
                let input = Planes::with_stride(
                    &signal[at..],
                    width,
                    Samples::new((8_192 - at).min(100)),
                    Samples::new(8_192),
                )
                .unwrap();
                let scan = detector.scan(input).unwrap();
                at += scan.consumed.get();
                if let Some(onset) = scan.onset {
                    found += 1;
                    assert!(vocoder.transient(onset, onset).is_ok());
                }
            }
            assert!(vocoder.transient(0, 0).is_err());
            let mut position = 0;
            for _ in 0..40 {
                while vocoder.next_frame().is_none() {
                    vocoder
                        .read(PlanesMut::new(&mut output, width).unwrap())
                        .unwrap();
                }
                let frame = vocoder.next_frame().unwrap();
                position += 128;
                let placed = frame.at(position).unwrap();
                placed
                    .analyse(Planes::new(&window, width).unwrap())
                    .unwrap();
            }
        }
    });
    assert_eq!(found, 4);
}
