//! The mask of one frame allocates nothing, under either rule.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_spectral_mask::{Margin, MaskRule, Power, mask_frame};
use tutti_spectrum::{Spectrum, SpectrumMut};

#[test]
fn the_masks_of_a_frame_run_without_allocating() {
    let harmonic: Vec<f32> = (0..513).map(|k| 1.0 / (1.0 + k as f32)).collect();
    let percussive: Vec<f32> = (0..513).map(|k| (k % 7) as f32).collect();
    let (mut mh, mut mp) = (vec![0.0f32; 513], vec![0.0f32; 513]);
    let rules = [
        MaskRule::Soft(Power::WIENER),
        MaskRule::Soft(Power::new(3.0).unwrap()),
        MaskRule::Binary(Margin::new(2.0).unwrap()),
    ];
    let mut total = 0.0f32;
    assert_no_alloc(|| {
        for rule in rules {
            mask_frame(
                Spectrum::new(&harmonic),
                Spectrum::new(&percussive),
                rule,
                SpectrumMut::new(&mut mh),
                SpectrumMut::new(&mut mp),
            )
            .unwrap();
            total += mh.iter().chain(&mp).sum::<f32>();
        }
    });
    assert!(total.is_finite() && total > 0.0);
}

/// A profile is averaged and a frame is given its gains without allocating, once built.
#[test]
fn the_noise_profile_and_the_gains_of_a_frame_run_without_allocating() {
    use tutti_dsp_spectral_mask::{
        GainRule, NoiseAverager, NoiseProfile, Smoothing, SpectralFloor, SpectralSubtraction,
        Wiener,
    };
    use tutti_spectrum::{Bin, ColumnCount, Complex};

    let bins = ColumnCount::<Bin>::new(513);
    let noisy: Vec<f32> = (0..513).map(|k| 2.0 / (1.0 + k as f32)).collect();
    let spectrum: Vec<Complex<f32>> = noisy.iter().map(|&m| Complex::new(m, m)).collect();
    let mut averager = NoiseAverager::<f32>::new(bins);
    let mut profile = NoiseProfile::<f32>::silent(bins);
    let mut gains = vec![0.0f32; 513];
    let mut rule = SpectralSubtraction::default();
    let mut wiener = Wiener::new(
        bins,
        Smoothing::new(0.9).unwrap(),
        SpectralFloor::new(0.1).unwrap(),
    );
    let mut total = 0.0f32;
    assert_no_alloc(|| {
        for _ in 0..10 {
            averager.add(Spectrum::new(&noisy)).unwrap();
            averager.add_spectrum(Spectrum::new(&spectrum)).unwrap();
            averager.write_profile(&mut profile).unwrap();
            rule.gains(
                Spectrum::new(&noisy),
                profile.as_spectrum(),
                SpectrumMut::new(&mut gains),
            )
            .unwrap();
            total += gains.iter().sum::<f32>();
            wiener
                .gains(
                    Spectrum::new(&noisy),
                    profile.as_spectrum(),
                    SpectrumMut::new(&mut gains),
                )
                .unwrap();
            total += gains.iter().sum::<f32>();
        }
    });
    assert!(total.is_finite() && total > 0.0);
}

/// The processor allocates nothing once built: streaming at every part and rule, a non-finite
/// block, asking what a block needs, and resetting.
#[cfg(feature = "stft")]
mod hpss {
    use assert_no_alloc::assert_no_alloc;
    use tutti_buffers::{ChannelCount, Float, Planes, PlanesMut};
    use tutti_dsp_fixtures::noise;
    use tutti_dsp_spectral_mask::{Hpss, HpssConfig, KernelLength, Margin, MaskRule, Part};
    use tutti_dsp_stft::{ColaGeometry, FftFloat, HopSize, StftGeometry, WindowLength};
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

    fn run<F: Float + FftFloat>(width: ChannelCount, convert: fn(f64) -> F) {
        let (channels, frames) = (width.count(), 512);
        let rules = [
            MaskRule::default(),
            MaskRule::Binary(Margin::new(2.0).unwrap()),
        ];
        let mut processors: Vec<Hpss<F>> = [
            Part::Harmonic,
            Part::Percussive,
            Part::Residual,
            Part::HarmonicAndPercussive,
        ]
        .into_iter()
        .zip(rules.into_iter().cycle())
        .map(|(part, rule)| {
            let config = HpssConfig::new(
                KernelLength::new(9).unwrap(),
                KernelLength::new(17).unwrap(),
                rule,
            );
            Hpss::new(width, geometry(), config, part)
        })
        .collect();
        let mut input: Vec<F> = (0..channels)
            .flat_map(|c| noise(frames, 60 + c as u64))
            .map(convert)
            .collect();
        // A block with a non-finite sample in it.
        input[3] = convert(f64::NAN);
        // Room for both parts.
        let mut output = vec![convert(0.0); 2 * channels * frames];
        let mut total = 0usize;
        let mut finished = 0usize;
        // Longer than a frame's bins: the widest window a change can ask for.
        let longest = KernelLength::new(2_001).unwrap();
        assert_no_alloc(|| {
            for processor in &mut processors {
                let outputs = processor.output_width();
                let output = &mut output[..outputs.count() * frames];
                for round in 0..24 {
                    let planes = Planes::new(&input, width).unwrap();
                    let _ = processor.input_needed(Samples::new(frames));
                    let counts = processor
                        .process(planes, PlanesMut::new(output, outputs).unwrap())
                        .unwrap();
                    total += counts.produced.get();
                    if round == 6 {
                        processor.set_rule(MaskRule::Binary(Margin::NONE));
                        processor.set_frequency(KernelLength::ONE);
                    }
                    if round == 9 {
                        processor.set_rule(MaskRule::default());
                        processor.set_frequency(longest);
                    }
                    if round == 12 {
                        processor.reset();
                    }
                }
                let _ = processor
                    .discard(Planes::new(&input, width).unwrap(), Samples::new(frames))
                    .unwrap();
                let finish = processor.finish_len().get().min(frames);
                let written = processor
                    .finish(PlanesMut::new(output, outputs).unwrap())
                    .unwrap();
                finished += written.get().min(finish);
                processor.reset();
            }
        });
        assert_eq!(total, 4 * 24 * frames);
        assert!(finished > 0);
    }

    #[test]
    fn streaming_allocates_nothing_in_f32() {
        run::<f32>(ChannelCount::STEREO, |x| x as f32);
    }

    #[test]
    fn streaming_allocates_nothing_in_f64() {
        run::<f64>(ChannelCount::MONO, |x| x);
    }
}

/// The denoiser allocates nothing once built: streaming under each rule, a non-finite block, a new
/// profile, asking what a block needs, and resetting.
#[cfg(feature = "stft")]
mod denoiser {
    use assert_no_alloc::assert_no_alloc;
    use tutti_buffers::{ChannelCount, Float, Planes, PlanesMut};
    use tutti_dsp_fixtures::noise;
    use tutti_dsp_spectral_mask::{
        Denoiser, GainRule, LogSpectralAmplitude, MinimumStatistics, NoiseProfile, NoiseSource,
        SearchWindow, Smoothing, SpectralFloor, SpectralSubtraction, Wiener,
    };
    use tutti_dsp_stft::{ColaGeometry, FftFloat, HopSize, StftGeometry, WindowLength};
    use tutti_dsp_window::CosineWindow;
    use tutti_spectrum::Spectrum;
    use tutti_units::{SampleRate, Samples, Seconds};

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

    fn run<F: Float + FftFloat, R: GainRule>(width: ChannelCount, rule: R, convert: fn(f64) -> F) {
        let bins = geometry().geometry().bins();
        let magnitudes: Vec<F> = (0..bins.get())
            .map(|k| convert(0.5 / (1.0 + k as f64)))
            .collect();
        let profile = NoiseProfile::from_magnitudes(Spectrum::new(&magnitudes)).unwrap();
        stream(width, rule, profile, convert);
    }

    /// The same with a tracker for the noise.
    fn run_tracking<F: Float + FftFloat, R: GainRule>(
        width: ChannelCount,
        rule: R,
        convert: fn(f64) -> F,
    ) {
        let tracker = MinimumStatistics::new(
            geometry().geometry().bins(),
            SearchWindow::default(),
            Seconds::new(256.0 / 48_000.0),
        );
        stream(width, rule, tracker, convert);
    }

    fn stream<F: Float + FftFloat, R: GainRule, N: NoiseSource<F> + Clone>(
        width: ChannelCount,
        rule: R,
        source: N,
        convert: fn(f64) -> F,
    ) {
        let (channels, frames) = (width.count(), 512);
        let mut denoiser = Denoiser::new(width, geometry(), rule, source).unwrap();
        let mut input: Vec<F> = (0..channels)
            .flat_map(|c| noise(frames, 80 + c as u64))
            .map(convert)
            .collect();
        // A block with a non-finite sample in it, in the first round.
        let clean = input.clone();
        input[3] = convert(f64::NAN);
        let mut output = vec![convert(0.0); channels * frames];
        let mut total = 0usize;
        let mut finished = 0usize;
        assert_no_alloc(|| {
            for round in 0..24 {
                let block = if round == 1 { &input } else { &clean };
                let _ = denoiser.input_needed(Samples::new(frames));
                let counts = denoiser
                    .process(
                        Planes::new(block, width).unwrap(),
                        PlanesMut::new(&mut output, width).unwrap(),
                    )
                    .unwrap();
                total += counts.produced.get();
                if round == 16 {
                    denoiser.reset();
                }
            }
            let _ = denoiser
                .discard(Planes::new(&clean, width).unwrap(), Samples::new(frames))
                .unwrap();
            let finish = denoiser.finish_len().get().min(frames);
            let written = denoiser
                .finish(PlanesMut::new(&mut output, width).unwrap())
                .unwrap();
            finished = written.get().min(finish);
        });
        assert_eq!(total, 24 * frames);
        assert!(finished > 0);
    }

    fn wiener() -> Wiener {
        Wiener::new(
            geometry().geometry().bins(),
            Smoothing::new(0.9).unwrap(),
            SpectralFloor::new(0.1).unwrap(),
        )
    }

    #[test]
    fn subtraction_allocates_nothing_in_f32() {
        run::<f32, _>(ChannelCount::STEREO, SpectralSubtraction::default(), |x| {
            x as f32
        });
    }

    #[test]
    fn subtraction_allocates_nothing_in_f64() {
        run::<f64, _>(ChannelCount::MONO, SpectralSubtraction::default(), |x| x);
    }

    #[test]
    fn the_wiener_rule_allocates_nothing() {
        run::<f32, _>(ChannelCount::STEREO, wiener(), |x| x as f32);
        run::<f64, _>(ChannelCount::MONO, wiener(), |x| x);
    }

    #[test]
    fn a_tracking_denoiser_allocates_nothing() {
        run_tracking::<f32, _>(ChannelCount::STEREO, wiener(), |x| x as f32);
        run_tracking::<f64, _>(ChannelCount::MONO, wiener(), |x| x);
        run_tracking::<f64, _>(ChannelCount::MONO, SpectralSubtraction::default(), |x| x);
    }

    #[test]
    fn a_new_profile_allocates_nothing() {
        let bins = geometry().geometry().bins();
        let silent = NoiseProfile::<f32>::silent(bins);
        let mut denoiser = Denoiser::new(
            ChannelCount::MONO,
            geometry(),
            SpectralSubtraction::default(),
            NoiseProfile::<f32>::silent(bins),
        )
        .unwrap();
        assert_no_alloc(|| {
            denoiser.set_profile(&silent).unwrap();
        });
    }

    #[test]
    fn the_log_spectral_rule_allocates_nothing() {
        let rule = || {
            LogSpectralAmplitude::new(
                geometry().geometry().bins(),
                Smoothing::new(0.9).unwrap(),
                SpectralFloor::new(0.1).unwrap(),
            )
        };
        run::<f32, _>(ChannelCount::STEREO, rule(), |x| x as f32);
        run_tracking::<f64, _>(ChannelCount::MONO, rule(), |x| x);
    }
}

/// The cross-synthesizer allocates nothing once built: streaming, a non-finite block, asking what
/// a block needs, discarding, finishing and resetting; and the transfer of one frame.
#[cfg(feature = "stft")]
mod cross_synthesizer {
    use assert_no_alloc::assert_no_alloc;
    use tutti_buffers::{ChannelCount, Float, Planes, PlanesMut};
    use tutti_dsp_fixtures::noise;
    use tutti_dsp_spectral_mask::{CrossSynthesizer, EnvelopeTransfer, Lifter};
    use tutti_dsp_stft::{ColaGeometry, FftFloat, HopSize, StftGeometry, WindowLength};
    use tutti_dsp_window::CosineWindow;
    use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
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

    fn run<F: Float + FftFloat>(convert: fn(f64) -> F) {
        let width = ChannelCount::STEREO;
        let frames = 512;
        let mut synth = CrossSynthesizer::<F>::new(geometry(), Lifter::new(30).unwrap()).unwrap();
        let mut input: Vec<F> = (0..2)
            .flat_map(|c| noise(frames, 90 + c as u64))
            .map(convert)
            .collect();
        let clean = input.clone();
        // A block with a non-finite sample in the modulator, in the second round.
        input[frames + 3] = convert(f64::NAN);
        let mut output = vec![convert(0.0); 2 * frames];
        let (mut total, mut finished) = (0usize, 0usize);
        assert_no_alloc(|| {
            for round in 0..24 {
                let block = if round == 1 { &input } else { &clean };
                let _ = synth.input_needed(Samples::new(frames));
                let counts = synth
                    .process(
                        Planes::new(block, width).unwrap(),
                        PlanesMut::new(&mut output, width).unwrap(),
                    )
                    .unwrap();
                total += counts.produced.get();
                if round == 8 {
                    let _ = synth.set_lifter(Lifter::new(60).unwrap());
                    let _ = synth.set_lifter(Lifter::new(600).unwrap());
                }
                if round == 16 {
                    synth.reset();
                }
            }
            let _ = synth
                .discard(Planes::new(&clean, width).unwrap(), Samples::new(frames))
                .unwrap();
            let finish = synth.finish_len().get().min(frames);
            let written = synth
                .finish(PlanesMut::new(&mut output, width).unwrap())
                .unwrap();
            finished = written.get().min(finish);
        });
        assert_eq!(total, 24 * frames);
        assert!(finished > 0);
    }

    #[test]
    fn streaming_allocates_nothing_in_f32() {
        run::<f32>(|x| x as f32);
    }

    #[test]
    fn streaming_allocates_nothing_in_f64() {
        run::<f64>(|x| x);
    }

    #[test]
    fn the_transfer_of_a_frame_allocates_nothing() {
        let bins = ColumnCount::<Bin>::new(513);
        let mut transfer = EnvelopeTransfer::<f32>::new(bins, Lifter::new(40).unwrap()).unwrap();
        let carrier: Vec<f32> = (0..513).map(|k| 1.0 + (k % 7) as f32).collect();
        let modulator: Vec<f32> = (0..513).map(|k| 2.0 / (1.0 + k as f32)).collect();
        let mut gains = vec![0.0f32; 513];
        let mut total = 0.0f32;
        assert_no_alloc(|| {
            for _ in 0..10 {
                transfer
                    .gains(
                        Spectrum::new(&carrier),
                        Spectrum::new(&modulator),
                        SpectrumMut::new(&mut gains),
                    )
                    .unwrap();
                total += gains.iter().sum::<f32>();
                transfer
                    .envelope(Spectrum::new(&carrier), SpectrumMut::new(&mut gains))
                    .unwrap();
                total += gains.iter().sum::<f32>();
            }
        });
        assert!(total.is_finite() && total > 0.0);
    }
}

/// The window of the median along time changes on a running processor without allocating.
#[cfg(feature = "stft")]
#[test]
fn a_change_of_the_time_window_runs_without_allocating() {
    use tutti_buffers::{ChannelCount, Planes, PlanesMut};
    use tutti_dsp_spectral_mask::{Hpss, HpssConfig, KernelLength, Part};
    use tutti_dsp_stft::{ColaGeometry, HopSize, StftGeometry, WindowLength};
    use tutti_units::{SampleRate, Samples};

    let geometry = StftGeometry::new(
        SampleRate::HZ_48000,
        WindowLength::new(Samples::new(512)).unwrap(),
        HopSize::new(Samples::new(128)).unwrap(),
    );
    let mut hpss = Hpss::<f32>::new(
        ChannelCount::MONO,
        ColaGeometry::try_from(geometry).unwrap(),
        HpssConfig::default(),
        Part::Percussive,
    )
    .with_longest_time(KernelLength::new(33).unwrap());
    let input = [0.25f32; 700];
    let mut output = [0.0f32; 700];
    assert_no_alloc(|| {
        for round in 0..50 {
            hpss.set_time(KernelLength::new(2 * (round % 24) + 1).unwrap());
            hpss.process(Planes::mono(&input), PlanesMut::mono(&mut output))
                .unwrap();
            let _ = (hpss.latency(), hpss.longest_time());
        }
    });
    assert!(output.iter().all(|y| y.is_finite()));
}
