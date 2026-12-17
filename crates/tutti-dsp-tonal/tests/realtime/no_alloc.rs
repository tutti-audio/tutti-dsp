//! The chroma of a frame allocates nothing once the folder is built.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_tonal::{ChromaConfig, ChromaFolder, TuningEstimate};
use tutti_spectrum::{Bin, ColumnCount, PitchClass, Spectrum, SpectrumMut};
use tutti_units::{Cents, PositiveHz};

#[test]
fn the_chroma_of_a_frame_runs_without_allocating() {
    let folder = ChromaFolder::new(
        ChromaConfig::default(),
        ColumnCount::<Bin>::new(1025),
        PositiveHz::new(10.0).unwrap(),
    )
    .unwrap();
    let mut magnitudes = vec![0.0f32; 1025];
    for (bin, m) in [(44, 0.5), (55, 0.3), (66, 0.2)] {
        magnitudes[bin] = m;
    }
    let mut poisoned = magnitudes.clone();
    poisoned[7] = f32::NAN;
    let mut chroma = [0.0f32; 12];
    let mut estimate = TuningEstimate::new();
    assert_no_alloc(|| {
        for _ in 0..10 {
            folder
                .observe(Spectrum::new(&magnitudes), &mut estimate)
                .unwrap();
            folder
                .fold(
                    Spectrum::new(&magnitudes),
                    estimate.cents(),
                    SpectrumMut::<f32, PitchClass>::of_classes(&mut chroma),
                )
                .unwrap();
            folder
                .observe(Spectrum::new(&poisoned), &mut estimate)
                .unwrap();
        }
    });
    assert_eq!(estimate, TuningEstimate::new());
    let _ = Cents::new(0.0);
}

#[test]
fn the_key_of_a_chroma_runs_without_allocating() {
    use tutti_dsp_tonal::{KeyProfile, estimate_key, mean_chroma};
    use tutti_spectrum::{ColumnCount, Grid};

    let data: Vec<f32> = (0..36).map(|i| ((i * 5) % 7) as f32).collect();
    let grid = Grid::<f32, PitchClass>::new(data, ColumnCount::TWELVE).unwrap();
    let mut mean = [0.0f32; 12];
    let mut found = 0;
    assert_no_alloc(|| {
        for _ in 0..10 {
            mean_chroma(grid.as_view(), SpectrumMut::of_classes(&mut mean));
            let e = estimate_key(KeyProfile::Temperley, Spectrum::of_classes(&mean)).unwrap();
            found += usize::from(e.confidence.get() >= 0.0);
        }
    });
    assert_eq!(found, 10);
}

/// The scores of a frame against the triad table allocate nothing once the table is built.
#[test]
fn the_chord_scores_of_a_frame_run_without_allocating() {
    use tutti_dsp_tonal::ChordTemplates;

    let templates = ChordTemplates::triads();
    let mut frame = [0.0f32; 12];
    [0, 4, 7].iter().for_each(|&t| frame[t] = 1.0);
    let mut poisoned = frame;
    poisoned[1] = f32::NAN;
    let mut scores = [0.0f64; 25];
    let mut total = 0.0;
    assert_no_alloc(|| {
        for _ in 0..10 {
            templates
                .scores(Spectrum::of_classes(&frame), &mut scores)
                .unwrap();
            total += scores[0];
            templates
                .scores(Spectrum::of_classes(&poisoned), &mut scores)
                .unwrap();
            total += scores[24];
        }
    });
    assert!((total - 20.0).abs() < 1e-9);
}
