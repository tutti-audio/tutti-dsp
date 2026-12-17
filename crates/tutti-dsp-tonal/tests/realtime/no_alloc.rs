//! The chroma of a frame allocates nothing once the folder is built.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_tonal::{ChromaConfig, ChromaFolder, TuningEstimate};
use tutti_spectrum::{Bin, ColumnCount, PitchClass, Spectrum, SpectrumMut};
use tutti_units::{Cents, Hz};

#[test]
fn the_chroma_of_a_frame_runs_without_allocating() {
    let folder = ChromaFolder::new(
        ChromaConfig::default(),
        ColumnCount::<Bin>::new(1025),
        Hz::new(10.0),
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
