//! A grid is walked, read and written, and a bin is measured, without allocating: the views
//! borrow, and only the owned grid's construction allocates.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_spectrum::{
    Band, Bin, ColumnCount, ColumnIndex, Complex, FrameCount, FrameIndex, Grid, GridView,
    magnitude, phase,
};

#[test]
fn a_spectrogram_is_walked_and_measured_without_allocating() {
    let bins = ColumnCount::<Bin>::new(513);
    let mut spectrogram =
        Grid::<Complex<f32>, Bin>::filled(Complex::new(0.0, 0.0), FrameCount::new(16), bins);
    for (n, bin) in spectrogram.as_mut_slice().iter_mut().enumerate() {
        *bin = Complex::new((n as f32 * 0.01).sin(), (n as f32 * 0.02).cos());
    }
    let mut magnitudes = Grid::<f64, Bin>::filled(0.0, FrameCount::new(16), bins);
    let mut bands = Grid::<f64, Band>::filled(0.0, FrameCount::new(16), ColumnCount::new(8));
    assert_no_alloc(|| {
        for _ in 0..10 {
            let view = spectrogram.as_view();
            for (row, mut out) in view.rows().zip(magnitudes.rows_mut()) {
                for (bin, y) in row.iter().zip(out.iter_mut()) {
                    *y = magnitude(*bin) + phase(*bin).get() * 0.0;
                }
            }
            for (row, mut band) in magnitudes.rows().zip(bands.rows_mut()) {
                for (b, y) in band.iter_mut().enumerate() {
                    *y = row.slice(b * 64..(b + 1) * 64).iter().sum();
                }
            }
            let _ = GridView::new(magnitudes.as_slice(), bins).unwrap();
            let _ = bands[(FrameIndex::new(15), ColumnIndex::new(7))];
        }
    });
    assert!(bands.as_slice().iter().all(|&v| v > 0.0));
}
