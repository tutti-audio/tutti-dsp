use tutti_dsp_window::CosineWindow;

use super::*;

fn kernel(cutoff: f64, crossings: f64) -> WindowedSinc {
    WindowedSinc::new(cutoff, crossings, CosineWindow::BLACKMAN_HARRIS).unwrap()
}

fn rate(r: f64) -> ReadRate {
    ReadRate::new(r).unwrap()
}

/// The table, read between its points, is within `2e-6` of the kernel: linear interpolation at a
/// spacing `h` of a sinc of cutoff at most 1 errs by at most `h^2 pi^2 / 24`, under `1.6e-6` at
/// `h = 1/512`.
#[test]
fn the_table_is_the_kernel() {
    for (cutoff, crossings) in [(1.0, 8.0), (1.0, 32.0), (0.5, 3.3)] {
        let kernel = kernel(cutoff, crossings);
        let band = BandLimit::<f64>::new(&kernel, rate(1.0)).unwrap();
        for n in 0..20_000 {
            let offset = n as f64 * 0.002_137;
            let error = (band.weight(offset) - kernel.weight(offset)).abs();
            // At the half-width the kernel drops to 0 from its window's edge.
            if (offset - kernel.half_width()).abs() > 1.0 / 512.0 {
                assert!(error <= 2e-6, "{error:e} at {offset} of {crossings}");
            }
        }
    }
}

/// A read reaches at most 4096 frames each side: the half-width times the highest rate, which
/// below 1 stretches nothing.
#[test]
fn a_read_longer_than_the_bound_is_refused() {
    let kernel = kernel(1.0, 16.0);
    assert!(BandLimit::<f32>::new(&kernel, rate(256.0)).is_ok());
    assert_eq!(
        BandLimit::<f32>::new(&kernel, rate(256.5)).unwrap_err(),
        BandLimitError::TooLong {
            reach: SampleSpan::new(4104.0).unwrap()
        }
    );
    let wide = self::kernel(1.0, 4096.5);
    assert!(BandLimit::<f32>::new(&wide, rate(0.5)).is_err());
}
