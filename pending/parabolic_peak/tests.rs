use super::*;

/// The parabola `y = c - k (x - v)^2` sampled at -1, 0, 1 has its vertex at
/// offset `v` and value `c`, for any `v` within half a spacing.
#[test]
fn the_vertex_of_a_sampled_parabola_is_its_offset_and_height() {
    for &(c, k, v) in &[(0.0_f64, 1.0, 0.3), (2.0, 0.5, -0.45), (-1.0, 3.0, 0.0)] {
        let y = |x: f64| c - k * (x - v) * (x - v);
        let peak = parabolic_peak(y(-1.0), y(0.0), y(1.0));
        assert!(
            (peak.offset - v).abs() < 1e-12,
            "offset {} vs {v}",
            peak.offset
        );
        assert!(
            (peak.value - c).abs() < 1e-12,
            "value {} vs {c}",
            peak.value
        );
    }
}

/// A middle sample below a neighbour puts the vertex past it: the points
/// -4, -1, 0 (whose vertex lies at offset 1) clamp to half a spacing.
#[test]
fn a_vertex_beyond_half_a_spacing_is_clamped_to_it() {
    let peak = parabolic_peak(-4.0_f32, -1.0, -0.0);
    assert_eq!(peak.offset, 0.5);
    let peak = parabolic_peak(-0.0_f32, -1.0, -4.0);
    assert_eq!(peak.offset, -0.5);
}

/// Three points that do not bend down have no vertex: a flat top, a
/// minimum and a NaN give offset 0 at the middle sample.
#[test]
fn a_flat_top_a_minimum_and_a_nan_have_no_vertex() {
    for (a, b, c) in [(1.0_f32, 1.0, 1.0), (1.0, 0.0, 2.0), (f32::NAN, 1.0, 0.0)] {
        let peak = parabolic_peak(a, b, c);
        assert_eq!((peak.offset, peak.value), (0.0, b));
    }
}
