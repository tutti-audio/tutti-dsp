use super::*;

/// The curve passes through its inner taps at `t = 0` and `t = 1`. For the taps -1, 0, 1, 8 the
/// coefficients are `c1 = 1`, `c2 = -3`, `c3 = 3`, so the curve is `3t^3 - 3t^2 + t` and its
/// midpoint is 0.125.
#[test]
fn passes_through_its_inner_taps_and_follows_the_cubic() {
    let (y0, y1, y2, y3) = (-1.0, 0.0, 1.0, 8.0);
    assert_eq!(cubic_hermite(y0, y1, y2, y3, 0.0), y1);
    assert_eq!(cubic_hermite(y0, y1, y2, y3, 1.0), y2);
    assert_eq!(cubic_hermite(y0, y1, y2, y3, 0.5), 0.125);
}

/// A xorshift64 generator: the same samples on every run.
struct Prng(u64);

impl Prng {
    /// The next value in `-1..1`.
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

/// The result is `y1` at `t = 0` and `y2` at `t = 1` to the bit, for random taps, in `f64` and in
/// `f32` (where the Horner form `((c3 t + c2) t + c1) t + c0` misses `y2` in about 59 % of cases).
#[test]
fn the_ends_are_the_inner_taps_to_the_bit_for_random_taps() {
    let mut rng = Prng(0x9E37_79B9_7F4A_7C15);
    for _ in 0..200_000 {
        let y: [f64; 4] = core::array::from_fn(|_| rng.next());
        assert_eq!(cubic_hermite(y[0], y[1], y[2], y[3], 0.0), y[1], "{y:?}");
        assert_eq!(cubic_hermite(y[0], y[1], y[2], y[3], 1.0), y[2], "{y:?}");
        let f = y.map(|v| v as f32);
        assert_eq!(cubic_hermite(f[0], f[1], f[2], f[3], 0.0), f[1], "{f:?}");
        assert_eq!(cubic_hermite(f[0], f[1], f[2], f[3], 1.0), f[2], "{f:?}");
    }
}

/// Between the ends the Hermite basis is the cubic of the Catmull-Rom coefficients, to rounding:
/// `c3 t^3 + c2 t^2 + c1 t + c0` with `c1 = (y2 - y0) / 2`, `c2 = y0 - 5/2 y1 + 2 y2 - y3 / 2`
/// and `c3 = (y3 - y0) / 2 + 3/2 (y1 - y2)`.
#[test]
fn between_the_ends_it_is_the_catmull_rom_cubic() {
    let mut rng = Prng(7);
    for _ in 0..20_000 {
        let y: [f64; 4] = core::array::from_fn(|_| rng.next());
        let t = rng.next().abs();
        let c1 = 0.5 * (y[2] - y[0]);
        let c2 = y[0] - 2.5 * y[1] + 2.0 * y[2] - 0.5 * y[3];
        let c3 = 0.5 * (y[3] - y[0]) + 1.5 * (y[1] - y[2]);
        let want = ((c3 * t + c2) * t + c1) * t + y[1];
        let got = cubic_hermite(y[0], y[1], y[2], y[3], t);
        assert!(
            (got - want).abs() < 1e-14,
            "{y:?} at {t}: {got} against {want}"
        );
    }
}
