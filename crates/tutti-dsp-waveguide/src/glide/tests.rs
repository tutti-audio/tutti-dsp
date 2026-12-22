use super::*;

/// Every state a glide has: what the next ticks read.
fn state(glide: &Glide) -> (u64, usize, usize, usize) {
    (
        glide.ramp.now().to_bits(),
        glide.left,
        glide.until,
        glide.chunk,
    )
}

/// From every place in glides of every length around the redesign step, `advance(n)` leaves the
/// glide as `n` ticks do and returns the last period they returned.
#[test]
fn advance_is_the_ticks_it_stands_for() {
    for length in 0..=3 * STEP + 1 {
        let mut from = Glide::new(100.0);
        from.start(100.0, 37.3, Samples::new(length));
        for into in 0..=length + 1 {
            for n in 0..=length + STEP + 1 {
                let (mut ran, mut skipped) = (from, from);
                let last = (0..n).filter_map(|_| ran.tick()).last();
                let got = skipped.advance(n);
                assert_eq!(
                    got.map(f64::to_bits),
                    last.map(f64::to_bits),
                    "{length}, {into} in, {n}"
                );
                assert_eq!(state(&skipped), state(&ran), "{length}, {into} in, {n}");
            }
            from.tick();
        }
    }
}
