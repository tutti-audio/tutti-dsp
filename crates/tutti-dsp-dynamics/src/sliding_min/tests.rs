use tutti_dsp_fixtures::noise;

use super::*;

/// The queue answers the minimum of the last `window` values, found here by looking at all of
/// them, for every window from 1 to 40 over seeded noise.
#[test]
fn it_is_the_minimum_over_the_last_window_values() {
    let values: Vec<f64> = noise(500, 3);
    for window in 1..=40 {
        let mut queue = SlidingMinimum::<f64>::new(window);
        for (i, &v) in values.iter().enumerate() {
            let from = (i + 1).saturating_sub(window);
            let want = values[from..=i]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            assert_eq!(queue.push(v), want, "window {window} frame {i}");
        }
    }
}

/// A rising run keeps every value in the queue and a falling one keeps one: neither overflows the
/// `window` entries it was built with, and a repeated value does not pile up.
#[test]
fn the_queue_never_holds_more_than_its_window() {
    let mut queue = SlidingMinimum::<f32>::new(8);
    for i in 0..100 {
        queue.push(i as f32);
        assert!(queue.len <= 8);
    }
    for i in 0..100 {
        queue.push(-(i as f32));
        assert_eq!(queue.len, 1);
    }
    for _ in 0..100 {
        queue.push(5.0);
        assert!(queue.len <= 8);
    }
}

/// Clearing forgets the values: the minimum after it is of what follows only.
#[test]
fn clear_forgets_the_values() {
    let mut queue = SlidingMinimum::<f32>::new(4);
    queue.push(-9.0);
    queue.clear();
    assert_eq!(queue.push(2.0), 2.0);
}
