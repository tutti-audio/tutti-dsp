//! The late fade: a linear slide to silence over 64 frames and a fade back over 64, whatever the
//! blocks.

use tutti_dsp_paging::LateFade;

/// A rising line, every value of it exact.
fn signal() -> Vec<f32> {
    (0..400).map(|at| (at + 1) as f32 / 512.0).collect()
}

/// Gives [`signal`] on the left and minus half of it on the right, in blocks of `block`, with the
/// frames of `absent` missing.
fn faded(absent: std::ops::Range<usize>, block: usize) -> (Vec<f32>, Vec<f32>, usize) {
    let mut fade = LateFade::<2>::default();
    let mut left = signal();
    let mut right: Vec<f32> = left.iter().map(|x| x * -0.5).collect();
    let missing: Vec<bool> = (0..400).map(|at| absent.contains(&at)).collect();
    let mut replaced = 0;
    for ((l, r), m) in left
        .chunks_mut(block)
        .zip(right.chunks_mut(block))
        .zip(missing.chunks(block))
    {
        for ((l, r), _) in l
            .iter_mut()
            .zip(&mut *r)
            .zip(m)
            .filter(|&(_, &absent)| absent)
        {
            (*l, *r) = (0.0, 0.0);
        }
        replaced += assert_no_alloc::assert_no_alloc(|| fade.apply([l, r], m));
    }
    (left, right, replaced)
}

#[test]
fn a_late_stretch_slides_to_silence_and_fades_back() {
    // The last frame given before the gap is 100/512, and the slide starts from it, whether the
    // gap is in that frame's block or in the next.
    let mut expected = signal();
    for (k, value) in expected[100..164].iter_mut().enumerate() {
        *value = 100.0 / 512.0 * ((63 - k) as f32 / 64.0);
    }
    expected[164..200].fill(0.0);
    for (k, value) in expected[200..264].iter_mut().enumerate() {
        *value *= (k + 1) as f32 / 64.0;
    }
    for block in [400, 100] {
        let (left, right, replaced) = faded(100..200, block);
        assert_eq!(left, expected, "{block}");
        assert_eq!(right, expected.iter().map(|x| x * -0.5).collect::<Vec<_>>());
        assert_eq!(replaced, 100);
    }
}

#[test]
fn the_blocks_do_not_change_a_frame() {
    // A gap shorter than the slide too: the slide finishes before the fade starts.
    for absent in [100..200, 100..110, 0..3, 390..400] {
        let whole = faded(absent.clone(), 400);
        for block in [1, 7, 64, 101] {
            assert_eq!(faded(absent.clone(), block), whole, "{absent:?} {block}");
        }
    }
}

#[test]
fn a_fade_in_that_is_cut_slides_from_what_it_gave() {
    let mut fade = LateFade::<1>::default();
    let mut one = [1.0_f64; 65];
    fade.apply([&mut one[..]], &[true; 65]);
    assert!(!fade.is_sliding());
    // Sixteen frames of the fade in, the last 16/64, and then absent again.
    let mut up = [1.0_f64; 16];
    fade.apply([&mut up[..]], &[false; 16]);
    assert_eq!(up[15], 0.25);
    let mut down = [0.0_f64; 2];
    assert_eq!(fade.apply([&mut down[..]], &[true; 2]), 2);
    assert!(fade.is_sliding());
    assert_eq!(down, [0.25 * 63.0 / 64.0, 0.25 * 62.0 / 64.0]);
}
