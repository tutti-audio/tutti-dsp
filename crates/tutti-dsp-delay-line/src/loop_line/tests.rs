//! A comb and an all-pass after a skip are ones that were reset, however the frames that follow
//! are cut into blocks and single ticks.

use core::num::NonZeroUsize;

use tutti_dsp_processor::StatefulProcessor;
use tutti_units::{AllPassCoefficient, Bipolar, Samples};

use crate::{AllPassFilter, AllPassForm, CombFilter, CombForm};

/// Loud input that does not repeat for a while.
fn frame(n: usize) -> f64 {
    ((n * 37 + 11) % 101) as f64 / 101.0 - 0.5
}

/// Runs `skipped` and `reset` on the same frames, `frames` of them, in blocks of the sizes of
/// `blocks` in turn, a size of 0 being one `tick`, and asserts that they say the same.
fn agree<P>(
    skipped: &mut P,
    reset: &mut P,
    frames: usize,
    blocks: &[usize],
    block: impl Fn(&mut P, &mut [f64]),
    tick: impl Fn(&mut P, f64) -> f64,
) {
    let mut at = 0;
    let mut sizes = blocks.iter().cycle();
    while at < frames {
        let n = *sizes.next().expect("a size");
        if n == 0 {
            assert_eq!(tick(skipped, frame(at)), tick(reset, frame(at)), "{at}");
            at += 1;
        } else {
            let mut x: Vec<f64> = (at..at + n).map(frame).collect();
            let mut y = x.clone();
            block(skipped, &mut x);
            block(reset, &mut y);
            assert_eq!(x, y, "from {at}");
            at += n;
        }
    }
}

const CUTS: [&[usize]; 4] = [&[64], &[0], &[3, 0, 8, 1, 0, 0, 13], &[0, 0, 0, 0, 0, 32]];

#[test]
fn a_skipped_comb_is_a_reset_one() {
    for delay in [1, 2, 5, 40] {
        for form in [CombForm::Feedforward, CombForm::Feedback] {
            for (before, blocks) in [0, delay + 3, 5 * delay + 30]
                .into_iter()
                .flat_map(|before| CUTS.map(|blocks| (before, blocks)))
            {
                let new = || {
                    CombFilter::<f64>::new(
                        form,
                        NonZeroUsize::new(delay).expect("not zero"),
                        Bipolar::new(0.8).expect("in range"),
                    )
                };
                let (mut skipped, mut reset) = (new(), new());
                for n in 0..before {
                    skipped.tick(frame(n));
                }
                // Twice: the second skip while the line still holds what is from before the first.
                for heard in [2, 6 * delay + 40] {
                    StatefulProcessor::advance(&mut skipped, Samples::new(1));
                    reset.reset();
                    assert!(skipped.is_at_rest());
                    agree(
                        &mut skipped,
                        &mut reset,
                        heard,
                        blocks,
                        CombFilter::process,
                        CombFilter::tick,
                    );
                }
            }
        }
    }
}

#[test]
fn a_skipped_all_pass_is_a_reset_one() {
    // 4 frames is the delay whose blocks are run side by side.
    for delay in [1, 2, 4, 5, 40] {
        for form in [AllPassForm::Lattice, AllPassForm::Freeverb] {
            for (before, blocks) in [0, delay + 3, 5 * delay + 30]
                .into_iter()
                .flat_map(|before| CUTS.map(|blocks| (before, blocks)))
            {
                let new = || {
                    AllPassFilter::<f64>::new(
                        form,
                        NonZeroUsize::new(delay).expect("not zero"),
                        AllPassCoefficient::new(0.7).expect("in range"),
                    )
                };
                let (mut skipped, mut reset) = (new(), new());
                for n in 0..before {
                    skipped.tick(frame(n));
                }
                for heard in [2, 6 * delay + 40] {
                    StatefulProcessor::advance(&mut skipped, Samples::new(1));
                    reset.reset();
                    assert!(skipped.is_at_rest());
                    agree(
                        &mut skipped,
                        &mut reset,
                        heard,
                        blocks,
                        AllPassFilter::process,
                        AllPassFilter::tick,
                    );
                }
            }
        }
    }
}
