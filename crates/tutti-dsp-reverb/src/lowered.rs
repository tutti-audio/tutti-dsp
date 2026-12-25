//! What a test of a tail after a control was lowered shares.

use alloc::vec;
use alloc::vec::Vec;

use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::{Db, Tail};

/// The usual floor and one as deep again.
pub(crate) const FLOORS: [Db; 2] = [TAIL_FLOOR, Db::new(-120.0)];

/// Asserts that each of the `stated` tails, one a floor of [`FLOORS`], covers the ring-out of the
/// reverb `render` runs: after the input stops, the last frame of any channel over the floor of an
/// input of peak 1 comes no later.
pub(crate) fn assert_covers(
    case: &str,
    stated: [Tail; 2],
    mut render: impl FnMut(&[f64]) -> Vec<Vec<f64>>,
) {
    let stated = stated.map(|tail| match tail {
        Tail::Finite(frames) => frames.get(),
        other => panic!("{case}: {other:?}"),
    });
    // Past the longer figure by as much again, and half a second more.
    let silence = vec![0.0; 2 * stated[0].max(stated[1]) + 24_000];
    let out = render(&silence);
    for (floor, stated) in FLOORS.into_iter().zip(stated) {
        let level = floor.to_amplitude().get();
        let rung = out
            .iter()
            .filter_map(|c| c.iter().rposition(|y| y.abs() > level))
            .max()
            .map_or(0, |last| last + 1);
        assert!(
            rung <= stated,
            "{case} to {floor:?}: {rung} against {stated}"
        );
    }
}
