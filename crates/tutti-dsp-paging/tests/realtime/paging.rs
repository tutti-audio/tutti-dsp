use core::num::NonZeroUsize;
use std::collections::VecDeque;

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::ChannelCount;
use tutti_dsp_paging::{Page, PageShape, Step, Swap, paging};
use tutti_dsp_sample::FrameAccess;
use tutti_units::Samples;

/// Planning, sending, installing, reading and answering allocate and free nothing: loads,
/// replacements, refusals and emptied slots.
#[test]
fn paging_allocates_nothing() {
    let shape = PageShape::new(
        Samples::new(4_096),
        ChannelCount::STEREO,
        NonZeroUsize::new(64).unwrap(),
    )
    .unwrap();
    let (mut planner, mut slots) = paging::<f32>(shape, NonZeroUsize::new(4).unwrap(), 2);
    let mut spare: VecDeque<Box<Page<f32>>> = (0..7).map(|_| Page::new(shape)).collect();
    let mut sent: Vec<Swap<f32>> = Vec::with_capacity(8);
    let span = |from: usize, frames: usize| Samples::new(from)..Samples::new(from + frames);
    assert_no_alloc(|| {
        let (mut loads, mut emptied, mut refused) = (0, 0, 0);
        for round in 0..40 {
            // Nothing is wanted every tenth round.
            let wanted = if round % 10 == 9 { 0 } else { 200 };
            let ahead = [span(round * 128, wanted)];
            let target = [span(3_000, wanted)];
            let mut plan = planner.plan();
            refused += usize::from(plan.ahead(&ahead).is_err());
            refused += usize::from(plan.target(&target).is_err());
            loop {
                match plan.step() {
                    Step::Load(loading) => {
                        let Some(page) = spare.pop_back() else { break };
                        let mut filling = loading.fill(page).expect("a page of this shape");
                        filling.plane_mut(1).expect("a channel").fill(0.5);
                        sent.push(filling.send());
                        loads += 1;
                    }
                    Step::Empty(emptying) => {
                        sent.push(emptying.send());
                        emptied += 1;
                    }
                    Step::Waiting | Step::Sent => break,
                }
            }
            for swap in sent.drain(..) {
                let answer = slots.install(swap);
                if let Some(page) = planner.answered(answer).expect("an answer") {
                    spare.push_back(page);
                }
            }
            std::hint::black_box(slots.get(1, round * 128));
        }
        assert!(loads > 0 && emptied > 0 && refused > 0);
    });
}
