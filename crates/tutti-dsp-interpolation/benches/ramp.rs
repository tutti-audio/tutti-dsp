//! The ramp's per-frame read, in the loop of a stereo width (mid/side with a ramped width): the
//! open-coded read of one step per frame, the same read through `RampBlock::value_at`, and the
//! iterator. The three must cost the same for `RampBlock` to replace the open-coded protocol.

use std::hint::black_box;

use criterion::{Criterion, criterion_group};
use tutti_dsp_interpolation::Ramp;
use tutti_units::Samples;

const FRAMES: usize = 512;

fn width_loops(c: &mut Criterion) {
    let l: Vec<f32> = (0..FRAMES).map(|i| (i as f32 * 0.01).sin()).collect();
    let r: Vec<f32> = (0..FRAMES).map(|i| (i as f32 * 0.013).cos()).collect();
    let (mut out_l, mut out_r) = (vec![0.0f32; FRAMES], vec![0.0f32; FRAMES]);
    // A ramp of 1024 steps just retargeted: every frame of the block blends.
    let ramp = {
        let mut ramp = Ramp::new(1.0f32).with_steps(Samples::new(1024));
        ramp.retarget(0.0);
        ramp
    };
    let blended = FRAMES;
    let half = 0.5f32;
    let mut group = c.benchmark_group("stereo_width_512_frames");
    group.bench_function("open_coded", |b| {
        b.iter(|| {
            let target = ramp.target();
            for i in 0..FRAMES {
                let w = if i < blended {
                    ramp.value_at(Samples::new(1 + i))
                } else {
                    target
                };
                let (mid, side) = ((l[i] + r[i]) * half, (l[i] - r[i]) * half);
                out_l[i] = mid + w * side;
                out_r[i] = mid - w * side;
            }
            black_box((&out_l, &out_r));
        });
    });
    group.bench_function("block_at", |b| {
        b.iter(|| {
            let block = black_box(ramp).block(Samples::new(FRAMES));
            for i in 0..FRAMES {
                let w = block.value_at(i);
                let (mid, side) = ((l[i] + r[i]) * half, (l[i] - r[i]) * half);
                out_l[i] = mid + w * side;
                out_r[i] = mid - w * side;
            }
            black_box((&out_l, &out_r));
        });
    });
    group.bench_function("block_iterator", |b| {
        b.iter(|| {
            let block = black_box(ramp).block(Samples::new(FRAMES));
            for ((((&l, &r), o_l), o_r), w) in
                l.iter().zip(&r).zip(&mut out_l).zip(&mut out_r).zip(block)
            {
                let (mid, side) = ((l + r) * half, (l - r) * half);
                *o_l = mid + w * side;
                *o_r = mid - w * side;
            }
            black_box((&out_l, &out_r));
        });
    });
    // A ramp at rest: every frame reads the target.
    let rest = Ramp::new(0.8f32);
    group.bench_function("at_rest_open_coded", |b| {
        b.iter(|| {
            let target = rest.target();
            for i in 0..FRAMES {
                let (mid, side) = ((l[i] + r[i]) * half, (l[i] - r[i]) * half);
                out_l[i] = mid + target * side;
                out_r[i] = mid - target * side;
            }
            black_box((&out_l, &out_r));
        });
    });
    group.bench_function("at_rest_block_iterator", |b| {
        b.iter(|| {
            let block = black_box(rest).block(Samples::new(FRAMES));
            for ((((&l, &r), o_l), o_r), w) in
                l.iter().zip(&r).zip(&mut out_l).zip(&mut out_r).zip(block)
            {
                let (mid, side) = ((l + r) * half, (l - r) * half);
                *o_l = mid + w * side;
                *o_r = mid - w * side;
            }
            black_box((&out_l, &out_r));
        });
    });
    group.finish();
}

criterion_group!(benches, width_loops);

/// The benches run as a graph runs its nodes, with denormals flushed to zero: a filter fed a
/// constant otherwise ends in subnormal states, and the figure is the processor's cost of those.
fn main() {
    flush_denormals::with_no_denormals(|| {
        benches();
        Criterion::default().configure_from_args().final_summary();
    });
}
