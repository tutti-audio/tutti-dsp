//! The cost of one grain of a stereo `f32` stretcher, the call that runs the search: the frames of
//! half a grain in and out, at 48 kHz.

use criterion::{Criterion, criterion_group, criterion_main};
use flush_denormals::with_no_denormals;
use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_wsola::{GrainLength, Wsola, WsolaLayout};
use tutti_units::Samples;

fn grains(c: &mut Criterion) {
    let mut group = c.benchmark_group("wsola_one_grain_stereo");
    let stereo = ChannelCount::STEREO;
    for (name, grain, tolerance) in [
        ("1024_search_480", 1_024, 480),
        ("2048_search_960", 2_048, 960),
    ] {
        let layout =
            WsolaLayout::new(GrainLength::new(grain).unwrap(), Samples::new(tolerance)).unwrap();
        let frames = grain / 2;
        let input: Vec<f32> = tutti_dsp_fixtures::noise(2 * frames, 5)
            .iter()
            .map(|&x| x as f32)
            .collect();
        let mut stretcher = Wsola::<f32>::new(stereo, &layout);
        let mut output = vec![0.0f32; 2 * frames];
        group.bench_function(name, |b| {
            b.iter(|| {
                with_no_denormals(|| {
                    stretcher
                        .process(
                            Planes::new(&input, stereo).unwrap(),
                            PlanesMut::new(&mut output, stereo).unwrap(),
                        )
                        .unwrap()
                })
            });
        });
    }
    group.finish();
}

criterion_group!(benches, grains);
criterion_main!(benches);
