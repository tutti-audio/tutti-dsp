//! A formant filter renders, retargets, reports its tail and resets without allocating, through a NaN.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_synthesis::{FormantFilter, Formants, Voice, Vowel};
use tutti_units::{Db, Mix, SampleRate};

#[test]
fn a_formant_filter_runs_its_blocks_without_allocating() {
    let rate = SampleRate::HZ_48000;
    let a = Formants::csound(Voice::Alto, Vowel::A);
    let u = Formants::csound(Voice::Bass, Vowel::U);
    let mut filter = FormantFilter::<f32>::new(&a, ChannelCount::STEREO, rate);
    let mut input = vec![0.25f32; 2 * 256];
    input[0] = 1.0;
    let mut output = vec![0.0f32; 2 * 256];
    assert_no_alloc(|| {
        for k in 0..50 {
            filter.retarget(&a.between(&u, Mix::clamped(f64::from(k) / 49.0)));
            if k == 25 {
                input[7] = f32::NAN;
            }
            let mut block = Block::new(
                Planes::new(&input, ChannelCount::STEREO).unwrap(),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            filter.process(&mut block).unwrap();
            if k == 25 {
                input[7] = 0.25;
            }
            let floor = Db::new(-120.0);
            let _ = (
                filter.tail(floor),
                filter.latency(),
                filter.width(),
                filter.is_at_rest(),
            );
        }
        filter.jump_to_target();
        filter.reset();
    });
}
