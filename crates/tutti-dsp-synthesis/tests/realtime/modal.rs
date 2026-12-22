//! A modal bank renders, retargets, reports its tail and resets without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_synthesis::{MAX_MODES, ModalBank, ModalControls, ModalSignals, Mode, Modes};
use tutti_units::{Db, Gain, Hz, SampleRate, Samples, Seconds};

#[test]
fn a_bank_runs_its_blocks_without_allocating() {
    let modes: Vec<Mode> = (1..=MAX_MODES)
        .map(|k| Mode::new(Hz::new(110.0 * k as f64), Seconds::new(0.5), Gain::UNITY))
        .collect();
    let mut bank = ModalBank::<f32>::new(
        &Modes::try_from(&modes[..]).unwrap(),
        ChannelCount::STEREO,
        SampleRate::HZ_48000,
    );
    let mut input = vec![0.0f32; 2 * 256];
    input[0] = 1.0;
    let mut output = vec![0.0f32; 2 * 256];
    let moving: Vec<f32> = (0..256).map(|i| (i as f32 * 0.1).sin()).collect();
    assert_no_alloc(|| {
        for k in 0..50 {
            bank.retarget(&ModalControls {
                frequency: Hz::new(100.0 + 20.0 * f64::from(k)),
                decay: Seconds::new(0.5),
            });
            let mut block = Block::new(
                Planes::new(&input, ChannelCount::STEREO).unwrap(),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            bank.process(&mut block).unwrap();
            let floor = Db::new(-120.0);
            let _ = (
                bank.tail(floor),
                bank.latency(),
                bank.width(),
                bank.is_at_rest(),
            );
        }
        // A signal drives the bank, then skipped frames: no allocation either.
        let mut block = Block::new(
            Planes::new(&input, ChannelCount::STEREO).unwrap(),
            PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
        let signal = Modulation {
            law: Offset::Octaves,
            frames: &moving,
        };
        bank.process_modulated(
            ModalSignals {
                frequency: signal,
                decay: signal,
            },
            &mut block,
        )
        .unwrap();
        bank.advance(Samples::new(100));
        bank.jump_to_target();
        bank.reset();
        // Controls that are not numbers leave the modes as configured, and the bank still renders.
        bank.retarget(&ModalControls {
            frequency: Hz::new(f64::NAN),
            decay: Seconds::new(f64::NAN),
        });
        let mut block = Block::new(
            Planes::new(&input, ChannelCount::STEREO).unwrap(),
            PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
        bank.process(&mut block).unwrap();
    });
}
