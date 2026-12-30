//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_processor::check_stateful_processor;
use tutti_dsp_synthesis::{
    Click, ClickControls, ClickKind, FormantControls, FormantFilter, Formants, ModalBank,
    ModalControls, Mode, Modes, Voice, Vowel,
};
use tutti_units::{Db, Gain, Hz, SampleRate, Seconds};

const RATE: SampleRate = SampleRate::HZ_48000;

fn mono<'a>(input: &'a [f32], output: &'a mut [f32]) -> Block<'a, f32> {
    Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length")
}

/// A click reads no input: here a block that starts with sound triggers one.
#[test]
fn click() {
    check_stateful_processor(
        || Click::new(RATE, ClickControls::DEFAULT),
        |click, input, output| {
            if input[0] != 0.0 {
                click.trigger(ClickKind::Accent);
            }
            click.process(output);
        },
    )
    .floor(Db::new(-90.0))
    .run()
    .unwrap();
}

#[test]
fn formant_filter() {
    let controls = |voice, vowel| FormantControls::from(Formants::csound(voice, vowel));
    check_stateful_processor(
        || {
            let formants = Formants::csound(Voice::Tenor, Vowel::A);
            FormantFilter::<f32>::new(&formants, ChannelCount::MONO, RATE)
        },
        |filter, input, output| filter.process(&mut mono(input, output)).expect("mono"),
    )
    .changes(move |filter| filter.retarget(&controls(Voice::Soprano, Vowel::I)))
    .floor(Db::new(-60.0))
    .run()
    .unwrap();
}

#[test]
fn modal_bank() {
    let mode = |frequency, decay| Mode::new(Hz::new(frequency), Seconds::new(decay), Gain::UNITY);
    check_stateful_processor(
        || {
            let modes =
                Modes::try_from(&[mode(220.0, 0.1), mode(610.0, 0.05)][..]).expect("two modes");
            ModalBank::<f32>::new(&modes, ChannelCount::MONO, RATE)
        },
        |bank, input, output| bank.process(&mut mono(input, output)).expect("mono"),
    )
    .changes(|bank| {
        bank.retarget(&ModalControls {
            frequency: Hz::new(330.0),
            decay: Seconds::new(0.2),
        })
    })
    .floor(Db::new(-60.0))
    .run()
    .unwrap();
}
