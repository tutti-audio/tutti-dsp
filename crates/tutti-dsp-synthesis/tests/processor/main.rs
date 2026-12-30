//! The answers of each `StatefulProcessor` here are true.

use tutti_dsp_processor::check_stateful_processor;
use tutti_dsp_synthesis::{Click, ClickControls, ClickKind};
use tutti_units::{Db, SampleRate};

const RATE: SampleRate = SampleRate::HZ_48000;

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
