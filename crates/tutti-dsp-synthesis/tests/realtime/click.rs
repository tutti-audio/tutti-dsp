use assert_no_alloc::assert_no_alloc;
use tutti_dsp_synthesis::{Click, ClickControls, ClickKind};
use tutti_units::{SampleRate, Samples};

#[test]
fn a_click_is_triggered_and_played_without_allocating() {
    let mut click = Click::new(SampleRate::HZ_48000, ClickControls::DEFAULT);
    let mut block = [0.0f32; 512];
    assert_no_alloc(|| {
        click.retarget(&ClickControls::DEFAULT);
        click.trigger(ClickKind::Accent);
        click.process(&mut block);
        click.trigger(ClickKind::Normal);
        click.advance(Samples::new(64));
        let _ = click.tail(tutti_units::Db::new(-60.0));
        click.process(&mut block);
        click.reset();
        let _: f32 = click.tick();
    });
    assert!(block.iter().any(|&y| y != 0.0));
}
