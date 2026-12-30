use core::f64::consts::TAU;

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;

/// Frame `n` of a click of `frequency` and `level` with the default envelope at 48 kHz: 48 frames
/// of rise, the fall over the last 480 of 1440.
fn figure(n: usize, frequency: f64, level: f64) -> f64 {
    let envelope = (n as f64 / 48.0)
        .min((1_440.0 - n as f64) / 480.0)
        .clamp(0.0, 1.0);
    level * envelope * (TAU * frequency * n as f64 / 48_000.0).sin()
}

fn render(click: &mut Click, frames: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; frames];
    click.process(&mut out);
    out
}

fn assert_figure(out: &[f64], frequency: f64, level: f64) {
    for (n, &y) in out.iter().enumerate() {
        let want = figure(n, frequency, level);
        assert!((y - want).abs() < 1e-9, "frame {n}: {y}, want {want}");
    }
}

#[test]
fn the_burst_starts_at_the_trigger_frame() {
    for offset in [0, 1, 100, 511] {
        let mut click = Click::new(RATE, ClickControls::DEFAULT);
        let mut block = vec![f64::NAN; 2_048];
        let (before, after) = block.split_at_mut(offset);
        click.process(before);
        click.trigger(ClickKind::Normal);
        click.process(after);
        assert!(block[..offset].iter().all(|&y| y == 0.0));
        assert_figure(&block[offset..], 1_000.0, 0.7);
    }
}

#[test]
fn each_kind_has_its_own_pitch_and_level() {
    let controls = ClickControls {
        accent: ClickTone {
            frequency: Hz::new(2_000.0),
            level: Gain::new(0.5),
        },
        normal: ClickTone {
            frequency: Hz::new(500.0),
            level: Gain::new(0.25),
        },
        ..ClickControls::DEFAULT
    };
    let mut click = Click::new(RATE, controls);
    for (kind, frequency, level) in [
        (ClickKind::Accent, 2_000.0, 0.5),
        (ClickKind::Normal, 500.0, 0.25),
    ] {
        click.trigger(kind);
        let out = render(&mut click, 1_440);
        assert_figure(&out, frequency, level);
        // Between the attack and the release the peak is the level.
        let peak = out[48..960].iter().fold(0.0f64, |m, y| m.max(y.abs()));
        assert!((peak - level).abs() < 1e-9, "{kind:?}: peak {peak}");
    }
}

#[test]
fn every_frame_after_the_tail_is_zero() {
    let mut click = Click::new(RATE, ClickControls::DEFAULT);
    assert_eq!(
        click.tail(tutti_units::Db::new(-60.0)),
        Tail::Finite(Samples::new(1_440))
    );
    click.trigger(ClickKind::Accent);
    let out = render(&mut click, 4_000);
    assert!(out[1_440..].iter().all(|&y| y == 0.0));
    // The tail is no longer than the click: its last frames still sound.
    assert!(out[1_430..1_440].iter().any(|&y| y != 0.0));
}

#[test]
fn a_shorter_retarget_leaves_the_sounding_click_and_its_tail() {
    let mut click = Click::new(RATE, ClickControls::DEFAULT);
    click.trigger(ClickKind::Normal);
    let mut out = render(&mut click, 100);
    click.retarget(&ClickControls {
        length: Seconds::new(0.005),
        normal: ClickTone {
            frequency: Hz::new(3_000.0),
            level: Gain::UNITY,
        },
        ..ClickControls::DEFAULT
    });
    assert_eq!(
        click.tail(tutti_units::Db::new(-60.0)),
        Tail::Finite(Samples::new(1_440))
    );
    out.extend(render(&mut click, 1_340));
    assert_figure(&out, 1_000.0, 0.7);
    assert_eq!(
        click.tail(tutti_units::Db::new(-60.0)),
        Tail::Finite(Samples::new(240))
    );
    click.trigger(ClickKind::Normal);
    let next = render(&mut click, 480);
    // 240 frames under a 480-frame release: the envelope is under a half throughout.
    assert!(next[1..240].iter().any(|&y| y.abs() > 0.3));
    assert!(next[240..].iter().all(|&y| y == 0.0));
}

#[test]
fn a_trigger_while_sounding_restarts_and_adds_nothing() {
    for (first, second) in [
        (ClickKind::Accent, ClickKind::Normal),
        (ClickKind::Normal, ClickKind::Normal),
    ] {
        let mut click = Click::new(RATE, ClickControls::DEFAULT);
        click.trigger(first);
        let _ = render(&mut click, 301);
        click.trigger(second);
        let restarted = render(&mut click, 2_000);
        assert_figure(&restarted, 1_000.0, 0.7);
    }
}

#[test]
fn advance_passes_the_frames_tick_would() {
    for passed in [0, 1, 700, 1_439, 1_440, 5_000, usize::MAX] {
        let mut click = Click::new(RATE, ClickControls::DEFAULT);
        click.trigger(ClickKind::Accent);
        let _ = render(&mut click, 1);
        click.advance(Samples::new(passed));
        let out = render(&mut click, 64);
        for (n, &y) in out.iter().enumerate() {
            let want = figure(n.saturating_add(1).saturating_add(passed), 1_200.0, 1.0);
            assert!((y - want).abs() < 1e-9, "passed {passed}, frame {n}: {y}");
        }
    }
}

#[test]
fn reset_silences_the_click() {
    let mut click = Click::new(RATE, ClickControls::DEFAULT);
    click.trigger(ClickKind::Accent);
    let _ = render(&mut click, 100);
    click.reset();
    assert!(render(&mut click, 2_000).iter().all(|&y| y == 0.0));
}

#[test]
fn values_that_are_not_finite_are_silence() {
    let silent_tone = |frequency: f64, level: f64| ClickControls {
        normal: ClickTone {
            frequency: Hz::new(frequency),
            level: Gain::new(level),
        },
        ..ClickControls::DEFAULT
    };
    let no_length = |length: f64| ClickControls {
        length: Seconds::new(length),
        ..ClickControls::DEFAULT
    };
    for controls in [
        silent_tone(f64::NAN, 1.0),
        silent_tone(1_000.0, f64::INFINITY),
        silent_tone(1_000.0, f64::NAN),
        no_length(f64::INFINITY),
        no_length(f64::NAN),
        no_length(-1.0),
    ] {
        let mut click = Click::new(RATE, controls);
        click.trigger(ClickKind::Normal);
        let out = render(&mut click, 1_500);
        assert!(out.iter().all(|&y| y == 0.0), "{controls:?}");
    }
    assert_eq!(
        Click::new(RATE, no_length(0.0)).tail(tutti_units::Db::new(-60.0)),
        Tail::None
    );
    // Envelope times that are not finite are none: the click is a plain burst.
    let mut click = Click::new(
        RATE,
        ClickControls {
            attack: Seconds::new(f64::NAN),
            release: Seconds::new(f64::INFINITY),
            ..ClickControls::DEFAULT
        },
    );
    click.trigger(ClickKind::Normal);
    let out = render(&mut click, 1_440);
    let want = 0.7 * (TAU * 1_000.0 * 1_435.0 / 48_000.0).sin();
    assert!((out[1_435] - want).abs() < 1e-9);
}
