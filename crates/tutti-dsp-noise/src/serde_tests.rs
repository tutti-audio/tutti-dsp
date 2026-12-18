//! The `serde` feature: a colour saves by its name and an unknown name is refused.

use crate::NoiseColour;

#[test]
fn a_colour_round_trips_by_name() {
    for (colour, name) in [
        (NoiseColour::White, "White"),
        (NoiseColour::Pink, "Pink"),
        (NoiseColour::Brown, "Brown"),
        (NoiseColour::Blue, "Blue"),
        (NoiseColour::Violet, "Violet"),
    ] {
        let json = serde_json::to_string(&colour).unwrap();
        assert_eq!(json, format!("\"{name}\""));
        assert_eq!(serde_json::from_str::<NoiseColour>(&json).unwrap(), colour);
    }
}

#[test]
fn an_unknown_colour_is_refused() {
    assert!(serde_json::from_str::<NoiseColour>("\"Grey\"").is_err());
    assert!(serde_json::from_str::<NoiseColour>("3").is_err());
}
