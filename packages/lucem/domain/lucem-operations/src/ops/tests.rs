use super::*;

#[test]
fn ops_round_trip_as_json_and_have_valid_defaults() {
    for op in catalog() {
        let text = serde_json::to_string(&op).unwrap();
        assert!(text.contains(&format!("\"op\":\"{}\"", op.tag())), "{text}");
        assert_eq!(serde_json::from_str::<Op>(&text).unwrap(), op);
        assert!(op.validate().is_ok(), "{}", op.title());
        assert!(!op.inputs().is_empty());
    }
    assert!(
        serde_json::from_str::<Op>(r#"{"op":"gaussian_blur","sigma":1,"sigmaa":2}"#).is_err(),
        "unknown fields fail"
    );
}

#[test]
fn ports_are_typed() {
    assert_eq!(Op::Label {}.inputs()[0].0, PortType::Mask);
    assert_eq!(Op::Label {}.output(), PortType::Labels);
    assert_eq!(Op::Measure {}.inputs().len(), 2);
    assert_eq!(Op::OtsuThreshold { bins: 256 }.output(), PortType::Mask);
}
