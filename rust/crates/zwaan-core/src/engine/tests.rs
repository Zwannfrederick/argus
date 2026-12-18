use super::*;

fn assert_send<T: Send>() {}
fn assert_sync<T: Sync>() {}

#[test]
fn thread_safety_traits_match_contract() {
    assert_send::<NativeEngine>();
    assert_sync::<NativeEngine>();
    assert_send::<NativeModel>();
    assert_sync::<NativeModel>();
    assert_send::<CancelToken>();
    assert_sync::<CancelToken>();
    assert_send::<NativeContext>();
}

#[test]
fn stream_text_filter_handles_utf8_and_stop_sequences() {
    let mut f = StreamTextFilter::new(vec!["<turn|>".to_string(), "\nUser:".to_string()]);
    // Split a 3-byte UTF-8 Turkish character 'ğ' (0xC4 0x9F) across two token pieces.
    assert_eq!(f.push_bytes(b"Sa\xc4"), "Sa");
    assert_eq!(f.push_bytes(b"\x9flam "), "ğlam ");
    // Partial stop prefix held back until resolved.
    assert_eq!(f.push_bytes(b"ok<tu"), "ok");
    assert_eq!(f.push_bytes(b"rn|>extra"), "");
    assert!(f.is_stopped());
    assert_eq!(f.finish(), "");

    let mut f2 = StreamTextFilter::new(vec!["STOP".to_string()]);
    assert_eq!(f2.push_bytes(b"hello ST"), "hello ");
    assert_eq!(f2.push_bytes(b"AR"), "STAR");
    assert_eq!(f2.finish(), "");
}
