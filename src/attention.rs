use std::ops::Range;

/// Keys visible from one query in an EG2 backbone layer with right padding.
/// Padded queries are excluded from pooling separately.
pub fn visible_keys(query: usize, valid: usize, sliding: bool) -> Range<usize> {
    if sliding {
        query.saturating_sub(512).min(valid)..query.saturating_add(513).min(valid)
    } else {
        0..valid
    }
}

#[test]
fn window_includes_both_endpoints() {
    assert_eq!(visible_keys(0, 514, true), 0..513);
    assert_eq!(visible_keys(513, 514, true), 1..514);
    assert_eq!(visible_keys(700, 1600, true), 188..1213);
    assert_eq!(visible_keys(513, 511, false), 0..511);
    assert_eq!(visible_keys(513, 511, true), 1..511);
}
