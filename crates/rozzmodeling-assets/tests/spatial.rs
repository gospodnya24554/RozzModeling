use rozzmodeling_assets::PayloadLru;
#[test]
fn memory_admission_evicts_least_recent_not_oldest_birth_and_rejects_before_read() {
    let mut c = PayloadLru::new(8).unwrap();
    c.get_or_load(1, 4, || Ok(vec![1; 4])).unwrap();
    c.get_or_load(2, 4, || Ok(vec![2; 4])).unwrap();
    c.get_or_load(1, 4, || panic!("reread on hit")).unwrap();
    c.get_or_load(3, 4, || Ok(vec![3; 4])).unwrap();
    assert_eq!((c.bytes(), c.evictions(), c.hits()), (8, 1, 1));
    c.get_or_load(1, 4, || panic!("recent payload was evicted"))
        .unwrap();
    assert!(c
        .get_or_load(4, 9, || panic!("overbudget input was read"))
        .is_err());
    c.get_or_load(2, 4, || Ok(vec![2; 4])).unwrap();
    assert_eq!(c.evictions(), 2);
    assert!(c
        .get_or_load(2, 3, || panic!("inconsistent extent"))
        .is_err());
    c.get_or_load(2, 4, || panic!("refusal changed cache"))
        .unwrap();
    c.get_or_load(4, 8, || Ok(vec![4; 8])).unwrap();
    assert_eq!(c.bytes(), 8);
    assert!(c.get_or_load(5, 2, || Ok(vec![1; 3])).is_err());
    assert_eq!(c.bytes(), 0);
}
