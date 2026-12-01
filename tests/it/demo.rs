//! `understudy demo`: the bundled demo lead, `serve` in front of it, and the bundled traffic.

use understudy::demo;

#[test]
fn the_demo_graduates_its_question_and_answers_locally_with_no_lead_account() {
    let s = demo::run("127.0.0.1:0", None, false).unwrap();
    assert_eq!((s.sent, s.errors), (600, 0));
    let first = s.first_local.expect("the question graduated");
    assert!((100..=300).contains(&first), "first local answer at request {first}");
    assert!(s.local >= 200, "{s:?}");
    assert!(s.local_agree as f64 >= 0.9 * s.local as f64, "local answers agree with the recorded lead: {s:?}");
    // the lead's recorded answers are the reference: the demo's accuracy stays within a point of the lead alone
    assert!((s.correct as i64 - s.lead_correct as i64).abs() <= 6, "{s:?}");
}

#[test]
fn the_demo_prints_the_same_result_on_every_run() {
    // #44: it learns each answer before the next request and seeds its audits, so the documented numbers are exact
    let a = demo::run("127.0.0.1:0", None, false).unwrap();
    let b = demo::run("127.0.0.1:0", None, false).unwrap();
    let key = |s: &demo::Summary| (s.local, s.lead, s.first_local, s.local_agree, s.correct);
    assert_eq!(key(&a), key(&b));
    // the numbers in README.md and docs/getting-started.md
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    assert_eq!((a.local, a.lead, a.first_local), (325, 275, Some(102)), "{a:?}");
}

#[test]
fn the_demo_lead_answers_only_the_bundled_states() {
    let l = demo::lead("127.0.0.1:0").unwrap();
    let ds = demo::Dataset::bundled().unwrap();
    let url = format!("http://{}/v1/systemone", l.addr);
    let ok = ureq::post(&url).send_json(ds.request(&ds.items[0].0)).unwrap();
    let v: serde_json::Value = ok.into_json().unwrap();
    assert!(v["answers"][demo::NAME]["choice"].is_string(), "{v}");
    match ureq::post(&url).send_json(ds.request(&serde_json::json!("a state the dataset does not hold"))) {
        Err(ureq::Error::Status(404, _)) => {}
        other => panic!("{:?}", other.map(|r| r.status())),
    }
}
