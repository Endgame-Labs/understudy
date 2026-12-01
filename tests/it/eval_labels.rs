//! `--eval-labels`: an operator's labeled evaluation set lets `auto` veto a candidate whose out-of-sample answers are less
//! accurate than the lead's on the labeled rows of its window. Below the minimum rows nothing is vetoed, and without
//! labels the race is exactly what it was.

use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use understudy::demo;
use understudy::encoder::{Encoder, Fake, Featurizer, NoEncoder, state_hash};
use understudy::evalset::EvalSet;
use understudy::lead::{Lead, Replay};
use understudy::proxy::{Proxy, Settings};
use understudy::question::Question;
use understudy::rng::Xoshiro;
use understudy::serve::{self, ProxyFactory, ServeConfig};
use understudy::understudent::UnderstudentKind;

const H: usize = 16;
const FILLER: &[&str] = &["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu"];

fn noul() -> Question {
    Question::from_wire(&json!({"type": "noul", "instructions": "Did the tool call fail?"}), None).unwrap()
}

/// A stream whose text marker decides the answer, except that the lead (and the truth) flips it on `flip` of the items:
/// every candidate learns the marker, so it answers those items against the lead, which is right.
fn stream(n: usize, seed: u64, flip: f64) -> (Vec<Value>, HashMap<String, usize>) {
    let mut r = Xoshiro::new(seed);
    let mut truth = HashMap::new();
    let lines = (0..n)
        .map(|i| {
            let bad = r.uniform() < 0.3;
            let flipped = r.uniform() < flip;
            let marker = if bad { "error" } else { "ok" };
            let mut w: Vec<&str> = (0..2).map(|_| FILLER[(r.next_u64() % FILLER.len() as u64) as usize]).collect();
            for _ in 0..3 {
                w.insert((r.next_u64() % (w.len() as u64 + 1)) as usize, marker);
            }
            let state = json!({"call": "run", "output": format!("{} {i}", w.join(" "))});
            let yes = bad != flipped;
            truth.insert(state_hash(&state), usize::from(yes));
            let py = if yes { 0.95 } else { 0.05 };
            json!({"id": format!("i{i:04}"), "state": state, "lead_probs": [1.0 - py, py]})
        })
        .collect();
    (lines, truth)
}

fn auto(lines: &[Value]) -> (Proxy, usize) {
    let mut s = Settings::default();
    s.fit.understudent = UnderstudentKind::Auto;
    s.fit.tiers = UnderstudentKind::default_tiers();
    s.cost_us = vec![20.0, 300.0, 40_000.0, 400_000.0];
    let fz = Featurizer::for_understudent(UnderstudentKind::Auto, None, None, None, H).unwrap();
    let probs = lines.iter().map(|l| (l["id"].as_str().unwrap().to_string(), l["lead_probs"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect())).collect();
    let lead = Replay { probs, source: "test".into() };
    let mut p = Proxy::new(s, fz, Arc::new(Fake { hidden: H }), Some(Box::new(lead) as Box<dyn Lead>));
    let si = p.understudent("q", &noul());
    (p, si)
}

/// A label file in the production pilot's format for the states in `which`.
fn labels(truth: &HashMap<String, usize>, which: impl Fn(&str) -> bool) -> String {
    let mut rows: Vec<String> = truth
        .iter()
        .filter(|(s, _)| which(s))
        .map(|(s, &t)| json!({"state_sha": s, "question": "q", "truth": if t == 1 { "true" } else { "false" }}).to_string())
        .collect();
    rows.sort();
    rows.join("\n")
}

fn run(p: &mut Proxy, lines: &[Value]) -> (Value, Vec<Value>) {
    let input: String = lines.iter().map(|l| l.to_string() + "\n").collect();
    let mut out = vec![];
    let sum = understudy::replay::run(p, input.as_bytes(), &mut out).unwrap();
    let rows = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| {
            let mut v: Value = serde_json::from_str(l).unwrap();
            v.as_object_mut().unwrap().remove("understudent_us");
            v
        })
        .collect();
    (sum, rows)
}

#[test]
fn a_candidate_less_accurate_than_the_lead_on_the_labels_is_vetoed() {
    let (lines, truth) = stream(400, 11, 0.05);
    // without labels keywords graduates and serves (its disagreements with the lead are within the agreement bar)
    let (mut p, si) = auto(&lines);
    let (sum, _) = run(&mut p, &lines);
    assert_eq!(sum["serving"], "keywords", "{}", p.understudents[si].race);
    assert_eq!(p.understudents[si].status()["labels"]["supplied"], false);
    // with every state labeled: each graduated candidate answers the flipped items against the right lead and is vetoed
    // (a zero margin: any loss whose bound is below zero)
    let (mut p, si) = auto(&lines);
    p.set_eval(Some(EvalSet::parse(&labels(&truth, |_| true), "test", 0.0, 50).unwrap()));
    let (sum, _) = run(&mut p, &lines);
    let st = &p.understudents[si];
    let race = st.race.as_array().unwrap();
    let kw = race.iter().find(|r| r["understudent"] == "keywords").unwrap();
    assert!(!kw["mode"].is_null(), "keywords graduated: {kw}");
    assert_eq!(kw["labels"]["vetoed"], true, "{kw}");
    assert!(kw["labels"]["change"].as_f64().unwrap() < 0.0 && kw["labels"]["lead_accuracy"] == json!(1.0), "{kw}");
    for r in race.iter().filter(|r| !r["mode"].is_null()) {
        assert_eq!(r["labels"]["vetoed"], true, "every graduated candidate learned the marker: {r}");
    }
    assert!(sum["serving"].is_null(), "{}", sum["serving"]);
    assert_eq!(sum["serving_history"].as_array().unwrap().last().unwrap()["understudent"], "none");
    assert!(st.serving_idx.is_none() && st.lead_only.is_none(), "vetoed is not lead-only: the question keeps learning");
    let l = &st.status()["labels"];
    assert_eq!((l["supplied"].clone(), l["labeled_states"].clone(), l["in_window"].clone()), (json!(true), json!(400), json!(400)));
    assert!(l["vetoed"].as_array().unwrap().contains(&json!("keywords")), "{l}");
    // the refit report carries the summary too
    assert_eq!(sum["refits"].as_array().unwrap().last().unwrap()["race"], st.race);
}

#[test]
fn below_the_minimum_rows_nothing_is_vetoed() {
    let (lines, truth) = stream(400, 11, 0.05);
    // 30 labeled states: under the 50 a veto needs
    let mut keep: Vec<&String> = truth.keys().collect();
    keep.sort();
    let keep: std::collections::HashSet<&str> = keep.into_iter().take(30).map(String::as_str).collect();
    let (mut p, si) = auto(&lines);
    p.set_eval(Some(EvalSet::parse(&labels(&truth, |s| keep.contains(s)), "test", 0.02, 50).unwrap()));
    let (sum, _) = run(&mut p, &lines);
    assert_eq!(sum["serving"], "keywords");
    let kw = p.understudents[si].race.as_array().unwrap().iter().find(|r| r["understudent"] == "keywords").unwrap().clone();
    assert_eq!(kw["labels"]["vetoed"], false);
    assert!(kw["labels"]["rows"].as_u64().unwrap() <= 30 && kw["labels"]["why"].as_str().unwrap().contains("under the 50"), "{kw}");
    assert_eq!(p.understudents[si].status()["labels"]["vetoed"], json!([]));
}

#[test]
fn labels_that_never_veto_and_no_labels_give_the_same_decisions() {
    let (lines, truth) = stream(400, 12, 0.0);
    let (mut a, _) = auto(&lines);
    let (sum_a, rows_a) = run(&mut a, &lines);
    let (mut b, si) = auto(&lines);
    b.set_eval(Some(EvalSet::parse(&labels(&truth, |_| true), "test", 0.02, 50).unwrap()));
    let (sum_b, rows_b) = run(&mut b, &lines);
    assert_eq!(rows_a, rows_b);
    assert_eq!((sum_a["serving"].clone(), sum_a["serving_history"].clone()), (sum_b["serving"].clone(), sum_b["serving_history"].clone()));
    let kw = b.understudents[si].race.as_array().unwrap().iter().find(|r| r["understudent"] == "keywords").unwrap().clone();
    assert_eq!((kw["labels"]["vetoed"].clone(), kw["labels"]["change"].clone()), (json!(false), json!(0.0)), "{kw}");
    // without labels the race records carry no label fields at all
    assert!(a.understudents[0].race.as_array().unwrap().iter().all(|r| r.get("labels").is_none()));
    // set_eval(None) goes back to the unlabeled behavior
    b.set_eval(None);
    assert_eq!(b.understudents[si].status()["labels"]["supplied"], false);
}

#[test]
fn a_label_for_a_class_the_question_does_not_have_is_counted_and_ignored() {
    let e = EvalSet::parse("{\"state_sha\": \"x\", \"question\": \"q\", \"truth\": \"perhaps\"}\n{\"state_sha\": \"y\", \"question\": \"q\", \"truth\": 1}", "test", 0.02, 50).unwrap();
    let (mut p, si) = auto(&[]);
    p.set_eval(Some(e));
    let l = &p.understudents[si].status()["labels"];
    assert_eq!((l["labeled_states"].clone(), l["unusable"].clone()), (json!(1), json!(1)));
}

/// `serve` reports each learner's labels in /status: the bundled demo traffic through an `auto` (keywords only) proxy.
fn demo_status(with_labels: bool) -> Value {
    let ds = demo::Dataset::bundled().unwrap();
    // serve names a question by its spec hash (the `spec_hash` of /status and the capture log)
    let key = Question::from_wire(&ds.question, None).unwrap().key();
    let label_text: String = ds
        .items
        .iter()
        .map(|(st, t)| json!({"state_sha": state_hash(st), "question": key, "truth": ds.options[*t]}).to_string() + "\n")
        .collect();
    let lead = demo::lead("127.0.0.1:0").unwrap();
    let factory: ProxyFactory = Arc::new(move |_, lead| {
        let enc: Arc<dyn Encoder> = Arc::new(NoEncoder);
        let mut s = Settings::default();
        s.fit.understudent = UnderstudentKind::Auto;
        s.fit.tiers = vec![UnderstudentKind::Keywords];
        let fz = Featurizer::for_understudent(UnderstudentKind::Auto, None, None, None, enc.hidden())?;
        let mut p = Proxy::new(s, fz, enc, Some(lead));
        if with_labels {
            p.set_eval(Some(EvalSet::parse(&label_text, "labels.jsonl", 0.02, 50)?));
        }
        Ok(p)
    });
    let mut c: ServeConfig = demo::serve_config("127.0.0.1:0", &format!("http://{}/v1/systemone", lead.addr)).unwrap();
    c.factory = factory;
    let srv = serve::start(c).unwrap();
    demo::send(&format!("http://{}", srv.addr), Some(300), &[], |_| {
        srv.wait_idle(Duration::from_secs(30));
    })
    .unwrap();
    srv.wait_idle(Duration::from_secs(30));
    let r: Value = ureq::get(&format!("http://{}/status", srv.addr)).call().unwrap().into_json().unwrap();
    srv.stop();
    r["namespaces"][0]["learners"][0]["labels"].clone()
}

#[test]
fn serve_status_reports_the_labels_per_learner() {
    let l = demo_status(true);
    assert_eq!((l["supplied"].clone(), l["source"].clone(), l["labeled_states"].clone()), (json!(true), json!("labels.jsonl"), json!(600)), "{l}");
    assert!(l["in_window"].as_u64().unwrap() >= 200 && l["vetoed"].is_array(), "{l}");
    let l = demo_status(false);
    assert_eq!(l["supplied"], false, "{l}");
    assert!(l["note"].as_str().unwrap().contains("agreement with the lead alone"));
}
