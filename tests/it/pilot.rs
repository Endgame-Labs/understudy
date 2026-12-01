//! The production pilot's scorer: the Python block under "Scoring" in `docs/production-pilot.md`, extracted from the doc
//! and run with `python3` (skipped when there is none) on a fixed capture log and on capture logs written by `serve`.

use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;
use understudy::demo;
use understudy::encoder::state_hash;
use understudy::serve::{self, ServeMode};

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("understudy-pilot-{name}-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The scorer, exactly as the doc shows it.
fn scorer() -> String {
    let doc = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/production-pilot.md")).unwrap();
    let at = doc.find("\n### Scoring\n").expect("a Scoring section in docs/production-pilot.md");
    let rest = &doc[at..];
    let start = rest.find("```python\n").expect("a python block under Scoring") + "```python\n".len();
    let end = rest[start..].find("\n```").expect("the end of the python block");
    rest[start..start + end + 1].to_string()
}

fn python() -> Option<&'static str> {
    Command::new("python3").arg("--version").output().ok().filter(|o| o.status.success()).map(|_| "python3")
}

/// Run the doc's scorer on `capture` and `labels` (JSON lines) for `question`; None when there is no python3.
fn score(dir: &Path, capture: &[Value], labels: &[Value], question: &str) -> Option<String> {
    let Some(py) = python() else {
        eprintln!("pilot: no python3, skipping the scorer test");
        return None;
    };
    std::fs::write(dir.join("pilot_eval.py"), scorer()).unwrap();
    for (name, rows) in [("capture.jsonl", capture), ("labels.jsonl", labels)] {
        let mut f = std::fs::File::create(dir.join(name)).unwrap();
        for r in rows {
            writeln!(f, "{r}").unwrap();
        }
    }
    let out = Command::new(py).current_dir(dir).args(["pilot_eval.py", "capture.jsonl", "labels.jsonl", question]).output().unwrap();
    assert!(out.status.success(), "the scorer failed: {}", String::from_utf8_lossy(&out.stderr));
    Some(String::from_utf8(out.stdout).unwrap())
}

fn read_jsonl(p: &Path) -> Vec<Value> {
    std::fs::read_to_string(p).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

#[test]
fn the_scorer_counts_forwarded_requests_and_scores_their_lead_labels() {
    // one request forwarded for an opaque second question, one with no understudent prediction: `serve` forwards both
    let capture = [
        json!({"kind":"request","status":200,"ts":"2026-12-01T00:00:00Z","mode":"shadow","state_sha":"a","upstream_ms":10,"questions":[{"name":"urgent","opaque":false,"lead":"false","understudent":{"would_answer_local":true,"label":"true"}},{"name":"extra","opaque":true}]}),
        json!({"kind":"request","status":200,"ts":"2026-12-01T00:00:01Z","mode":"shadow","state_sha":"b","upstream_ms":10,"questions":[{"name":"urgent","opaque":false,"lead":"false"}]}),
    ];
    let labels = [
        json!({"state_sha":"a","question":"urgent","truth":"false"}),
        json!({"state_sha":"b","question":"urgent","truth":"false"}),
    ];
    let dir = tmp("fixture");
    let Some(out) = score(&dir, &capture, &labels, "urgent") else { return };
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "requests 2, local 0 (0.0%), agreement with the lead 0/0", "{out}");
    assert_eq!(lines[1], "accuracy: served 100.00% of 2, lead 100.00% of 2", "{out}");
    assert_eq!(lines[2], "truth false: served {'false': 2}, error rate served 0.00%, lead 0.00%", "{out}");
    assert_eq!(lines[3], "lead upstream_ms p50 10 p99 10; local latency_ms p50 None p99 None", "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The scorer's first two lines: (requests, local) and the served accuracy's "P% of N".
fn summary(out: &str) -> (usize, usize, String) {
    let first = out.lines().next().unwrap();
    let n = |s: &str| s.parse::<usize>().unwrap();
    let w: Vec<&str> = first.split([' ', ',']).filter(|s| !s.is_empty()).collect();
    let served = out.lines().nth(1).unwrap().trim_start_matches("accuracy: served ").split(", lead").next().unwrap().to_string();
    (n(w[1]), n(w[3]), served)
}

/// The demo's traffic through `serve` in `mode`, with a capture log; every `opaque_every`th request also carries a
/// question the learners do not understand. Returns the capture's request lines, the labels, and the demo summary.
fn demo_capture(mode: ServeMode, opaque_every: usize) -> (PathBuf, Vec<Value>, Vec<Value>, demo::Summary) {
    let ds = demo::Dataset::bundled().unwrap();
    let lead = demo::lead("127.0.0.1:0").unwrap();
    let dir = tmp("demo");
    let log = dir.join("capture.jsonl");
    let mut c = demo::serve_config("127.0.0.1:0", &format!("http://{}/v1/systemone", lead.addr)).unwrap();
    c.mode = mode;
    c.capture = Some(log.clone());
    let srv = serve::start(c).unwrap();
    let base = format!("http://{}", srv.addr);
    let s = if opaque_every == 0 {
        demo::send(&base, None, &[], |s| {
            if s.sent % 100 == 0 {
                srv.wait_idle(Duration::from_secs(30));
            }
        })
        .unwrap()
    } else {
        let url = format!("{base}/v1/systemone");
        for (k, (state, _)) in ds.items.iter().enumerate() {
            let mut rq = ds.request(state);
            if k % opaque_every == 0 {
                rq["questions"]["extra"] = json!({"type": "no-such-type"});
            }
            let _ = ureq::post(&url).send_json(rq).unwrap();
            if (k + 1) % 100 == 0 {
                srv.wait_idle(Duration::from_secs(30));
            }
        }
        demo::Summary { sent: ds.items.len(), ..Default::default() }
    };
    assert!(srv.wait_idle(Duration::from_secs(30)));
    srv.stop();
    drop(lead);
    let lines: Vec<Value> = read_jsonl(&log).into_iter().filter(|l| l["kind"] == "request").collect();
    let mut truth: HashMap<String, String> = HashMap::new();
    for (state, t) in &ds.items {
        truth.insert(state_hash(state), ds.options[*t].clone());
    }
    let labels = truth.iter().map(|(sha, t)| json!({"state_sha": sha, "question": demo::NAME, "truth": t})).collect();
    (dir, lines, labels, s)
}

#[test]
fn the_scorer_reads_a_serve_capture_log_and_matches_what_was_served() {
    let (dir, capture, labels, s) = demo_capture(ServeMode::Serve, 0);
    assert_eq!((s.sent, s.errors), (600, 0));
    assert!(s.local > 0, "{s:?}");
    let Some(out) = score(&dir, &capture, &labels, demo::NAME) else { return };
    let (n, local, served) = summary(&out);
    assert_eq!((n, local), (s.sent, s.local), "{out}");
    let ds = demo::Dataset::bundled().unwrap();
    let mut seen: HashMap<String, usize> = HashMap::new();
    let consistent = ds.items.iter().all(|(st, t)| *seen.entry(state_hash(st)).or_insert(*t) == *t);
    if consistent {
        assert_eq!(served, format!("{:.2}% of {}", s.correct as f64 * 100.0 / s.sent as f64, s.sent), "{out}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_scorer_reads_a_shadow_capture_log_and_counts_opaque_requests_as_forwarded() {
    let (dir, capture, labels, _) = demo_capture(ServeMode::Shadow, 3);
    assert_eq!(capture.len(), 600);
    let opaque = |l: &Value| l["questions"].as_array().unwrap().iter().any(|q| q["opaque"] == true);
    let would = |l: &Value| l["questions"].as_array().unwrap().iter().all(|q| q["understudent"]["would_answer_local"] == true);
    assert!(capture.iter().any(|l| !opaque(l) && would(l)), "the question graduated in shadow");
    assert!(capture.iter().any(|l| opaque(l) && l["questions"].as_array().unwrap().iter().any(|q| q["understudent"]["would_answer_local"] == true)), "an opaque request whose own question would answer locally");
    let want = capture.iter().filter(|l| !opaque(l) && would(l)).count();
    let Some(out) = score(&dir, &capture, &labels, demo::NAME) else { return };
    let (n, local, served) = summary(&out);
    assert_eq!((n, local), (600, want), "{out}");
    assert!(served.ends_with(" of 600"), "every request is labeled and scored: {out}");
    let _ = std::fs::remove_dir_all(&dir);
}
