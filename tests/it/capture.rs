//! The capture log's rotation (`--capture-max-mib`, `--capture-keep`) while `serve` handles concurrent requests: every
//! record lands whole in one segment, none is lost, the retention bound holds, and every segment is `0600`.

use serde_json::{Value, json};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use understudy::capture::CaptureLog;
use understudy::encoder::{Encoder, Featurizer, NoEncoder};
use understudy::proxy::{Proxy, Settings};
use understudy::serve::{ProxyFactory, Route, ServeConfig, ServeMode, http, start};
use understudy::understudent::UnderstudentKind;

/// A System One lead on loopback: `noul` 0.95 when the state mentions "error", else 0.05.
fn lead() -> http::Listener {
    let handler: http::Handler = Arc::new(move |rq: http::Request| {
        let v: Value = serde_json::from_slice(&rq.body).unwrap_or(Value::Null);
        let err = v["state"].as_str().unwrap_or("").contains("error");
        let answers: serde_json::Map<String, Value> = v["questions"].as_object().into_iter().flatten().map(|(k, _)| (k.clone(), json!({"type": "noul", "noul": if err { 0.95 } else { 0.05 }}))).collect();
        let body = serde_json::to_vec(&json!({"model": v["model"], "answers": answers, "usage": {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 1}})).unwrap();
        (http::Response { status: 200, headers: vec![("content-type".into(), "application/json".into())], body, stream: None }, None)
    });
    http::listen("127.0.0.1:0", 256, http::Limits::new(1 << 20), handler).unwrap()
}

fn factory() -> ProxyFactory {
    Arc::new(|_dir, lead| {
        let enc: Arc<dyn Encoder> = Arc::new(NoEncoder);
        let mut s = Settings::default();
        s.fit.understudent = UnderstudentKind::Keywords;
        s.fit.min_examples = 40;
        s.refit_every = 40;
        let fz = Featurizer::for_understudent(UnderstudentKind::Keywords, None, None, None, enc.hidden())?;
        Ok(Proxy::new(s, fz, enc, Some(lead)))
    })
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("understudy-capture-it-{name}-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A shadow-mode server in front of `lead` whose capture log rotates past `max_bytes`, keeping `keep` segments.
fn server(lead: SocketAddr, log: &Path, max_bytes: u64, keep: usize) -> understudy::serve::Server {
    let mut c = ServeConfig::new(factory());
    c.bind = "127.0.0.1:0".into();
    c.mode = ServeMode::Shadow;
    c.routes = vec![Route { name: "lead".into(), pattern: "*".into(), url: format!("http://{lead}/v1/systemone"), bearer: None, chat: None, clef: None, decisions: false, tenant: None }];
    c.capture = Some(log.to_path_buf());
    c.capture_max_bytes = Some(max_bytes);
    c.capture_keep = keep;
    c.timeout = Duration::from_secs(10);
    start(c).unwrap()
}

/// Send `threads * per` requests from `threads` threads at once.
fn load(addr: SocketAddr, threads: usize, per: usize) {
    let hs: Vec<_> = (0..threads)
        .map(|t| {
            std::thread::spawn(move || {
                let ag = ureq::AgentBuilder::new().timeout(Duration::from_secs(20)).build();
                for i in 0..per {
                    let body = json!({"model": "m-1", "state": format!("thread {t} item {i} {}", if i % 3 == 0 { "error" } else { "fine" }), "questions": {"failed": {"type": "noul", "instructions": "Is this tool output an error?", "criteria": {"true": "it reports an error", "false": "it does not"}}}});
                    let r = ag.post(&format!("http://{addr}/v1/systemone")).send_json(body).unwrap();
                    assert_eq!(r.status(), 200);
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
}

/// The active file and every rotated segment that exists, in order.
fn segments(log: &Path) -> Vec<PathBuf> {
    let mut out = vec![log.to_path_buf()];
    let mut n = 1;
    while CaptureLog::segment(log, n).exists() {
        out.push(CaptureLog::segment(log, n));
        n += 1;
    }
    out
}

/// Every record of every segment, each checked to be one whole JSON object, and each file checked to be `0600`.
fn records(log: &Path, max_bytes: u64) -> Vec<Value> {
    let mut out = vec![];
    for f in segments(log) {
        let text = std::fs::read_to_string(&f).unwrap();
        assert!(text.is_empty() || text.ends_with('\n'), "{} ends mid-record", f.display());
        assert!(text.len() as u64 <= max_bytes, "{} is {} bytes, over {max_bytes}", f.display(), text.len());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&f).unwrap().permissions().mode() & 0o777, 0o600, "{}", f.display());
        }
        for l in text.lines() {
            let v: Value = serde_json::from_str(l).unwrap_or_else(|e| panic!("{}: not a whole record ({e}): {l}", f.display()));
            assert!(v.is_object(), "{l}");
            out.push(v);
        }
    }
    out
}

#[test]
fn a_busy_proxy_rotates_the_capture_log_without_losing_or_splitting_a_record() {
    let up = lead();
    let dir = tmp("rotate");
    let log = dir.join("capture.jsonl");
    let max = 16 << 10;
    let srv = server(up.addr, &log, max, 1000);
    let (threads, per) = (16, 40);
    load(srv.addr, threads, per);
    assert!(srv.wait_idle(Duration::from_secs(60)));
    let st = srv.status();
    srv.stop();
    assert_eq!((st["post_dropped"].as_u64(), st["learn_dropped"].as_u64()), (Some(0), Some(0)), "{st}");
    let recs = records(&log, max);
    assert!(segments(&log).len() >= 4, "the log rotated several times: {:?}", segments(&log));
    let requests = recs.iter().filter(|r| r["kind"] == "request").count();
    assert_eq!(requests, threads * per, "one record per request, none lost");
    assert_eq!(recs.len(), threads * per);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn rotation_keeps_at_most_capture_keep_segments() {
    let up = lead();
    let dir = tmp("keep");
    let log = dir.join("capture.jsonl");
    // a segment left by a run with a larger --capture-keep is removed at the next rotation
    std::fs::write(CaptureLog::segment(&log, 5), "{}\n").unwrap();
    let max = 4 << 10;
    let srv = server(up.addr, &log, max, 2);
    load(srv.addr, 8, 25);
    assert!(srv.wait_idle(Duration::from_secs(60)));
    srv.stop();
    assert_eq!(segments(&log), vec![log.clone(), CaptureLog::segment(&log, 1), CaptureLog::segment(&log, 2)]);
    assert!(!CaptureLog::segment(&log, 5).exists());
    let recs = records(&log, max);
    assert!(!recs.is_empty() && recs.len() < 200, "older records were dropped with their segments: {}", recs.len());
    std::fs::remove_dir_all(&dir).unwrap();
}
