//! The `understudy serve` process itself, spawned from the built binary against a local fake lead: what happens on
//! SIGTERM and SIGINT, and what it leaves on disk.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use understudy::serve::http;

/// A System One lead on loopback: `noul` 0.95 when the state mentions "error", else 0.05.
struct Lead {
    addr: SocketAddr,
    calls: Arc<AtomicUsize>,
    _l: http::Listener,
}

fn lead() -> Lead {
    let calls = Arc::new(AtomicUsize::new(0));
    let c = calls.clone();
    let handler: http::Handler = Arc::new(move |rq: http::Request| {
        c.fetch_add(1, Ordering::SeqCst);
        let v: Value = serde_json::from_slice(&rq.body).unwrap_or(Value::Null);
        let err = v["state"].as_str().unwrap_or("").contains("error");
        let answers: serde_json::Map<String, Value> = v["questions"].as_object().into_iter().flatten().map(|(k, _)| (k.clone(), json!({"type": "noul", "noul": if err { 0.95 } else { 0.05 }}))).collect();
        let body = serde_json::to_vec(&json!({"model": v["model"], "answers": answers, "usage": {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 1}})).unwrap();
        (http::Response { status: 200, headers: vec![("content-type".into(), "application/json".into())], body, stream: None }, None)
    });
    let l = http::listen("127.0.0.1:0", 64, http::Limits::new(1 << 20), handler).unwrap();
    Lead { addr: l.addr, calls, _l: l }
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("understudy-process-{name}-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A running `understudy serve` and the address it printed.
struct Proc {
    child: Child,
    addr: SocketAddr,
    stderr: Arc<std::sync::Mutex<String>>,
}

/// Start the binary in `cwd` with `args` (plus a loopback bind on a free port) and wait until it listens.
fn spawn(cwd: &Path, args: &[&str]) -> Proc {
    let mut child = Command::new(env!("CARGO_BIN_EXE_understudy"))
        .arg("serve")
        .args(["--bind", "127.0.0.1:0", "--no-default-routes", "--no-model-download"])
        .args(args)
        .current_dir(cwd)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let stderr = Arc::new(std::sync::Mutex::new(String::new()));
    let (tx, rx) = std::sync::mpsc::channel();
    let err = child.stderr.take().unwrap();
    let log = stderr.clone();
    std::thread::spawn(move || {
        for line in BufReader::new(err).lines().map_while(Result::ok) {
            if let Some(a) = line.split("on http://").nth(1).and_then(|r| r.split_whitespace().next()) {
                let _ = tx.send(a.parse::<SocketAddr>().unwrap());
            }
            log.lock().unwrap().push_str(&format!("{line}\n"));
        }
    });
    let addr = rx.recv_timeout(Duration::from_secs(30)).unwrap_or_else(|_| panic!("serve did not start: {}", stderr.lock().unwrap()));
    Proc { child, addr, stderr }
}

fn post(addr: SocketAddr, state: &str) -> u16 {
    let body = json!({"model": "m-1", "state": state, "questions": {"urgent": {"type": "noul", "instructions": "Is this tool output an error?", "criteria": {"true": "it reports an error", "false": "it does not"}}}});
    match ureq::post(&format!("http://{addr}/v1/systemone")).send_json(body) {
        Ok(r) => r.status(),
        Err(ureq::Error::Status(s, _)) => s,
        Err(e) => panic!("{e}"),
    }
}

fn status(addr: SocketAddr) -> Value {
    let mut s = String::new();
    ureq::get(&format!("http://{addr}/status")).call().unwrap().into_reader().read_to_string(&mut s).unwrap();
    serde_json::from_str(&s).unwrap()
}

fn signal(child: &Child, sig: &str) {
    assert!(Command::new("kill").args(["-s", sig, &child.id().to_string()]).status().unwrap().success());
}

/// Wait for the process to exit, up to `limit`.
fn wait_exit(child: &mut Child, limit: Duration) -> Option<std::process::ExitStatus> {
    let end = Instant::now() + limit;
    while Instant::now() < end {
        if let Some(s) = child.try_wait().unwrap() {
            return Some(s);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let _ = child.kill();
    None
}

/// The examples each learner of the one namespace under `snaps` holds on disk.
fn saved_examples(snaps: &Path) -> Vec<usize> {
    let ns: Vec<PathBuf> = std::fs::read_dir(snaps).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_dir()).collect();
    assert_eq!(ns.len(), 1, "one namespace: {ns:?}");
    let meta = understudy::snapshot::read_meta(&ns[0]).unwrap();
    meta["understudents"].as_array().unwrap().iter().map(|u| u["examples"].as_array().unwrap().len()).collect()
}

#[test]
fn sigterm_and_sigint_save_what_was_learned_since_the_last_periodic_save() {
    let up = lead();
    for sig in ["TERM", "INT"] {
        let dir = tmp(&format!("signal-{sig}"));
        let url = format!("http://{}/v1/systemone", up.addr);
        let mut p = spawn(&dir, &["--lead-url", &url, "--understudent", "keywords", "--mode", "shadow", "--no-capture"]);
        // fewer requests than --save-every (200), sent faster than the idle save (2 s) can catch up with
        let n = 37;
        for i in 0..n {
            assert_eq!(post(p.addr, &format!("item {i} {}", if i % 3 == 0 { "error" } else { "fine" })), 200);
        }
        let end = Instant::now() + Duration::from_secs(20);
        while status(p.addr)["learned"].as_u64() != Some(n) {
            assert!(Instant::now() < end, "the learner never took the requests in");
            std::thread::sleep(Duration::from_millis(10));
        }
        signal(&p.child, sig);
        let st = wait_exit(&mut p.child, Duration::from_secs(30)).unwrap_or_else(|| panic!("SIG{sig}: serve did not exit: {}", p.stderr.lock().unwrap()));
        assert!(st.success(), "SIG{sig}: exit status {st:?}: {}", p.stderr.lock().unwrap());
        assert_eq!(saved_examples(&dir.join("understudy-snapshots")), vec![n as usize], "SIG{sig}: every learned example is in the snapshot");
        assert!(p.stderr.lock().unwrap().contains("shutting down"), "{}", p.stderr.lock().unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }
    assert!(up.calls.load(Ordering::SeqCst) >= 74);
}
