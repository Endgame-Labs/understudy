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
    spawn_with(cwd, &["--no-model-download"], args, &[])
}

/// `spawn` with the given flags in place of `--no-model-download`, and with `env` set (an empty value removes a variable).
fn spawn_with(cwd: &Path, base: &[&str], args: &[&str], env: &[(&str, &str)]) -> Proc {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_understudy"));
    for (k, v) in env {
        if v.is_empty() {
            cmd.env_remove(k);
        } else {
            cmd.env(k, v);
        }
    }
    let mut child = cmd
        .arg("serve")
        .args(["--bind", "127.0.0.1:0", "--no-default-routes"])
        .args(base)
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

/// A Hugging Face hub stand-in that answers every request with a 404, and counts them.
fn hub_404() -> (http::Listener, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let c = calls.clone();
    let handler: http::Handler = Arc::new(move |_| {
        c.fetch_add(1, Ordering::SeqCst);
        (http::Response { status: 404, headers: vec![], body: vec![], stream: None }, None)
    });
    (http::listen("127.0.0.1:0", 16, http::Limits::new(1 << 20), handler).unwrap(), calls)
}

/// Every path under `d`, recursively.
fn tree(d: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    for e in std::fs::read_dir(d).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            out.extend(tree(&p));
        }
        out.push(p);
    }
    out
}

/// The no-write recipe, run in an empty working directory with an empty home and Hugging Face cache against the bundled
/// demo lead: `serve --mode shadow --no-capture --no-snapshots`, with or without `--no-model-download`.
fn no_write_run(download: bool) -> (Vec<PathBuf>, usize, String) {
    let root = tmp(if download { "nowrite-download" } else { "nowrite" });
    let (cwd, home) = (root.join("cwd"), root.join("home"));
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&home).unwrap();
    let (hub, hub_calls) = hub_404();
    let lead = understudy::demo::lead("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1/systemone", lead.addr);
    let (h, endpoint) = (home.display().to_string(), format!("http://{}", hub.addr));
    let env = [("HOME", h.as_str()), ("HF_ENDPOINT", endpoint.as_str()), ("HF_HOME", ""), ("HF_HUB_CACHE", ""), ("XDG_CONFIG_HOME", ""), ("XDG_CACHE_HOME", ""),
               ("UNDERSTUDY_LEADS", ""), ("EG2_MODEL_DIR", "")];
    let base: &[&str] = if download { &[] } else { &["--no-model-download"] };
    let mut p = spawn_with(&cwd, base, &["--mode", "shadow", "--no-capture", "--no-snapshots", "--lead-url", &url], &env);
    let n = 120;
    let s = understudy::demo::send(&format!("http://{}", p.addr), Some(n), &[], |_| {}).unwrap();
    assert_eq!((s.sent, s.errors, s.lead), (n, 0, n), "every answer came from the lead");
    let end = Instant::now() + Duration::from_secs(30);
    while status(p.addr)["learned"].as_u64() != Some(n as u64) {
        assert!(Instant::now() < end, "the learner never took the requests in: {}", p.stderr.lock().unwrap());
        std::thread::sleep(Duration::from_millis(10));
    }
    if download {
        // the background fetch fails against the 404 hub
        let end = Instant::now() + Duration::from_secs(30);
        while !p.stderr.lock().unwrap().contains("download failed") {
            assert!(Instant::now() < end, "the fetch never failed: {}", p.stderr.lock().unwrap());
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    assert_eq!(status(p.addr)["learn_errors"], json!(0));
    signal(&p.child, "TERM");
    let st = wait_exit(&mut p.child, Duration::from_secs(30)).unwrap_or_else(|| panic!("serve did not exit: {}", p.stderr.lock().unwrap()));
    assert!(st.success(), "{st:?}: {}", p.stderr.lock().unwrap());
    let written: Vec<PathBuf> = [tree(&cwd), tree(&home)].concat();
    let log = p.stderr.lock().unwrap().clone();
    std::fs::remove_dir_all(&root).unwrap();
    (written, hub_calls.load(Ordering::SeqCst), log)
}

#[test]
fn the_no_write_recipe_writes_nothing_and_never_contacts_the_model_hub() {
    let (written, hub_calls, log) = no_write_run(false);
    assert!(written.is_empty(), "nothing may be written to the working directory, home, or model cache: {written:?}\n{log}");
    assert_eq!(hub_calls, 0, "no download is attempted: {log}");
}

#[test]
fn a_failed_background_model_download_leaves_no_cache_directories() {
    let (written, hub_calls, log) = no_write_run(true);
    assert!(hub_calls > 0, "the download was attempted: {log}");
    assert!(written.is_empty(), "a failed download leaves nothing behind: {written:?}\n{log}");
}

/// Run `serve` with `args` (plus a loopback bind, no default routes, and no model download) where it must refuse to
/// start: its exit status and stderr.
fn serve_refuses(cwd: &Path, args: &[&str]) -> (std::process::ExitStatus, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_understudy"))
        .args(["serve", "--bind", "127.0.0.1:0", "--no-default-routes", "--no-model-download", "--no-capture", "--no-snapshots"])
        .args(args)
        .current_dir(cwd)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let st = wait_exit(&mut child, Duration::from_secs(30)).unwrap_or_else(|| panic!("serve {args:?} did not exit"));
    let mut err = String::new();
    child.stderr.take().unwrap().read_to_string(&mut err).unwrap();
    (st, err)
}

#[test]
fn deep_options_that_no_candidate_reads_stop_serve_at_startup() {
    let cwd = tmp("refuse");
    let url = "http://127.0.0.1:9/v1/systemone";
    let wrong = "only apply to deep, net, and a ladder or auto with a deep or net tier";
    for (args, msg) in [
        (vec!["--candidates", "keywords,shape,checklist,memo", "--layers", "4,8,12"], wrong),
        (vec!["--candidates", "keywords,lite", "--readout", "attn"], wrong),
        (vec!["--understudent", "keywords", "--attn-layer", "8"], wrong),
        (vec!["--layers", "4,8", "--attn-layer", "12"], "the attention layer 12 must be one of the layers"),
    ] {
        let (st, err) = serve_refuses(&cwd, &[&["--lead-url", url][..], &args].concat());
        assert!(!st.success(), "{args:?} started: {err}");
        assert!(err.contains(msg), "{args:?}: {err}");
        assert!(!err.contains("on http://"), "{args:?} listened: {err}");
    }
    assert_eq!(tree(&cwd), Vec::<PathBuf>::new());
    std::fs::remove_dir_all(&cwd).unwrap();
}

#[test]
fn deep_options_are_held_while_only_the_model_free_designs_race() {
    let root = tmp("held");
    let (cwd, home) = (root.join("cwd"), root.join("home"));
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&home).unwrap();
    let lead = understudy::demo::lead("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1/systemone", lead.addr);
    let h = home.display().to_string();
    let env = [("HOME", h.as_str()), ("HF_HOME", ""), ("HF_HUB_CACHE", ""), ("XDG_CONFIG_HOME", ""), ("UNDERSTUDY_LEADS", ""), ("EG2_MODEL_DIR", "")];
    // default auto with no model on disk and no download: deep never joins, and the model-free designs still learn
    let flags = ["--mode", "shadow", "--no-capture", "--no-snapshots", "--lead-url", &url, "--layers", "4,8,12", "--attn-layer", "8", "--readout", "attn"];
    let mut p = spawn_with(&cwd, &["--no-model-download"], &flags, &env);
    let n = 250;
    let s = understudy::demo::send(&format!("http://{}", p.addr), Some(n), &[], |_| {}).unwrap();
    assert_eq!(s.errors, 0);
    let end = Instant::now() + Duration::from_secs(30);
    while status(p.addr)["learned"].as_u64() != Some(n as u64) {
        assert!(Instant::now() < end, "the learner never took the requests in: {} {}", status(p.addr), p.stderr.lock().unwrap());
        std::thread::sleep(Duration::from_millis(10));
    }
    let st = status(p.addr);
    assert_eq!(st["learn_errors"], json!(0), "{st}");
    assert!(st["namespaces"][0]["error"].is_null(), "{st}");
    assert_eq!(st["namespaces"][0]["learners"][0]["state"], "graduated", "{st}");
    assert_eq!(ureq::get(&format!("http://{}/healthz", p.addr)).call().unwrap().status(), 200);
    signal(&p.child, "TERM");
    assert!(wait_exit(&mut p.child, Duration::from_secs(30)).is_some_and(|s| s.success()), "{}", p.stderr.lock().unwrap());
    std::fs::remove_dir_all(&root).unwrap();
}

/// The non-empty lines of a file (none when it does not exist).
fn file_lines(p: &Path) -> Vec<String> {
    std::fs::read_to_string(p).map(|s| s.lines().filter(|l| !l.is_empty()).map(String::from).collect()).unwrap_or_default()
}

/// Wait until `p` holds `n` lines.
fn wait_lines(p: &Path, n: usize, proc: &Proc) {
    let end = Instant::now() + Duration::from_secs(20);
    while file_lines(p).len() < n {
        assert!(Instant::now() < end, "{} never reached {n} lines: {}", p.display(), proc.stderr.lock().unwrap());
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn sighup_reopens_the_capture_log_after_an_external_rename() {
    let up = lead();
    let dir = tmp("sighup");
    let url = format!("http://{}/v1/systemone", up.addr);
    let mut p = spawn(&dir, &["--lead-url", &url, "--mode", "forward", "--capture", "capture.jsonl", "--no-snapshots"]);
    let (log, old) = (dir.join("capture.jsonl"), dir.join("capture.jsonl.1"));
    for i in 0..5 {
        assert_eq!(post(p.addr, &format!("before {i}")), 200);
    }
    wait_lines(&log, 5, &p);
    // logrotate's default: rename, then HUP. Until the HUP the process still writes to the renamed file.
    std::fs::rename(&log, &old).unwrap();
    assert_eq!(post(p.addr, "between"), 200);
    wait_lines(&old, 6, &p);
    signal(&p.child, "HUP");
    let end = Instant::now() + Duration::from_secs(20);
    while !p.stderr.lock().unwrap().contains("reopened the capture log") {
        assert!(Instant::now() < end, "no reopen: {}", p.stderr.lock().unwrap());
        std::thread::sleep(Duration::from_millis(10));
    }
    for i in 0..3 {
        assert_eq!(post(p.addr, &format!("after {i}")), 200);
    }
    wait_lines(&log, 3, &p);
    assert_eq!(file_lines(&old).len(), 6, "nothing more goes to the renamed file");
    for l in file_lines(&log).iter().chain(&file_lines(&old)) {
        assert!(serde_json::from_str::<Value>(l).unwrap().is_object(), "{l}");
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&log).unwrap().permissions().mode() & 0o777, 0o600);
    }
    // the process keeps serving after the HUP, and SIGTERM still shuts it down cleanly
    assert_eq!(status(p.addr)["requests"], json!(9));
    signal(&p.child, "TERM");
    let st = wait_exit(&mut p.child, Duration::from_secs(30)).unwrap_or_else(|| panic!("serve did not exit: {}", p.stderr.lock().unwrap()));
    assert!(st.success(), "{st:?}: {}", p.stderr.lock().unwrap());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn capture_rotation_flags_are_checked() {
    let cwd = tmp("capflags");
    let url = "http://127.0.0.1:9/v1/systemone";
    let (st, err) = serve_refuses(&cwd, &["--lead-url", url, "--capture-max-mib", "0"]);
    assert!(!st.success() && err.contains("--capture-max-mib must be at least 1"), "{err}");
    let (st, err) = serve_refuses(&cwd, &["--lead-url", url, "--capture-keep", "3"]);
    assert!(!st.success() && err.contains("--capture-max-mib"), "{err}");
    std::fs::remove_dir_all(&cwd).unwrap();
}
