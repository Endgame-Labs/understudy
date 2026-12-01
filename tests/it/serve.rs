//! `understudy serve` against a local fake upstream (no network, no paid calls): byte-exact pass-through, errors,
//! routing, learning off the hot path, local answers after graduation, the capture log and persistence.

use clap::Parser;
use serde_json::{Map, Value, json};
use std::io::Read;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use understudy::config::Config;
use understudy::encoder::{Encoder, Featurizer, NoEncoder};
use understudy::snapshot;
use understudy::proxy::{Proxy, Settings};
use understudy::rng::Xoshiro;
use understudy::serve::{http, ProxyFactory, Route, Server, ServeArgs, ServeConfig, ServeMode, start};
use understudy::understudent::UnderstudentKind;

const RUNE: &str = "accounts/fireworks/routers/rune";

// ---- a fake upstream --------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Seen {
    path: String,
    body: Vec<u8>,
    headers: Vec<(String, String)>,
}

struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    delay: Duration,
}

type Handler = Arc<dyn Fn(&Seen) -> Reply + Send + Sync>;

struct Fake {
    addr: SocketAddr,
    seen: Arc<Mutex<Vec<Seen>>>,
    _listener: http::Listener,
}

impl Fake {
    fn start(h: Handler) -> Fake {
        let seen = Arc::new(Mutex::new(vec![]));
        let sn = seen.clone();
        let handler: http::Handler = Arc::new(move |rq: http::Request| {
            let headers = rq.headers.iter().map(|(k, v)| (k.to_ascii_lowercase(), v.clone())).collect();
            let s = Seen { path: rq.target, body: rq.body, headers };
            sn.lock().unwrap().push(s.clone());
            let r = h(&s);
            std::thread::sleep(r.delay);
            (http::Response { status: r.status, headers: r.headers, body: r.body, stream: None }, None)
        });
        let l = http::listen("127.0.0.1:0", 1000, http::Limits::new(64 << 20), handler).unwrap();
        Fake { addr: l.addr, seen, _listener: l }
    }

    fn url(&self) -> String {
        format!("http://{}/v1/systemone", self.addr)
    }

    fn calls(&self) -> usize {
        self.seen.lock().unwrap().len()
    }
}

fn reply(status: u16, headers: &[(&str, &str)], body: impl Into<Vec<u8>>) -> Reply {
    Reply { status, headers: headers.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), body: body.into(), delay: Duration::ZERO }
}

/// The oracle lead: for a choice question, the smallest criteria key when the state mentions "error", else the
/// largest (so the answer follows the label, not its position); noul: 0.95 / 0.05; any other type: an opaque
/// answer. `probs` chooses probability-bearing answers over choice-only ones.
fn oracle(probs: bool, delay: Duration) -> Handler {
    Arc::new(move |s: &Seen| {
        let v: Value = serde_json::from_slice(&s.body).unwrap();
        let state = v["state"].as_str().unwrap_or("");
        let err = state.contains("error");
        let mut answers = Map::new();
        for (name, q) in v["questions"].as_object().unwrap() {
            let a = match q["type"].as_str() {
                Some("choice") => {
                    let mut keys: Vec<&String> = q["criteria"].as_object().unwrap().keys().collect();
                    keys.sort();
                    let c = if err { keys[0] } else { keys[keys.len() - 1] };
                    if probs {
                        let p: Map<String, Value> = keys.iter().map(|k| ((*k).clone(), json!(if *k == c { 0.97 } else { 0.03 / (keys.len() - 1).max(1) as f64 }))).collect();
                        json!({"type": "choice", "choice": c, "confidence": 0.97, "probabilities": p})
                    } else {
                        json!({"type": "choice", "choice": c, "confidence": 0.9})
                    }
                }
                Some("noul") => json!({"type": "noul", "noul": if err { 0.95 } else { 0.05 }}),
                _ => json!({"type": "mystery", "value": 7}),
            };
            answers.insert(name.clone(), a);
        }
        let body = json!({"model": "jev-1.14.0", "answers": answers, "usage": {"input_tokens": 100, "cached_input_tokens": 10, "output_tokens": 4}, "extra_field": {"kept": true}});
        let mut r = reply(200, &[("content-type", "application/json"), ("fireworks-server-processing-time", "12")], serde_json::to_vec(&body).unwrap());
        r.delay = delay;
        r
    })
}

// ---- a client ----------------------------------------------------------------------------------------------------

struct Out {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Out {
    fn h(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| panic!("not JSON ({e}): {}", String::from_utf8_lossy(&self.body)))
    }
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new().redirects(0).timeout(Duration::from_secs(20)).build()
}

fn post_with(agent: &ureq::Agent, addr: SocketAddr, path: &str, body: &[u8], extra: &[(&str, &str)]) -> Out {
    let mut rq = agent.post(&format!("http://{addr}{path}")).set("content-type", "application/json");
    for (k, v) in extra {
        rq = rq.set(k, v);
    }
    let resp = match rq.send_bytes(body) {
        Ok(r) | Err(ureq::Error::Status(_, r)) => r,
        Err(e) => panic!("transport: {e}"),
    };
    let status = resp.status();
    let headers = resp.headers_names().into_iter().map(|n| (n.to_ascii_lowercase(), resp.header(&n).unwrap().to_string())).collect();
    let mut buf = vec![];
    resp.into_reader().read_to_end(&mut buf).unwrap();
    Out { status, headers, body: buf }
}

fn post(addr: SocketAddr, body: &[u8]) -> Out {
    post_with(&agent(), addr, "/v1/systemone", body, &[])
}

// ---- requests and servers ----------------------------------------------------------------------------------------

fn choice(instructions: &str, criteria: &[(&str, &str)]) -> Value {
    let c: Map<String, Value> = criteria.iter().map(|(k, v)| (k.to_string(), json!(v))).collect();
    json!({"type": "choice", "instructions": instructions, "criteria": c})
}

fn request(model: &str, state: &str, questions: Value) -> Vec<u8> {
    serde_json::to_vec(&json!({"model": model, "state": state, "questions": questions})).unwrap()
}

const FILLER: &[&str] = &["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu"];

/// Two filler words and three copies of the marker, shuffled.
fn state_text(r: &mut Xoshiro, error: bool) -> String {
    let marker = if error { "error" } else { "ok" };
    let mut w: Vec<&str> = (0..2).map(|_| FILLER[(r.next_u64() % FILLER.len() as u64) as usize]).collect();
    for _ in 0..3 {
        w.insert((r.next_u64() % (w.len() as u64 + 1)) as usize, marker);
    }
    w.join(" ")
}

/// A small keywords learner: graduates on a few dozen separable examples.
fn factory() -> ProxyFactory {
    Arc::new(|dir, lead| {
        let enc: Arc<dyn Encoder> = Arc::new(NoEncoder);
        if let Some(d) = dir.filter(|d| snapshot::exists(d)) {
            return snapshot::load(d, enc, Some(lead), |_| {});
        }
        let mut s = Settings::default();
        s.fit.understudent = UnderstudentKind::Keywords;
        s.fit.min_examples = 40;
        s.refit_every = 40;
        s.audit_rate = 0.0;
        let fz = Featurizer::for_understudent(UnderstudentKind::Keywords, None, None, None, enc.hidden())?;
        Ok(Proxy::new(s, fz, enc, Some(lead)))
    })
}

fn routes(rune: &str, jev: &str) -> Vec<Route> {
    vec![
        Route { name: "rune".into(), pattern: RUNE.into(), url: rune.into(), bearer: None, chat: None, clef: None, decisions: false, tenant: None },
        Route { name: "jev".into(), pattern: "jev-*".into(), url: jev.into(), bearer: None, chat: None, clef: None, decisions: false, tenant: None },
    ]
}

fn config(mode: ServeMode, rune: &str, jev: &str) -> ServeConfig {
    let mut c = ServeConfig::new(factory());
    c.bind = "127.0.0.1:0".into();
    c.mode = mode;
    c.routes = routes(rune, jev);
    c.audit_rate = 0.0;
    c.timeout = Duration::from_secs(10);
    c
}

/// Give every route its own lead key (so callers' credentials are never what the lead checks).
fn keyed(mut c: ServeConfig) -> ServeConfig {
    for r in &mut c.routes {
        r.bearer = Some("route-key".into());
    }
    c
}

fn serve(mode: ServeMode, rune: &Fake, jev: &Fake) -> Server {
    start(config(mode, &rune.url(), &jev.url())).unwrap()
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("understudy-serve-{name}-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Learner states of a namespace: (spec hash, state, examples).
fn learners(srv: &Server, up: &str, model: &str) -> Vec<(String, String, usize)> {
    srv.with_proxy(up, model, |p| p.understudents.iter().map(|u| (u.key.clone(), u.state().to_string(), u.examples.len())).collect()).unwrap_or_default()
}

/// Send `n` states (35% "error") for the question(s) and wait for the learner to take them in.
fn teach(srv: &Server, model: &str, n: usize, seed: u64, questions: &dyn Fn() -> Value) {
    let ag = agent();
    let mut r = Xoshiro::new(seed);
    for i in 0..n {
        let error = r.uniform() < 0.35;
        let st = state_text(&mut r, error);
        let out = post_with(&ag, srv.addr, "/v1/systemone", &request(model, &st, questions()), &[]);
        assert_eq!(out.status, 200);
        if i % 20 == 19 {
            assert!(srv.wait_idle(Duration::from_secs(30)));
        }
    }
    assert!(srv.wait_idle(Duration::from_secs(30)));
}

fn spec() -> Value {
    json!({"decision": choice("Which way?", &[("Héal ✨", "heal up"), ("Tune up", "upgrade a card")])})
}

// ---- tests -------------------------------------------------------------------------------------------------------

#[test]
fn forward_mode_is_byte_exact_both_ways() {
    // an upstream whose response has odd formatting, unknown fields, Unicode and extra headers
    let canned = "{ \"answers\" :{\"decision\":{\"choice\":\"A\",\"confidence\":0.8,\"probabilities\":{\"A\":0.8,\"B\":0.2}}},\n \"zz_unknown\": [1,2,{\"é\":\"✨\"}], \"model\":\"jev-1.14.0\",\"usage\":{\"input_tokens\":12,\"output_tokens\":3} }\n";
    let up = Fake::start(Arc::new(move |_| reply(200, &[("content-type", "application/json; charset=utf-8"), ("fireworks-server-processing-time", "42"), ("x-request-id", "abc")], canned)));
    let srv = serve(ServeMode::Forward, &up, &up);
    // a request with odd whitespace, key order, unknown top-level fields and an unknown question type
    let req = b"{\"questions\" : {\"decision\":{\"type\":\"choice\",\"instructions\":\"Which?\",\"criteria\":{\"B\":\"b\",\"A\":\"a\"}},\n  \"extra\":{\"type\":\"embedding\",\"weird\":[1,2,3]}},\n \"future_field\":{\"x\":null},\"state\":\"s \\u00e9\",\"model\":\"accounts/fireworks/routers/rune\",\"reasoning_effort\":\"high\"}";
    for path in ["/v1/systemone", "/systemone"] {
        let out = post_with(&agent(), srv.addr, path, req, &[]);
        assert_eq!(out.status, 200);
        assert_eq!(out.body, canned.as_bytes(), "response bytes");
        assert_eq!(out.h("content-type"), Some("application/json; charset=utf-8"));
        assert_eq!(out.h("fireworks-server-processing-time"), Some("42"));
        assert_eq!(out.h("x-request-id"), Some("abc"));
        assert_eq!(out.h("x-understudy"), Some("lead"));
    }
    let seen = up.seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    assert!(seen.iter().all(|s| s.body == req.to_vec()), "request bytes reach the upstream unchanged");
    assert!(seen.iter().all(|s| s.path == "/v1/systemone"));
    assert!(seen.iter().all(|s| s.headers.iter().any(|(k, v)| k == "content-type" && v == "application/json")));
    drop(seen);
    assert!(srv.status()["namespaces"].as_array().unwrap().is_empty(), "forward mode learns nothing");
}

#[test]
fn every_error_passes_through_unchanged_in_every_mode() {
    let date = "Wed, 21 Oct 2037 07:28:00 GMT";
    let cases: Vec<(u16, Vec<(&str, &str)>, Vec<u8>)> = vec![
        (400, vec![("content-type", "application/json")], br#"{"error":{"type":"max_tokens_exceeded","message":"input too long: 130000 tokens"}}"#.to_vec()),
        (402, vec![("content-type", "application/json")], br#"{"error":{"type":"billing_error","message":"no available typesafe api credits"}}"#.to_vec()),
        (413, vec![("content-type", "text/plain")], b"Request Entity Too Large\n".to_vec()),
        (422, vec![("content-type", "application/json")], br#"{"detail":"context length exceeded"}"#.to_vec()),
        (408, vec![("content-type", "application/json")], br#"{"error":"timeout"}"#.to_vec()),
        (429, vec![("content-type", "application/json"), ("retry-after", "7")], br#"{"error":"rate limited"}"#.to_vec()),
        (429, vec![("content-type", "application/json"), ("retry-after", date)], br#"{"error":"rate limited"}"#.to_vec()),
        (503, vec![("content-type", "application/json"), ("retry-after", "1.5")], br#"{"error":"overloaded"}"#.to_vec()),
        (503, vec![("content-type", "application/json"), ("retry-after", date)], br#"{"error":"overloaded"}"#.to_vec()),
        (500, vec![("content-type", "text/html")], b"<html>boom \xff\xfe</html>".to_vec()),
        (502, vec![], b"bad gateway".to_vec()),
        (504, vec![("content-type", "text/plain")], b"upstream timed out".to_vec()),
        // a 200 that is not valid JSON, and one that is JSON without answers
        (200, vec![("content-type", "application/json")], b"{\"answers\": {\"decision\": ".to_vec()),
        (200, vec![("content-type", "application/json")], br#"{"nothing":"here"}"#.to_vec()),
        (200, vec![("content-type", "application/json")], br#"{"answers":{"decision":{"choice":"not an option"}}}"#.to_vec()),
    ];
    for mode in [ServeMode::Forward, ServeMode::Shadow, ServeMode::Serve, ServeMode::Race] {
        for (status, headers, body) in &cases {
            let st = *status;
            let (h2, b2) = (headers.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect::<Vec<_>>(), body.clone());
            let up = Fake::start(Arc::new(move |_| Reply { status: st, headers: h2.clone(), body: b2.clone(), delay: Duration::ZERO }));
            let srv = serve(mode, &up, &up);
            let out = post(srv.addr, &request(RUNE, "some state", spec()));
            assert_eq!(out.status, *status, "{mode:?}");
            assert_eq!(&out.body, body, "{mode:?} {status}");
            for (k, v) in headers {
                assert_eq!(out.h(k), Some(*v), "{mode:?} {status} {k}");
            }
            assert_eq!(out.h("x-understudy"), Some("lead"));
            assert_eq!(up.calls(), 1, "the proxy never retries");
            assert!(srv.wait_idle(Duration::from_secs(5)));
            // nothing was learned from a failed or unusable answer
            for (_, _, n) in learners(&srv, "rune", RUNE) {
                assert_eq!(n, 0, "{mode:?} {status}");
            }
        }
    }
}

#[test]
fn transport_failures_are_502_or_504_and_marked() {
    let dead = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap()
    };
    let srv = start(config(ServeMode::Shadow, &format!("http://{dead}/v1/systemone"), &format!("http://{dead}/v1/systemone"))).unwrap();
    let out = post(srv.addr, &request(RUNE, "s", spec()));
    assert_eq!(out.status, 502);
    assert_eq!(out.h("x-understudy"), Some("error"));
    assert_eq!(out.json()["error"]["type"], "upstream_unreachable");
    // a timeout is a 504
    let slow = Fake::start(oracle(true, Duration::from_millis(1500)));
    let mut c = config(ServeMode::Shadow, &slow.url(), &slow.url());
    c.timeout = Duration::from_millis(300);
    let srv = start(c).unwrap();
    let out = post(srv.addr, &request(RUNE, "s", spec()));
    assert_eq!(out.status, 504);
    assert_eq!(out.h("x-understudy"), Some("error"));
}

#[test]
fn bad_client_requests_and_the_utility_endpoints() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let srv = serve(ServeMode::Shadow, &up, &up);
    assert_eq!(post(srv.addr, b"not json").status, 400);
    assert_eq!(post(srv.addr, br#"{"state":"x","questions":{}}"#).status, 400);
    let out = post(srv.addr, &request("gpt-nope", "s", spec()));
    assert_eq!((out.status, out.json()["error"]["type"].clone()), (400, json!("unknown_model")));
    assert_eq!(up.calls(), 0);
    let ag = agent();
    let r = ag.get(&format!("http://{}/healthz", srv.addr)).call().unwrap();
    assert_eq!(r.status(), 200);
    let r: Value = ag.get(&format!("http://{}/status", srv.addr)).call().unwrap().into_json().unwrap();
    assert_eq!(r["mode"], "shadow");
    assert!(matches!(ag.get(&format!("http://{}/nope", srv.addr)).call(), Err(ureq::Error::Status(404, _))));
}

#[test]
fn healthz_is_unhealthy_while_a_namespace_can_never_learn() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let mut c = config(ServeMode::Shadow, &up.url(), &up.url());
    c.factory = Arc::new(|_, _| anyhow::bail!("this namespace's learner can not be built"));
    let srv = start(c).unwrap();
    let health = || match agent().get(&format!("http://{}/healthz", srv.addr)).call() {
        Ok(r) | Err(ureq::Error::Status(_, r)) => (r.status(), r.into_string().unwrap()),
        Err(e) => panic!("{e}"),
    };
    assert_eq!(health(), (200, "ok\n".to_string()), "no namespace yet");
    // the lead's answers still reach the caller; the namespace stores a permanent error on its first job
    assert_eq!(post(srv.addr, &request(RUNE, "alpha error", spec())).status, 200);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert!(ns_list(&srv)[0]["error"].as_str().unwrap().contains("can not be built"));
    let (status, body) = health();
    assert_eq!(status, 503, "{body}");
    assert!(body.starts_with("unhealthy: 1 namespace(s) cannot learn") && body.contains(&format!("route rune model {RUNE}")), "{body}");
    assert!(!body.contains("can not be built"), "the error itself is only in /status: {body}");
}

#[test]
fn routing_by_model_and_credentials() {
    let (rune, jev) = (Fake::start(oracle(true, Duration::ZERO)), Fake::start(oracle(true, Duration::ZERO)));
    let mut c = config(ServeMode::Forward, &rune.url(), &jev.url());
    c.routes[1].bearer = Some("k-jev".into());
    let srv = start(c).unwrap();
    post(srv.addr, &request(RUNE, "s", spec()));
    post(srv.addr, &request("jev-latest", "s", spec()));
    post(srv.addr, &request("jev-preview", "s", spec()));
    assert_eq!((rune.calls(), jev.calls()), (1, 2));
    // the configured key goes upstream; a client's own Authorization is forwarded when no key is configured
    let auth = |f: &Fake, i: usize| f.seen.lock().unwrap()[i].headers.iter().find(|(k, _)| k == "authorization").map(|(_, v)| v.clone());
    assert_eq!(auth(&jev, 0).as_deref(), Some("Bearer k-jev"));
    assert_eq!(auth(&rune, 0), None);
    post_with(&agent(), srv.addr, "/v1/systemone", &request(RUNE, "s", spec()), &[("authorization", "Bearer client-key")]);
    assert_eq!(auth(&rune, 1).as_deref(), Some("Bearer client-key"));
}

#[test]
fn flags_build_routes_and_read_keys_from_the_environment_only() {
    #[derive(Parser)]
    struct W {
        #[command(flatten)]
        a: ServeArgs,
    }
    unsafe { std::env::set_var("UNDERSTUDY_TEST_KEY", " sekrit ") };
    let lead_cfg = Config::parse(
        r#"
[leads.rune]
url = "http://r.example/v1/systemone"
model = "accounts/fireworks/routers/rune"

[leads.jev]
url = "http://j.example/v1/systemone"
model = "jev-1.14.0"
route = "jev-*"
key_env = "UNDERSTUDY_TEST_KEY"

[leads.glm]
kind = "chat"
url = "http://c.example/v1"
model = "small-model"
route = "glm-*"
"#,
    )
    .unwrap();
    // an empty variable (or `implicit`) means the route deliberately sends no key
    unsafe { std::env::set_var("UNDERSTUDY_TEST_EMPTY", "") };
    let w = W::parse_from(["x", "--route", "my-model-*=http://localhost:9/v1/systemone", "--route-key-env", "my-model-*=UNDERSTUDY_TEST_EMPTY", "--chat-route", "chatty=http://localhost:9/v1"]);
    let c = w.a.config_with(&lead_cfg, 0.25, factory()).unwrap();
    assert_eq!(c.mode, ServeMode::Serve);
    assert_eq!(c.bind, "127.0.0.1:8787");
    let names: Vec<_> = c.routes.iter().map(|r| (r.pattern.as_str(), r.url.as_str(), r.bearer.as_deref(), r.chat.is_some())).collect();
    assert_eq!(names, vec![
        ("my-model-*", "http://localhost:9/v1/systemone", None, false),
        ("chatty", "http://localhost:9/v1/chat/completions", None, true),
        ("glm-*", "http://c.example/v1/chat/completions", None, true),
        ("jev-*", "http://j.example/v1/systemone", Some("sekrit"), false),
        (RUNE, "http://r.example/v1/systemone", None, false),
    ]);
    assert!(c.routes[0].matches("my-model-7") && !c.routes[0].matches("my-model") && c.routes[4].matches(RUNE));
    // with no config and no --route there is nothing to serve to: an explicit error, not a built-in default
    let w = W::parse_from(["x"]);
    let e = w.a.config_with(&Config::default(), 0.1, factory()).err().expect("no routes").to_string();
    assert!(e.contains("--route") && e.contains("leads.toml"), "{e}");
    let w = W::parse_from(["x", "--no-default-routes"]);
    assert!(w.a.config_with(&lead_cfg, 0.1, factory()).is_err());
    // an unset key variable stops serve, instead of quietly forwarding callers' own Authorization headers (#18)
    let w = W::parse_from(["x", "--route", "m=http://localhost:9/v1/systemone", "--route-key-env", "m=UNDERSTUDY_TEST_UNSET"]);
    let e = format!("{:#}", w.a.config_with(&Config::default(), 0.1, factory()).err().expect("unset --route-key-env"));
    assert!(e.contains("UNDERSTUDY_TEST_UNSET"), "{e}");
    let unset_cfg = Config::parse("[leads.jev]\nurl = \"http://j.example/v1/systemone\"\nmodel = \"jev-1\"\nkey_env = \"UNDERSTUDY_TEST_UNSET\"\n").unwrap();
    let e = format!("{:#}", W::parse_from(["x"]).a.config_with(&unset_cfg, 0.1, factory()).err().expect("unset key_env"));
    assert!(e.contains("UNDERSTUDY_TEST_UNSET") && e.contains("--no-default-routes"), "{e}");
    assert!(W::parse_from(["x", "--no-default-routes", "--lead-url", "http://l.example/v1/systemone"]).a.config_with(&unset_cfg, 0.1, factory()).is_ok());
}

#[test]
fn shadow_learns_per_upstream_and_model_and_keeps_request_names_apart() {
    let (rune, jev) = (Fake::start(oracle(true, Duration::ZERO)), Fake::start(oracle(true, Duration::ZERO)));
    let srv = serve(ServeMode::Shadow, &rune, &jev);
    // Rust's `decision`, Go's `action`, and both at once under identical specs
    let q = || json!({"decision": choice("Which way?", &[("A", "heal"), ("B", "tune")])});
    let go = || json!({"action": choice("Which way?", &[("A", "heal"), ("B", "tune")])});
    let both = || json!({"decision": choice("Which way?", &[("A", "heal"), ("B", "tune")]), "action": choice("Which way?", &[("A", "heal"), ("B", "tune")])});
    let ag = agent();
    for (i, mk) in [&q as &dyn Fn() -> Value, &go, &both].iter().enumerate() {
        let out = post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, "an error happened", mk()), &[]);
        let names: Vec<_> = out.json()["answers"].as_object().unwrap().keys().cloned().collect();
        assert_eq!(names.len(), if i == 2 { 2 } else { 1 });
    }
    post_with(&ag, srv.addr, "/v1/systemone", &request("jev-latest", "an error happened", q()), &[]);
    post_with(&ag, srv.addr, "/v1/systemone", &request("jev-preview", "all ok here", q()), &[]);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    // one learner per spec within a namespace, however it was named; the same spec under another model is separate
    let r = learners(&srv, "rune", RUNE);
    assert_eq!(r.len(), 1);
    assert_eq!(r[0].2, 1, "one distinct state, however many names");
    assert_eq!(learners(&srv, "jev", "jev-latest").len(), 1);
    assert_eq!(learners(&srv, "jev", "jev-preview").len(), 1);
    assert_eq!(rune.calls(), 3);
    assert_eq!(jev.calls(), 2);
    let st = srv.status();
    assert_eq!(st["namespaces"].as_array().unwrap().len(), 3);
    assert_eq!(st["learned"], 5);
}

/// Teach a question to graduation, then check what serve mode answers locally.
fn local_after_graduation(probs: bool, names: &[&str], model: &str, criteria: &[(&str, &str)]) {
    let up = Fake::start(oracle(probs, Duration::ZERO));
    let srv = serve(ServeMode::Serve, &up, &up);
    let questions = || Value::Object(names.iter().map(|n| (n.to_string(), choice("Which way?", criteria))).collect());
    let up_name = if model.starts_with("jev") { "jev" } else { "rune" };
    // before graduation everything is forwarded
    let first = post(srv.addr, &request(model, "an error happened", questions()));
    assert_eq!(first.h("x-understudy"), Some("lead"));
    teach(&srv, model, 220, 3, &questions);
    let l = learners(&srv, up_name, model);
    assert_eq!(l.len(), 1, "identical specs under different names share one learner");
    assert_eq!(l[0].1, "graduated", "{l:?}");
    // local answers: no upstream call, the exact envelope, the right class
    let calls = up.calls();
    let mut r = Xoshiro::new(99);
    let (mut local, mut wrong, total) = (0, 0, 100);
    let mut keys: Vec<&str> = criteria.iter().map(|c| c.0).collect();
    keys.sort();
    for _ in 0..total {
        let error = r.uniform() < 0.35;
        let st = state_text(&mut r, error);
        let out = post(srv.addr, &request(model, &st, questions()));
        assert_eq!(out.status, 200);
        if out.h("x-understudy") != Some("local") {
            continue;
        }
        local += 1;
        let v = out.json();
        assert_eq!(v["model"], model);
        assert_eq!(v["usage"], json!({"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}));
        let answers = v["answers"].as_object().unwrap();
        let mut got: Vec<&str> = answers.keys().map(String::as_str).collect();
        got.sort();
        let mut want = names.to_vec();
        want.sort();
        assert_eq!(got, want, "answers keys are exactly the submitted names");
        for a in answers.values() {
            assert_eq!(a["type"], "choice");
            let c = a["choice"].as_str().unwrap();
            assert!(keys.contains(&c), "choice {c:?} is one of the criteria keys");
            let want = if error { keys[0] } else { keys[keys.len() - 1] };
            wrong += usize::from(c != want);
            let p = a["probabilities"].as_object().unwrap();
            assert_eq!(p.len(), keys.len());
            assert!(p.keys().all(|k| keys.contains(&k.as_str())));
            let units: i64 = p.values().map(|x| (x.as_f64().unwrap() * 1e4).round() as i64).sum();
            assert_eq!(units, 10_000, "the printed probabilities sum to exactly 1: {p:?}");
            assert_eq!(a["confidence"].as_f64().unwrap(), p[c].as_f64().unwrap());
        }
    }
    assert!(local >= 80, "graduated and eligible requests are served locally: {local}/{total}");
    assert_eq!(wrong, 0, "the local answers follow the lead");
    assert_eq!(up.calls(), calls + (total - local), "local answers cost no upstream call");
}

#[test]
fn serve_answers_locally_only_after_graduation() {
    local_after_graduation(true, &["decision"], RUNE, &[("A", "heal"), ("B", "tune")]);
}

#[test]
fn serve_handles_go_names_unicode_labels_and_aliases() {
    local_after_graduation(true, &["action"], "jev-latest", &[("Héal ✨ (+20 HP)", "heal up"), ("Tune up — 调整", "upgrade a card"), ("Leave", "walk away")]);
    local_after_graduation(true, &["decision", "action"], RUNE, &[("A", "heal"), ("B", "tune")]);
}

#[test]
fn choice_only_upstream_answers_teach_just_as_well() {
    local_after_graduation(false, &["decision"], RUNE, &[("A", "heal"), ("B", "tune")]);
}

#[test]
fn serve_forwards_whole_requests_that_are_not_entirely_local() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let srv = serve(ServeMode::Serve, &up, &up);
    let known = || spec();
    teach(&srv, RUNE, 200, 5, &known);
    assert_eq!(learners(&srv, "rune", RUNE)[0].1, "graduated");
    let st = "alpha error beta error error";
    let local = |req: Vec<u8>| post(srv.addr, &req);
    assert_eq!(local(request(RUNE, st, known())).h("x-understudy"), Some("local"));
    // the criteria in another order: the same question
    let reordered = json!({"decision": choice("Which way?", &[("Tune up", "upgrade a card"), ("Héal ✨", "heal up")])});
    let out = local(request(RUNE, st, reordered));
    assert_eq!(out.h("x-understudy"), Some("local"));
    assert_eq!(out.json()["answers"]["decision"]["choice"], "Héal ✨");
    // another criteria set, another instruction, another model: different questions, never answered locally
    let extra = json!({"decision": choice("Which way?", &[("Héal ✨", "heal up"), ("Tune up", "upgrade a card"), ("Leave", "go")])});
    assert_eq!(local(request(RUNE, st, extra)).h("x-understudy"), Some("lead"));
    let other = json!({"decision": choice("Which way, really?", &[("Héal ✨", "heal up"), ("Tune up", "upgrade a card")])});
    assert_eq!(local(request(RUNE, st, other)).h("x-understudy"), Some("lead"));
    assert_eq!(local(request("jev-latest", st, known())).h("x-understudy"), Some("lead"));
    // one graduated question next to an unknown-type one: the whole request goes to the lead, opaque part and all
    let mixed = json!({"decision": choice("Which way?", &[("Héal ✨", "heal up"), ("Tune up", "upgrade a card")]), "other": {"type": "embedding", "instructions": "?", "criteria": {"x": "y"}}});
    let body = request(RUNE, st, mixed);
    let calls = up.calls();
    let out = local(body.clone());
    assert_eq!(out.h("x-understudy"), Some("lead"));
    assert_eq!(out.json()["answers"]["other"]["type"], "mystery", "the lead's answer to the unknown type is returned as it came");
    assert_eq!(up.calls(), calls + 1);
    assert_eq!(up.seen.lock().unwrap().last().unwrap().body, body);
    // an unsupported type alone creates no learner
    let only = request("jev-latest", st, json!({"o": {"type": "embedding", "instructions": "?", "criteria": {"x": "y"}}}));
    assert_eq!(local(only).status, 200);
    assert!(srv.wait_idle(Duration::from_secs(5)));
    assert_eq!(learners(&srv, "jev", "jev-latest").len(), 1, "only the supported question of the earlier request");
}

#[test]
fn requests_during_a_refit_neither_wait_nor_fail() {
    let up = Fake::start(oracle(true, Duration::from_millis(20)));
    let srv = serve(ServeMode::Serve, &up, &up);
    teach(&srv, RUNE, 200, 8, &spec);
    assert_eq!(learners(&srv, "rune", RUNE)[0].1, "graduated");
    // hold the namespace the way a long refit does: serve forwards, shadow-style learning jobs queue (and drop)
    let t = Instant::now();
    srv.with_proxy("rune", RUNE, |_| {
        std::thread::scope(|s| {
            let hs: Vec<_> = (0..24)
                .map(|i| {
                    let addr = srv.addr;
                    s.spawn(move || {
                        let mut r = Xoshiro::new(500 + i);
                        let error = r.uniform() < 0.5;
                        let st = state_text(&mut r, error);
                        post(addr, &request(RUNE, &st, spec()))
                    })
                })
                .collect();
            for h in hs {
                let out = h.join().unwrap();
                assert_eq!(out.status, 200);
                assert_eq!(out.h("x-understudy"), Some("lead"), "a busy namespace forwards");
            }
        });
    })
    .unwrap();
    assert!(t.elapsed() < Duration::from_secs(5), "{:?}", t.elapsed());
    assert!(srv.status()["local_busy"].as_u64().unwrap() >= 24);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    // and afterwards it serves locally again
    let out = post(srv.addr, &request(RUNE, "alpha error error beta error", spec()));
    assert_eq!(out.h("x-understudy"), Some("local"));
}

#[test]
fn a_full_learning_queue_drops_and_counts_but_never_blocks_a_response() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let mut c = config(ServeMode::Shadow, &up.url(), &up.url());
    c.queue = 2;
    let srv = start(c).unwrap();
    post(srv.addr, &request(RUNE, "seed error", spec()));
    assert!(srv.wait_idle(Duration::from_secs(5)));
    let t = Instant::now();
    srv.with_proxy("rune", RUNE, |_| {
        for i in 0..20 {
            let out = post(srv.addr, &request(RUNE, &format!("state {i} error"), spec()));
            assert_eq!(out.status, 200);
        }
    })
    .unwrap();
    assert!(t.elapsed() < Duration::from_secs(5));
    assert!(srv.wait_idle(Duration::from_secs(10)));
    let st = srv.status();
    assert!(st["learn_dropped"].as_u64().unwrap() >= 10, "{st}");
}

#[test]
fn concurrent_requests_do_not_serialize_behind_upstream_calls() {
    let up = Fake::start(oracle(true, Duration::from_millis(250)));
    for mode in [ServeMode::Forward, ServeMode::Shadow, ServeMode::Serve] {
        let srv = serve(mode, &up, &up);
        let t = Instant::now();
        std::thread::scope(|s| {
            let hs: Vec<_> = (0..24).map(|i| s.spawn(move || post(srv.addr, &request(RUNE, &format!("state {i} error"), spec())))).collect();
            for h in hs {
                let o = h.join().unwrap();
                assert_eq!(o.status, 200, "{mode:?}: {}", String::from_utf8_lossy(&o.body));
            }
        });
        // serialized it would take 24 x 250 ms = 6 s
        assert!(t.elapsed() < Duration::from_millis(2500), "{mode:?}: {:?}", t.elapsed());
    }
}

#[test]
fn the_capture_log_records_each_request_and_optionally_the_bodies() {
    let up = Fake::start(oracle(true, Duration::from_millis(5)));
    for bodies in [false, true] {
        let dir = tmp("capture");
        let log = dir.join("capture.jsonl");
        let mut c = config(ServeMode::Shadow, &up.url(), &up.url());
        c.capture = Some(log.clone());
        c.capture_bodies = bodies;
        let srv = start(c).unwrap();
        let qs = json!({"decision": choice("Which way?", &[("A", "heal"), ("B", "tune")]), "action": choice("Which way?", &[("A", "heal"), ("B", "tune")]), "w": {"type": "embedding"}});
        let req = request(RUNE, "an error", qs);
        let ok = post(srv.addr, &req);
        let fail = post(srv.addr, &request("jev-latest", "x", spec()));
        assert_eq!((ok.status, fail.status), (200, 200));
        assert!(srv.wait_idle(Duration::from_secs(5)));
        srv.stop();
        let lines: Vec<Value> = std::fs::read_to_string(&log).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines.len(), 2);
        let e = lines.iter().find(|l| l["upstream"] == "rune").unwrap();
        for k in ["ts", "model", "upstream", "mode", "routed", "status", "latency_ms", "upstream_ms", "usage", "state_sha", "questions"] {
            assert!(!e[k].is_null(), "{k} in {e}");
        }
        assert_eq!((e["model"].as_str(), e["mode"].as_str(), e["routed"].as_str(), e["status"].as_u64()), (Some(RUNE), Some("shadow"), Some("lead"), Some(200)));
        assert!(e["latency_ms"].as_f64().unwrap() >= e["upstream_ms"].as_f64().unwrap() && e["upstream_ms"].as_f64().unwrap() >= 5.0);
        assert_eq!(e["usage"]["input_tokens"], 100);
        let qs = e["questions"].as_array().unwrap();
        let names: Vec<_> = qs.iter().map(|q| q["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["decision", "action", "w"]);
        assert_eq!(qs[0]["spec_hash"], qs[1]["spec_hash"], "identical specs hash alike under different names");
        assert_eq!(qs[0]["spec_hash"].as_str().unwrap().len(), 16);
        assert_eq!((qs[0]["opaque"].clone(), qs[2]["opaque"].clone()), (json!(false), json!(true)));
        assert_eq!(qs[0]["understudent"]["eligible"], false);
        assert_eq!(qs[0]["lead"], "A");
        assert_eq!(e.get("request").is_some(), bodies);
        assert_eq!(e.get("response").is_some(), bodies);
        if bodies {
            assert_eq!(e["request"]["state"], "an error");
            assert_eq!(e["response"]["answers"]["decision"]["choice"], "A");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn would_be_answers_and_agreement_are_logged_once_the_understudent_has_graduated() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let dir = tmp("shadowlog");
    let log = dir.join("c.jsonl");
    let mut c = config(ServeMode::Shadow, &up.url(), &up.url());
    c.capture = Some(log.clone());
    let srv = start(c).unwrap();
    teach(&srv, RUNE, 200, 11, &spec);
    for i in 0..20 {
        let mut r = Xoshiro::new(900 + i);
        let error = r.uniform() < 0.4;
        let st = state_text(&mut r, error);
        post(srv.addr, &request(RUNE, &st, spec()));
    }
    assert!(srv.wait_idle(Duration::from_secs(10)));
    srv.stop();
    let lines: Vec<Value> = std::fs::read_to_string(&log).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let tail: Vec<&Value> = lines.iter().rev().take(20).collect();
    let eligible = tail.iter().filter(|l| l["questions"][0]["understudent"]["would_answer_local"] == true).count();
    assert!(eligible >= 15, "{eligible}");
    assert!(tail.iter().all(|l| l["questions"][0]["agree"] != json!(false)), "the understudent agrees with the lead");
    assert!(tail.iter().all(|l| l["questions"][0]["understudent"]["probs"].is_object()));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn learners_survive_a_restart_through_snapshot_dir() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let dir = tmp("probes");
    let mut c = config(ServeMode::Serve, &up.url(), &up.url());
    c.snapshot_dir = Some(dir.join("p"));
    let srv = start(c).unwrap();
    teach(&srv, RUNE, 200, 4, &spec);
    assert_eq!(learners(&srv, "rune", RUNE)[0].1, "graduated");
    srv.stop(); // saves
    let mut c = config(ServeMode::Serve, &up.url(), &up.url());
    c.snapshot_dir = Some(dir.join("p"));
    let srv = start(c).unwrap();
    // the namespace is built by the first request that names it; the restored learner serves at once
    let first = post(srv.addr, &request(RUNE, "alpha error error beta error", spec()));
    assert!(srv.wait_idle(Duration::from_secs(10)));
    let l = learners(&srv, "rune", RUNE);
    assert_eq!(l.len(), 1);
    assert!(l[0].2 >= 60, "{l:?}");
    let _ = first;
    let out = post(srv.addr, &request(RUNE, "alpha error error beta error", spec()));
    assert_eq!(out.h("x-understudy"), Some("local"));
    assert_eq!(out.json()["answers"]["decision"]["choice"], "Héal ✨");
    drop(srv);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn audits_of_local_answers_reach_the_lead_in_the_background() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let mut c = config(ServeMode::Serve, &up.url(), &up.url());
    c.audit_rate = 1.0;
    let srv = start(c).unwrap();
    teach(&srv, RUNE, 200, 6, &spec);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    let (before, audits) = (up.calls(), srv.status()["audits"].as_u64().unwrap());
    let out = post(srv.addr, &request(RUNE, "alpha error error beta error", spec()));
    assert_eq!(out.h("x-understudy"), Some("local"));
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert_eq!(up.calls(), before + 1, "the audit call");
    assert_eq!(srv.status()["audits"].as_u64().unwrap(), audits + 1);
}

/// Shadow overhead against a direct call to a fake upstream with a fixed 100 ms latency. `UNDERSTUDY_OVERHEAD_N`
/// sets the number of calls per side (default 30; the reported numbers use 1000, run with `--nocapture`).
#[test]
fn shadow_adds_under_a_couple_of_milliseconds() {
    let n: usize = std::env::var("UNDERSTUDY_OVERHEAD_N").ok().and_then(|x| x.parse().ok()).unwrap_or(30);
    let up = Fake::start(oracle(true, Duration::from_millis(100)));
    let srv = serve(ServeMode::Shadow, &up, &up);
    // a typical caller's request: a few KB of state, a handful of options
    let mut r = Xoshiro::new(1);
    let state: String = (0..600).map(|_| FILLER[(r.next_u64() % 12) as usize]).collect::<Vec<_>>().join(" ");
    let crit: Vec<(String, String)> = (0..8).map(|i| (format!("Play card {i} on enemy"), format!("deals {} damage; you would lose about {} HP", i * 3, 10 - i))).collect();
    let crit_ref: Vec<(&str, &str)> = crit.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let qs = json!({"decision": choice("Combat: you have 3 of 3 Energy left.", &crit_ref)});
    let (direct_ag, proxy_ag) = (agent(), agent());
    let (mut d, mut p, mut fails) = (vec![], vec![], 0);
    for i in 0..n + 5 {
        // a new state each time, so the proxy has real work to queue
        let body = request(RUNE, &format!("{state} step {i}"), qs.clone());
        let t = Instant::now();
        let a = post_with(&direct_ag, up.addr, "/v1/systemone", &body, &[]);
        let td = t.elapsed();
        let t = Instant::now();
        let b = post_with(&proxy_ag, srv.addr, "/v1/systemone", &body, &[]);
        let tp = t.elapsed();
        fails += usize::from(a.status != 200 || b.status != 200 || a.body != b.body);
        if i >= 5 {
            d.push(td.as_secs_f64() * 1e3);
            p.push(tp.as_secs_f64() * 1e3);
        }
    }
    assert_eq!(fails, 0, "no added failure modes: same status and bytes on every call");
    let q = |v: &[f64], f: f64| {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        s[((s.len() - 1) as f64 * f).round() as usize]
    };
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    println!("shadow overhead over {n} calls with a 100 ms upstream (ms): direct p50 {:.3} p95 {:.3} p99 {:.3} | via serve p50 {:.3} p95 {:.3} p99 {:.3} | added p50 {:.3} p95 {:.3} p99 {:.3} mean {:.3}",
        q(&d, 0.5), q(&d, 0.95), q(&d, 0.99), q(&p, 0.5), q(&p, 0.95), q(&p, 0.99), q(&p, 0.5) - q(&d, 0.5), q(&p, 0.95) - q(&d, 0.95), q(&p, 0.99) - q(&d, 0.99), mean(&p) - mean(&d));
    let allowed = overhead_allowed(q(&d, 0.5));
    if !timing_asserts() {
        return;
    }
    assert!(q(&p, 0.5) - q(&d, 0.5) < allowed, "added p50 {:.3} ms (direct {:.3}; allowed {allowed:.1})", q(&p, 0.5) - q(&d, 0.5), q(&d, 0.5));
}

/// Whether wall-clock performance bounds are asserted (`UNDERSTUDY_TIMING_TESTS=1`, set by the Linux CI job). Elsewhere
/// the latency tests print their numbers and check only that every call succeeded: a shared or loaded machine (a macOS
/// runner has taken 720 ms at p99 for a 100 ms upstream) makes wall-clock bounds flaky, and the invariants behind them
/// have timing-free tests of their own.
fn timing_asserts() -> bool {
    std::env::var("UNDERSTUDY_TIMING_TESTS").is_ok_and(|v| v == "1")
}

/// The added p50 latency a wall-clock test accepts: 10 ms, or 15% of the direct call's p50 when the machine is so loaded
/// that the direct call itself runs slow (the overhead then grows with the load, not with the proxy).
fn overhead_allowed(direct_p50_ms: f64) -> f64 {
    10.0f64.max(0.15 * direct_p50_ms)
}

// ---- race ---------------------------------------------------------------------------------------------------------

/// The oracle with a delay (ms) that a test can change while the server runs.
fn slowable(delay_ms: &Arc<AtomicU64>) -> Handler {
    let inner = oracle(true, Duration::ZERO);
    let d = delay_ms.clone();
    Arc::new(move |s: &Seen| {
        let mut r = inner(s);
        r.delay = Duration::from_millis(d.load(Ordering::Relaxed));
        r
    })
}

fn capture_lines(log: &std::path::Path) -> Vec<Value> {
    std::fs::read_to_string(log).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

/// A race server whose learner has graduated on `spec()`, with the fake's delay at `delay_ms` afterwards.
fn graduated_race(delay_ms: &Arc<AtomicU64>, cap: usize) -> (Fake, Server, PathBuf) {
    let up = Fake::start(slowable(delay_ms));
    let dir = tmp("race");
    let log = dir.join("capture.jsonl");
    let mut c = config(ServeMode::Race, &up.url(), &up.url());
    c.capture = Some(log.clone());
    c.race_max_inflight = cap;
    let srv = start(c).unwrap();
    delay_ms.store(0, Ordering::Relaxed);
    teach(&srv, RUNE, 220, 3, &spec);
    assert_eq!(learners(&srv, "rune", RUNE)[0].1, "graduated");
    (up, srv, log)
}

#[test]
fn race_forwarded_calls_add_no_latency_to_the_lead() {
    let delay = Arc::new(AtomicU64::new(100));
    let up = Fake::start(slowable(&delay));
    let srv = serve(ServeMode::Race, &up, &up);
    let (direct, via) = (agent(), agent());
    let (mut d, mut p) = (vec![], vec![]);
    for i in 0..25 {
        // never graduated (one fresh state each time), so every call is forwarded
        let body = request(RUNE, &format!("alpha beta gamma step {i}"), spec());
        let t = Instant::now();
        let a = post_with(&direct, up.addr, "/v1/systemone", &body, &[]);
        let td = t.elapsed();
        let t = Instant::now();
        let b = post_with(&via, srv.addr, "/v1/systemone", &body, &[]);
        let tp = t.elapsed();
        assert_eq!((a.status, &a.body), (b.status, &b.body), "the lead's bytes, unchanged");
        assert_eq!(b.h("x-understudy"), Some("lead"));
        if i >= 5 {
            d.push(td.as_secs_f64() * 1e3);
            p.push(tp.as_secs_f64() * 1e3);
        }
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    let (md, mp) = (med(&mut d), med(&mut p));
    // a loose bound relative to the direct call, as for shadow: this binary runs dozens of tests in parallel, and on a
    // shared runner the direct call alone has taken 189 ms against a 100 ms upstream; the invariant itself is checked
    // without timing noise in the next test
    let allowed = overhead_allowed(md);
    println!("race forwarded overhead (ms): direct p50 {md:.3}, via serve {mp:.3}, added {:.3}, allowed {allowed:.1}", mp - md);
    if !timing_asserts() {
        return;
    }
    assert!(mp - md < allowed, "race adds {:.3} ms at p50 (direct {md:.3}, via {mp:.3}; allowed {allowed:.1})", mp - md);
}

#[test]
fn a_race_forward_never_waits_for_a_slow_local_computation() {
    let delay = Arc::new(AtomicU64::new(0));
    let up = Fake::start(slowable(&delay));
    let mut c = config(ServeMode::Race, &up.url(), &up.url());
    // the local path may wait this long for the namespace (a refit holds it), so a race that waited for it would show
    c.local_wait = Duration::from_millis(2000);
    let srv = Arc::new(start(c).unwrap());
    teach(&srv, RUNE, 40, 3, &spec);
    delay.store(50, Ordering::Relaxed);
    // hold the namespace as a long refit would, for 3 s
    let (held, s2) = (Arc::new(std::sync::Barrier::new(2)), srv.clone());
    let h2 = held.clone();
    let holder = std::thread::spawn(move || {
        s2.with_proxy("rune", RUNE, |_| {
            h2.wait();
            std::thread::sleep(Duration::from_millis(3000));
        });
    });
    held.wait();
    let t = Instant::now();
    let out = post(srv.addr, &request(RUNE, "alpha beta gamma fresh", spec()));
    let took = t.elapsed();
    assert_eq!(out.h("x-understudy"), Some("lead"));
    assert!(took < Duration::from_millis(1500), "the forwarded answer took {took:?}: it waited for the local path (up to 2 s)");
    holder.join().unwrap();
}

#[test]
fn race_returns_a_local_answer_before_a_slow_lead_and_records_the_lead_as_an_audit() {
    let delay = Arc::new(AtomicU64::new(0));
    let (up, srv, log) = graduated_race(&delay, 64);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    delay.store(600, Ordering::Relaxed);
    let before = up.calls();
    let t = Instant::now();
    let out = post(srv.addr, &request(RUNE, "alpha error error beta error", spec()));
    let took = t.elapsed();
    assert_eq!(out.h("x-understudy"), Some("local"));
    assert_eq!(out.json()["answers"]["decision"]["choice"], "Héal ✨");
    assert!(took < Duration::from_millis(300), "the local answer does not wait for the lead: {took:?}");
    // the lead was called at once, and its answer is still audited afterwards
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert_eq!(up.calls(), before + 1);
    assert!(srv.status()["race_local"].as_u64().unwrap() >= 1);
    srv.stop();
    let lines = capture_lines(&log);
    let req = lines.iter().rev().find(|l| l["kind"] == "request" && l["routed"] == "local").expect("the local request line");
    let aud = lines.iter().rev().find(|l| l["kind"] == "audit" && l["race_id"] == req["race_id"]).expect("its audit line");
    assert_eq!((req["mode"].as_str(), req["status"].as_u64()), (Some("race"), Some(200)));
    assert!(req["local_ms"].as_f64().is_some());
    assert!(req["latency_ms"].as_f64().unwrap() < 300.0);
    assert!(aud["lead_ms"].as_f64().unwrap() >= 600.0, "{aud}");
    assert_eq!(aud["routed"], "local");
    assert_eq!(aud["questions"][0]["agree"], true, "{aud}");
    assert_eq!(aud["questions"][0]["lead"], "Héal ✨");
    assert_eq!(aud["questions"][0]["served"]["label"], "Héal ✨");
}

#[test]
fn race_forwards_what_is_not_local_and_logs_local_and_lead_times() {
    let delay = Arc::new(AtomicU64::new(0));
    let (up, srv, log) = graduated_race(&delay, 64);
    delay.store(20, Ordering::Relaxed);
    let before = up.calls();
    // a question the learner has never seen: forwarded
    let other = json!({"decision": choice("Another question?", &[("X", "x"), ("Y", "y")])});
    let out = post(srv.addr, &request(RUNE, "an error", other));
    assert_eq!(out.h("x-understudy"), Some("lead"));
    assert_eq!(up.calls(), before + 1);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    srv.stop();
    let lines = capture_lines(&log);
    let e = lines.iter().rev().find(|l| l["kind"] == "request" && l["routed"] == "lead").unwrap();
    assert_eq!(e["mode"], "race");
    assert!(e["lead_ms"].as_f64().unwrap() >= 20.0);
    assert!(e.get("local_ms").is_some());
}

#[test]
fn race_passes_errors_through_and_only_logs_a_lead_error_after_a_local_answer() {
    // errors pass through unchanged when nothing local is returned
    let up = Fake::start(Arc::new(|_| reply(429, &[("content-type", "application/json"), ("retry-after", "7")], br#"{"error":"rate limited"}"#.to_vec())));
    let srv = serve(ServeMode::Race, &up, &up);
    let out = post(srv.addr, &request(RUNE, "some state", spec()));
    assert_eq!((out.status, out.h("retry-after"), out.h("x-understudy")), (429, Some("7"), Some("lead")));
    assert_eq!(out.body, br#"{"error":"rate limited"}"#);
    drop(srv);
    // a transport failure is a 502, as in shadow
    let dead = "127.0.0.1:1";
    let srv = start(config(ServeMode::Race, &format!("http://{dead}/v1/systemone"), &format!("http://{dead}/v1/systemone"))).unwrap();
    let out = post(srv.addr, &request(RUNE, "some state", spec()));
    assert_eq!((out.status, out.h("x-understudy")), (502, Some("error")));
    drop(srv);
    // the lead fails after the local answer went out: the client still has the local answer, the log has the error
    let fail = Arc::new(AtomicU64::new(0));
    let (f2, inner) = (fail.clone(), oracle(true, Duration::ZERO));
    let up = Fake::start(Arc::new(move |s: &Seen| {
        if f2.load(Ordering::Relaxed) == 1 {
            let mut r = reply(500, &[("content-type", "text/plain")], b"boom".to_vec());
            r.delay = Duration::from_millis(100);
            r
        } else {
            inner(s)
        }
    }));
    let dir = tmp("race-err");
    let log = dir.join("capture.jsonl");
    let mut c = config(ServeMode::Race, &up.url(), &up.url());
    c.capture = Some(log.clone());
    let srv = start(c).unwrap();
    teach(&srv, RUNE, 220, 3, &spec);
    fail.store(1, Ordering::Relaxed);
    let out = post(srv.addr, &request(RUNE, "alpha error error beta error", spec()));
    assert_eq!((out.status, out.h("x-understudy")), (200, Some("local")));
    assert!(srv.wait_idle(Duration::from_secs(10)));
    srv.stop();
    let lines = capture_lines(&log);
    let aud = lines.iter().rev().find(|l| l["kind"] == "audit").expect("the failed audit is logged");
    assert_eq!(aud["status"], 500);
}

#[test]
fn race_caps_background_lead_calls_and_then_behaves_like_serve() {
    let delay = Arc::new(AtomicU64::new(0));
    let (up, srv, _log) = graduated_race(&delay, 1);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    delay.store(700, Ordering::Relaxed);
    let before = up.calls();
    let capped0 = srv.status()["race_capped"].as_u64().unwrap();
    let first = post(srv.addr, &request(RUNE, "alpha error error beta error", spec()));
    assert_eq!(first.h("x-understudy"), Some("local"));
    // the first lead call is still in flight: the cap is reached, so this request is handled as in serve mode
    // (answered locally, no lead call of its own)
    let second = post(srv.addr, &request(RUNE, "gamma error error eta error", spec()));
    assert_eq!(second.h("x-understudy"), Some("local"));
    assert_eq!(srv.status()["race_capped"].as_u64().unwrap(), capped0 + 1);
    assert_eq!(srv.status()["race_inflight"], 1);
    // and an ungraduated question past the cap is simply forwarded
    let other = json!({"decision": choice("Another question?", &[("X", "x"), ("Y", "y")])});
    delay.store(0, Ordering::Relaxed);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert_eq!(up.calls(), before + 1, "only the first request called the lead");
    assert_eq!(srv.status()["race_inflight"], 0);
    let out = post(srv.addr, &request(RUNE, "an error", other));
    assert_eq!(out.h("x-understudy"), Some("lead"));
}


fn raw_exchange(addr: SocketAddr, wire: &[u8], reads: usize) -> String {
    use std::io::Write;
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(wire).unwrap();
    let mut out = vec![];
    let mut buf = [0u8; 8192];
    for _ in 0..reads {
        let n = s.read(&mut buf).unwrap();
        out.extend_from_slice(&buf[..n]);
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[test]
fn the_http_layer_reads_chunked_bodies_honours_expect_and_reuses_connections() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let srv = serve(ServeMode::Forward, &up, &up);
    let body = request(RUNE, "an error", spec());
    // a chunked request body is passed upstream whole (with a length)
    let (a, b) = body.split_at(10);
    let mut wire = b"POST /v1/systemone HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n".to_vec();
    for c in [a, b] {
        wire.extend_from_slice(format!("{:x}\r\n", c.len()).as_bytes());
        wire.extend_from_slice(c);
        wire.extend_from_slice(b"\r\n");
    }
    wire.extend_from_slice(b"0\r\n\r\n");
    let r = raw_exchange(srv.addr, &wire, 1);
    assert!(r.starts_with("HTTP/1.1 200 OK"), "{r}");
    assert_eq!(up.seen.lock().unwrap()[0].body, body);
    // Expect: 100-continue gets an interim response, then the real one
    let head = format!("POST /v1/systemone HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
    let mut s = std::net::TcpStream::connect(srv.addr).unwrap();
    use std::io::Write;
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(head.as_bytes()).unwrap();
    let mut buf = [0u8; 64];
    let n = s.read(&mut buf).unwrap();
    assert!(String::from_utf8_lossy(&buf[..n]).starts_with("HTTP/1.1 100 Continue"));
    s.write_all(&body).unwrap();
    let mut rest = String::new();
    s.read_to_string(&mut rest).unwrap();
    assert!(rest.starts_with("HTTP/1.1 200 OK"), "{rest}");
    // garbage and oversize requests are refused without hurting the server
    assert!(raw_exchange(srv.addr, b"NOT HTTP\r\n\r\n", 1).starts_with("HTTP/1.1 400"));
    let r = raw_exchange(srv.addr, b"POST /v1/systemone HTTP/1.1\r\nContent-Length: 999999999999\r\n\r\n", 1);
    assert!(r.starts_with("HTTP/1.1 413"), "{r}");
    // many sequential requests on one connection use one upstream connection's worth of proxy threads
    let ag = agent();
    for i in 0..50 {
        assert_eq!(post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, &format!("s{i}"), spec()), &[]).status, 200);
    }
    // the connection cap answers 503 instead of queueing
    let mut c = config(ServeMode::Forward, &up.url(), &up.url());
    c.max_conns = 1;
    let capped = start(c).unwrap();
    let _held = std::net::TcpStream::connect(capped.addr).unwrap();
    std::thread::sleep(Duration::from_millis(100));
    let r = raw_exchange(capped.addr, b"GET /healthz HTTP/1.1\r\nConnection: close\r\n\r\n", 1);
    assert!(r.starts_with("HTTP/1.1 503"), "{r}");
}


// ---- the review's findings ---------------------------------------------------------------------------------------

use std::io::Write;
use std::sync::atomic::AtomicBool;

/// Everything the server sends until it closes the connection (a test that hangs here means it did not close).
fn raw_all(addr: SocketAddr, wire: &[u8]) -> String {
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(8))).unwrap();
    s.write_all(wire).unwrap();
    let mut out = vec![];
    match s.read_to_end(&mut out) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => {}
        Err(e) => panic!("the connection stayed open: {e} (got {:?})", String::from_utf8_lossy(&out)),
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn head_of(r: &str) -> String {
    r.split("\r\n\r\n").next().unwrap_or("").to_ascii_lowercase()
}

/// A one-shot-per-connection upstream that sends exactly the bytes it is given (the in-crate `http` can't write
/// `Connection` headers or other raw oddities).
struct RawUp {
    addr: SocketAddr,
}

fn raw_upstream(response: Vec<u8>) -> RawUp {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    std::thread::spawn(move || {
        for s in l.incoming() {
            let Ok(mut s) = s else { continue };
            let response = response.clone();
            std::thread::spawn(move || {
                let mut buf = vec![];
                let mut b = [0u8; 4096];
                let end = loop {
                    let n = s.read(&mut b).unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&b[..n]);
                    if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break i + 4;
                    }
                };
                let head = String::from_utf8_lossy(&buf[..end]).into_owned();
                let want: usize = head.to_ascii_lowercase().lines().find_map(|l| l.strip_prefix("content-length:").map(|v| v.trim().parse().unwrap())).unwrap_or(0);
                while buf.len() < end + want {
                    let n = s.read(&mut b).unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&b[..n]);
                }
                let _ = head;
                let _ = s.write_all(&response);
            });
        }
    });
    RawUp { addr }
}

fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 == 1 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
        }
    }
    !c
}

/// A valid gzip stream (one stored deflate block) of `data`.
fn gzip(data: &[u8]) -> Vec<u8> {
    let n = data.len() as u16;
    let mut o = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff, 1];
    o.extend_from_slice(&n.to_le_bytes());
    o.extend_from_slice(&(!n).to_le_bytes());
    o.extend_from_slice(data);
    o.extend_from_slice(&crc32(data).to_le_bytes());
    o.extend_from_slice(&(data.len() as u32).to_le_bytes());
    o
}

fn json_post_wire(extra_headers: &str, body: &[u8]) -> Vec<u8> {
    let mut w = format!("POST /v1/systemone HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{extra_headers}\r\n", body.len()).into_bytes();
    w.extend_from_slice(body);
    w
}

fn ns_list(srv: &Server) -> Vec<Value> {
    srv.status()["namespaces"].as_array().unwrap().clone()
}

// #1

#[test]
fn a_snapshot_from_another_upstream_is_refused_and_never_reused() {
    let a = Fake::start(oracle(true, Duration::ZERO));
    let b = Fake::start(oracle(true, Duration::ZERO));
    let dir = tmp("ident");
    let mut c = config(ServeMode::Serve, &a.url(), &a.url());
    c.snapshot_dir = Some(dir.join("p"));
    let srv = start(c).unwrap();
    teach(&srv, RUNE, 200, 4, &spec);
    assert_eq!(learners(&srv, "rune", RUNE)[0].1, "graduated");
    let id = ns_list(&srv)[0]["identity"].clone();
    assert_eq!(id["upstream"], json!(a.url()), "{id}");
    srv.stop();
    let saved = std::fs::read_to_string(std::fs::read_dir(dir.join("p")).unwrap().next().unwrap().unwrap().path().join("snapshot.json")).unwrap();
    assert!(saved.contains(&a.url()), "the snapshot records its upstream");

    // the same upstream spelled differently (trailing slash) is the same namespace: its learners serve at once
    let mut c = config(ServeMode::Serve, &(a.url() + "/"), &(a.url() + "/"));
    c.snapshot_dir = Some(dir.join("p"));
    let srv = start(c).unwrap();
    post(srv.addr, &request(RUNE, "alpha error", spec()));
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert!(ns_list(&srv)[0]["error"].is_null(), "{:?}", ns_list(&srv));
    assert_eq!(post(srv.addr, &request(RUNE, "alpha error error beta error", spec())).h("x-understudy"), Some("local"));
    srv.stop();

    // another upstream with the same snapshot directory: refused with a clear error, answered by its own lead, no local
    let mut c = config(ServeMode::Serve, &b.url(), &b.url());
    c.snapshot_dir = Some(dir.join("p"));
    let srv = start(c).unwrap();
    for _ in 0..3 {
        let out = post(srv.addr, &request(RUNE, "alpha error error beta error", spec()));
        assert_eq!(out.h("x-understudy"), Some("lead"), "another upstream's learners must not answer");
        assert_eq!(out.status, 200);
    }
    assert!(srv.wait_idle(Duration::from_secs(10)));
    let ns = ns_list(&srv);
    let err = ns[0]["error"].as_str().unwrap_or_else(|| panic!("no error in {ns:?}"));
    assert!(err.contains("refusing to reuse") && err.contains(&a.url()) && err.contains(&b.url()), "{err}");
    assert!(learners(&srv, "rune", RUNE).is_empty());
    assert_eq!(b.calls(), 3);
    drop(srv);
    std::fs::remove_dir_all(dir).unwrap();
}

// #2

#[test]
fn namespaces_and_learners_are_capped_and_made_only_by_successful_answers() {
    // upstream errors and non-answers create nothing
    let bad = Fake::start(Arc::new(|s: &Seen| {
        let v: Value = serde_json::from_slice(&s.body).unwrap();
        if v["model"].as_str().unwrap().contains("500") { reply(500, &[("content-type", "application/json")], br#"{"error":"no"}"#.to_vec()) } else { reply(200, &[("content-type", "application/json")], br#"{"hello":"world"}"#.to_vec()) }
    }));
    let srv = serve(ServeMode::Shadow, &bad, &bad);
    for i in 0..6 {
        assert_eq!(post(srv.addr, &request(&format!("jev-500-{i}"), "an error", spec())).status, 500);
        assert_eq!(post(srv.addr, &request(&format!("jev-noanswer-{i}"), "an error", spec())).status, 200);
    }
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert!(ns_list(&srv).is_empty(), "no namespace without a successful answer: {:?}", ns_list(&srv));
    drop(srv);

    // namespaces: capped, the rest forward-only and counted
    let up = Fake::start(oracle(true, Duration::ZERO));
    let mut c = config(ServeMode::Shadow, &up.url(), &up.url());
    c.max_namespaces = 3;
    let srv = start(c).unwrap();
    for i in 0..10 {
        let out = post(srv.addr, &request(&format!("jev-anything-{i}"), "an error", spec()));
        assert_eq!((out.status, out.h("x-understudy")), (200, Some("lead")));
    }
    assert!(srv.wait_idle(Duration::from_secs(10)));
    let st = srv.status();
    assert_eq!(st["namespaces"].as_array().unwrap().len(), 3, "{st}");
    assert_eq!(st["namespaces_refused"], 7);
    drop(srv);

    // learners per namespace: capped and counted
    let mut c = config(ServeMode::Shadow, &up.url(), &up.url());
    c.max_learners = 2;
    let srv = start(c).unwrap();
    for i in 0..5 {
        let q = json!({"decision": choice(&format!("Which way {i}?"), &[("a", "x"), ("b", "y")])});
        assert_eq!(post(srv.addr, &request(RUNE, "an error", q)).status, 200);
        assert!(srv.wait_idle(Duration::from_secs(10)));
    }
    assert_eq!(learners(&srv, "rune", RUNE).len(), 2);
    assert_eq!(srv.status()["learners_refused"], 3);
}

// #3

#[test]
fn a_dripping_client_hits_the_total_deadline_and_a_stalled_reader_the_write_timeout() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let mut c = config(ServeMode::Forward, &up.url(), &up.url());
    c.read_deadline = Duration::from_secs(1);
    c.write_timeout = Duration::from_secs(1);
    let srv = start(c).unwrap();
    // bytes dripped well inside any per-read timeout still run out of total time
    let mut s = std::net::TcpStream::connect(srv.addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(8))).unwrap();
    s.write_all(b"POST /v1/systemone HTTP/1.1\r\nContent-Length: 1000\r\n\r\n").unwrap();
    let t = Instant::now();
    let mut closed = false;
    while t.elapsed() < Duration::from_secs(6) {
        if s.write_all(b"x").is_err() {
            closed = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(150));
    }
    let mut got = String::new();
    let _ = s.read_to_string(&mut got);
    assert!(closed || got.starts_with("HTTP/1.1 408") || t.elapsed() < Duration::from_secs(6), "{got}");
    assert!(t.elapsed() < Duration::from_secs(5), "the request had one second in total: {:?}", t.elapsed());
    assert!(got.is_empty() || got.starts_with("HTTP/1.1 408"), "{got}");
    // more than a few trailers
    let mut w = b"POST /v1/systemone HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n".to_vec();
    for i in 0..40 {
        w.extend_from_slice(format!("X-T{i}: 1\r\n").as_bytes());
    }
    w.extend_from_slice(b"\r\n");
    assert!(raw_all(srv.addr, &w).starts_with("HTTP/1.1 431"));
    drop(srv);

    // a client that never reads a big response frees its connection slot after the write timeout
    let big = Fake::start(Arc::new(|_: &Seen| reply(200, &[("content-type", "application/json")], vec![b' '; 48 << 20])));
    let mut c = config(ServeMode::Forward, &big.url(), &big.url());
    c.write_timeout = Duration::from_secs(1);
    c.max_conns = 1;
    let srv = start(c).unwrap();
    let mut s = std::net::TcpStream::connect(srv.addr).unwrap();
    s.write_all(&json_post_wire("", &request(RUNE, "an error", spec()))).unwrap();
    std::thread::sleep(Duration::from_secs(4)); // never reads
    let r = raw_all(srv.addr, b"GET /healthz HTTP/1.1\r\nConnection: close\r\n\r\n");
    assert!(r.starts_with("HTTP/1.1 200"), "the stalled connection must have been dropped: {}", &r[..r.len().min(80)]);
}

// #4

#[test]
fn ambiguous_request_framing_is_refused_and_closes_the_connection() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let srv = serve(ServeMode::Forward, &up, &up);
    let body = request(RUNE, "an error", spec());
    let n = body.len();
    let smuggled = format!("POST /v1/systemone HTTP/1.1\r\nContent-Length: {n}\r\n\r\n{}", String::from_utf8_lossy(&body));
    let hdr = "POST /v1/systemone HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n";
    let cases: Vec<(String, &str, String)> = vec![
        ("duplicate identical Content-Length".into(), "HTTP/1.1 400", format!("{hdr}Content-Length: {n}\r\nContent-Length: {n}\r\n\r\n")),
        ("conflicting Content-Length".into(), "HTTP/1.1 400", format!("{hdr}Content-Length: {n}\r\nContent-Length: 3\r\n\r\n")),
        ("Content-Length list".into(), "HTTP/1.1 400", format!("{hdr}Content-Length: {n}, {n}\r\n\r\n")),
        ("signed Content-Length".into(), "HTTP/1.1 400", format!("{hdr}Content-Length: +{n}\r\n\r\n")),
        ("TE and CL".into(), "HTTP/1.1 400", format!("{hdr}Content-Length: {n}\r\nTransfer-Encoding: chunked\r\n\r\n")),
        ("non-chunked TE".into(), "HTTP/1.1 501", format!("{hdr}Transfer-Encoding: gzip\r\n\r\n")),
        ("TE ending in chunked".into(), "HTTP/1.1 501", format!("{hdr}Transfer-Encoding: gzip, chunked\r\n\r\n")),
        ("substring TE".into(), "HTTP/1.1 501", format!("{hdr}Transfer-Encoding: xchunkedx\r\n\r\n")),
        ("two TE headers".into(), "HTTP/1.1 400", format!("{hdr}Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n")),
        ("chunk without CRLF".into(), "HTTP/1.1 400", format!("{hdr}Transfer-Encoding: chunked\r\n\r\n4\r\nabcdXX0\r\n\r\n")),
        ("chunk size with a sign".into(), "HTTP/1.1 400", format!("{hdr}Transfer-Encoding: chunked\r\n\r\n+4\r\nabcd\r\n0\r\n\r\n")),
        ("bare LF line".into(), "HTTP/1.1 400", format!("{hdr}Content-Length: {n}\n\r\n")),
        ("space before the colon".into(), "HTTP/1.1 400", format!("{hdr}Content-Length : {n}\r\n\r\n")),
        ("folded header".into(), "HTTP/1.1 400", format!("{hdr}X-A: 1\r\n  folded\r\n\r\n")),
    ];
    for (what, want, wire) in cases {
        // the body (and a whole second request) follow; neither may ever reach the upstream
        let mut w = wire.into_bytes();
        w.extend_from_slice(&body);
        w.extend_from_slice(smuggled.as_bytes());
        let r = raw_all(srv.addr, &w);
        assert!(r.starts_with(want), "{what}: {}", &r[..r.len().min(120)]);
        assert!(head_of(&r).contains("connection: close"), "{what}: {r}");
        assert_eq!(up.calls(), 0, "{what}");
    }
    // well-formed chunking is still fine, with trailers and extensions
    let mut w = format!("{hdr}Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n").into_bytes();
    w.extend_from_slice(format!("{:x};ext=1\r\n", body.len()).as_bytes());
    w.extend_from_slice(&body);
    w.extend_from_slice(b"\r\n0\r\nX-Trailer: 1\r\n\r\n");
    assert!(raw_all(srv.addr, &w).starts_with("HTTP/1.1 200"));
    assert_eq!(up.seen.lock().unwrap()[0].body, body);
}

// #5 and #6

#[test]
fn encoded_bodies_and_repeated_headers_pass_through_untouched() {
    let payload = gzip(br#"{"model":"jev-1","answers":{}}"#);
    let gz = payload.clone();
    let up = Fake::start(Arc::new(move |_: &Seen| {
        reply(200, &[("content-type", "application/json"), ("content-encoding", "gzip"), ("set-cookie", "a=1"), ("set-cookie", "b=2"), ("x-multi", "1"), ("x-multi", "2"), ("vary", "accept"), ("vary", "accept-encoding")], gz.clone())
    }));
    for mode in [ServeMode::Forward, ServeMode::Shadow, ServeMode::Serve] {
        let srv = serve(mode, &up, &up);
        let r = raw_all(srv.addr, &json_post_wire("Accept-Encoding: gzip\r\n", &request(RUNE, "an error", spec())));
        let (head, body) = r.split_once("\r\n\r\n").unwrap();
        let head = head.to_ascii_lowercase();
        assert!(head.contains("content-encoding: gzip"), "{mode:?}: Content-Encoding is end-to-end: {head}");
        for want in ["set-cookie: a=1", "set-cookie: b=2", "x-multi: 1", "x-multi: 2", "vary: accept\r", "vary: accept-encoding"] {
            assert!(head.contains(want), "{mode:?}: {want:?} missing from {head}");
        }
        assert_eq!(head.matches("set-cookie").count(), 2);
        assert!(head.contains(&format!("content-length: {}", payload.len())));
        // the bytes are the upstream's, still encoded (compare as bytes: they are not UTF-8)
        let mut s = std::net::TcpStream::connect(srv.addr).unwrap();
        s.write_all(&json_post_wire("Accept-Encoding: gzip\r\n", &request(RUNE, "an error", spec()))).unwrap();
        let mut raw = vec![];
        s.read_to_end(&mut raw).unwrap();
        assert!(raw.ends_with(&payload), "{mode:?}: the gzip bytes were altered");
        let _ = body;
    }
    // a caller's Accept-Encoding goes upstream; without one the proxy asks for identity (so it can learn)
    let seen = up.seen.lock().unwrap();
    assert!(seen.iter().any(|s| s.headers.contains(&("accept-encoding".into(), "gzip".into()))));
}

// #7 and #8

#[test]
fn end_to_end_request_headers_go_upstream_and_connection_nominated_ones_do_not() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let srv = serve(ServeMode::Forward, &up, &up);
    let extra = "Idempotency-Key: abc-123\r\nAccept: application/vnd.x+json\r\nAccept: text/plain\r\nX-Request-Id: req-9\r\nIf-None-Match: \"v1\"\r\nAuthorization: Bearer caller\r\nCookie: a=1\r\nCookie: b=2\r\nX-Secret: hide-me\r\nKeep-Alive: timeout=5\r\nTE: trailers\r\nProxy-Authorization: no\r\nConnection: close, X-Secret\r\n";
    let r = raw_all(srv.addr, &json_post_wire(extra, &request(RUNE, "an error", spec())));
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    let seen = up.seen.lock().unwrap()[0].clone();
    let h = |n: &str| -> Vec<String> { seen.headers.iter().filter(|(k, _)| k == n).map(|(_, v)| v.clone()).collect() };
    assert_eq!(h("idempotency-key"), ["abc-123"]);
    assert_eq!(h("x-request-id"), ["req-9"]);
    assert_eq!(h("if-none-match"), ["\"v1\""]);
    assert_eq!(h("authorization"), ["Bearer caller"]);
    assert_eq!(h("accept"), ["application/vnd.x+json, text/plain"], "repeated values are all kept");
    assert_eq!(h("cookie"), ["a=1; b=2"]);
    for gone in ["x-secret", "keep-alive", "te", "proxy-authorization", "expect"] {
        assert!(h(gone).is_empty(), "{gone} is connection-specific: {:?}", seen.headers);
    }
    assert_ne!(h("host"), ["x"], "Host is the upstream's");

    // an upstream's Connection-nominated headers stay behind
    let raw = raw_upstream(b"HTTP/1.1 200 OK\r\nConnection: close, X-Internal\r\nX-Internal: secret\r\nX-Public: ok\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}".to_vec());
    let url = format!("http://{}/v1/systemone", raw.addr);
    let srv = start(config(ServeMode::Forward, &url, &url)).unwrap();
    let r = raw_all(srv.addr, &json_post_wire("", &request(RUNE, "an error", spec())));
    let head = head_of(&r);
    assert!(head.contains("x-public: ok"), "{head}");
    assert!(!head.contains("x-internal"), "{head}");
}

// #9

#[test]
fn an_over_limit_upstream_response_fails_explicitly() {
    let up = Fake::start(Arc::new(|s: &Seen| {
        let v: Value = serde_json::from_slice(&s.body).unwrap();
        let n = if v["state"] == "big" { 5000 } else { 1000 };
        reply(200, &[("content-type", "application/octet-stream")], vec![b'z'; n])
    }));
    let dir = tmp("big");
    let mut c = config(ServeMode::Forward, &up.url(), &up.url());
    c.max_response = 1000;
    c.capture = Some(dir.join("cap.jsonl"));
    let srv = start(c).unwrap();
    let exact = post(srv.addr, &request(RUNE, "ok", spec()));
    assert_eq!((exact.status, exact.body.len()), (200, 1000), "a response at the limit is relayed whole");
    let big = post(srv.addr, &request(RUNE, "big", spec()));
    assert_eq!(big.status, 502, "never a truncated 200");
    assert_eq!(big.json()["error"]["type"], "upstream_response_too_large");
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert_eq!(srv.status()["response_too_large"], 1);
    let log = std::fs::read_to_string(dir.join("cap.jsonl")).unwrap();
    let e: Vec<Value> = log.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    // Capture lines are written by two helper threads after the responses go out, so their order is not the requests':
    // under load the first request's line can land second. Find the failed request's line by what it says.
    assert_eq!(e.len(), 2, "{e:?}");
    let failed: Vec<&Value> = e.iter().filter(|x| x["status"] == 502).collect();
    assert_eq!(failed.len(), 1, "exactly one failed line: {e:?}");
    assert!(failed[0]["error"].as_str().unwrap().contains("limit"), "{}", failed[0]);
    assert_eq!(failed[0]["response_too_large"], true);
    assert!(e.iter().any(|x| x["status"] == 200 && x.get("response_too_large").is_none()), "the exact-limit request logged as served: {e:?}");
    drop(srv);
    std::fs::remove_dir_all(dir).unwrap();
}

// #10

#[test]
fn an_audit_compares_the_prediction_that_was_served_at_the_fit_that_served_it() {
    let gate = Arc::new(AtomicBool::new(true));
    let g = gate.clone();
    let inner = oracle(true, Duration::ZERO);
    let up = Fake::start(Arc::new(move |s: &Seen| {
        // an audit carrying the hold header waits at the gate (as a slow lead would)
        if s.headers.iter().any(|(k, v)| k == "x-audit-gate" && v == "hold") {
            while !g.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        inner(s)
    }));
    let dir = tmp("audit");
    let mut c = config(ServeMode::Serve, &up.url(), &up.url());
    c.audit_rate = 1.0;
    c.capture = Some(dir.join("cap.jsonl"));
    let srv = start(c).unwrap();
    teach(&srv, RUNE, 200, 6, &spec);
    let audits = || -> Vec<Value> { std::fs::read_to_string(dir.join("cap.jsonl")).unwrap().lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).filter(|e| e["kind"] == "audit").collect() };
    let n0 = audits().len();
    let ag = agent();
    let hold = [("x-audit-gate", "hold")];

    // 1: no refit meanwhile: the served prediction is recorded, agrees, and counts toward demotion
    gate.store(false, Ordering::SeqCst);
    let out = post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, "alpha error error beta error", spec()), &hold);
    assert_eq!(out.h("x-understudy"), Some("local"));
    std::thread::sleep(Duration::from_millis(200));
    gate.store(true, Ordering::SeqCst);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    let a = audits();
    let q = &a[n0]["questions"][0];
    assert_eq!(q["served"]["label"], "Héal ✨", "{}", a[n0]);
    assert_eq!(q["served"]["audit_counted"], true);
    assert_eq!(q["agree"], true);

    // 2: the learner refits while the audit is outstanding (more examples arrive through forwarded requests): the
    // audit still judges what was served, and says that the fit it judged is gone
    let v0 = ns_list(&srv)[0]["fit_version"].as_u64().unwrap();
    gate.store(false, Ordering::SeqCst);
    let out = post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, "alpha error error beta error", spec()), &hold);
    assert_eq!(out.h("x-understudy"), Some("local"));
    let learned0 = srv.status()["learned"].as_u64().unwrap();
    let mut r = Xoshiro::new(77);
    for _ in 0..60 {
        let error = r.uniform() < 0.5;
        let st = state_text(&mut r, error);
        let mut q = spec().as_object().unwrap().clone();
        q.insert("other".into(), json!({"type": "mystery"})); // an opaque sibling: forwarded, and still learned from
        assert_eq!(post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, &st, Value::Object(q)), &[]).h("x-understudy"), Some("lead"));
    }
    let t = Instant::now();
    while (srv.status()["learned"].as_u64().unwrap() < learned0 + 60 || ns_list(&srv)[0]["pending"] != 0) && t.elapsed() < Duration::from_secs(30) {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(ns_list(&srv)[0]["fit_version"].as_u64().unwrap() > v0, "a refit happened");
    gate.store(true, Ordering::SeqCst);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    let a = audits();
    let q = &a[n0 + 1]["questions"][0];
    assert_eq!(q["served"]["label"], "Héal ✨", "{}", a[n0 + 1]);
    assert_eq!(q["served"]["fit_version"], v0);
    assert!(q["served"]["audit_counted"].as_str().unwrap().starts_with("stale"), "{q}");
    assert_eq!(q["agree"], true);
    drop(srv);
    std::fs::remove_dir_all(dir).unwrap();
}

// #11

#[test]
fn a_full_post_queue_drops_and_counts_and_never_runs_work_on_the_connection() {
    // the capture log is a pipe nobody reads: the helpers block in their first writes
    let dir = tmp("fifo");
    let fifo = dir.join("cap.fifo");
    assert!(std::process::Command::new("mkfifo").arg(&fifo).status().unwrap().success());
    let keep = std::fs::OpenOptions::new().read(true).write(true).open(&fifo).unwrap();
    let up = Fake::start(oracle(true, Duration::ZERO));
    let mut c = config(ServeMode::Forward, &up.url(), &up.url());
    c.capture = Some(fifo.clone());
    c.capture_bodies = true;
    c.post_queue = 2;
    let srv = start(c).unwrap();
    let filler = "alpha ".repeat(20_000);
    let ag = agent();
    let t = Instant::now();
    for i in 0..30 {
        let out = post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, &format!("{filler} {i}"), spec()), &[]);
        assert_eq!(out.status, 200, "request {i}");
    }
    assert!(t.elapsed() < Duration::from_secs(10), "{:?}: responses wait for no post-response work", t.elapsed());
    let dropped = srv.status()["post_dropped"].as_u64().unwrap();
    assert!(dropped > 0, "{}", srv.status());
    // let the helpers finish so the server can stop; everything it wrote is read up to an end marker sent after it
    let drain = std::thread::spawn(move || {
        let mut k = keep;
        let (mut b, mut got) = (vec![0u8; 1 << 16], vec![]);
        while !got.ends_with(b"#END\n") {
            let n = k.read(&mut b).unwrap();
            got.extend_from_slice(&b[..n]);
        }
        got
    });
    drop(srv);
    let mut w = std::fs::OpenOptions::new().write(true).open(&fifo).unwrap();
    w.write_all(b"#END\n").unwrap();
    let got = drain.join().unwrap();
    // #55: the log says how many requests have no line, and every other request has one
    let lines: Vec<Value> = String::from_utf8(got).unwrap().lines().filter(|l| l.starts_with('{')).map(|l| serde_json::from_str(l).unwrap()).collect();
    let noted: u64 = lines.iter().filter(|l| l["kind"] == "dropped").map(|l| l["requests"].as_u64().unwrap()).sum();
    let logged = lines.iter().filter(|l| l["kind"] == "request").count() as u64;
    assert_eq!((noted, logged), (dropped, 30 - dropped));
    std::fs::remove_dir_all(dir).unwrap();
}

// #12

#[test]
fn no_length_on_204_and_the_upstreams_on_304_and_probabilities_sum_to_one() {
    let up = Fake::start(Arc::new(|s: &Seen| {
        let v: Value = serde_json::from_slice(&s.body).unwrap();
        match v["state"].as_str().unwrap() {
            "204" => reply(204, &[], vec![]),
            _ => reply(304, &[("etag", "\"v7\""), ("content-length", "1234")], vec![]),
        }
    }));
    let srv = serve(ServeMode::Forward, &up, &up);
    let r = raw_all(srv.addr, &json_post_wire("", &request(RUNE, "204", spec())));
    assert!(r.starts_with("HTTP/1.1 204"), "{r}");
    assert!(!head_of(&r).contains("content-length"), "{r}");
    assert!(r.ends_with("\r\n\r\n"));
    let r = raw_all(srv.addr, &json_post_wire("", &request(RUNE, "304", spec())));
    assert!(r.starts_with("HTTP/1.1 304"), "{r}");
    assert!(head_of(&r).contains("content-length: 1234"), "the 304 keeps the representation's length: {r}");
    assert!(r.ends_with("\r\n\r\n"), "and carries no body");
    assert!(head_of(&r).contains("etag: \"v7\""));
    // the proxy's own locally-made 204/304 don't exist; its 4xx replies keep an exact length
    let r = raw_all(srv.addr, b"GET /nope HTTP/1.1\r\nConnection: close\r\n\r\n");
    assert!(head_of(&r).contains("content-length: "));

    use understudy::question::Question;
    let q = Question::from_wire(&choice("Which?", &[("a", "x"), ("b", "y"), ("c", "z")]), None).unwrap();
    let units = |v: &Value| -> Vec<i64> { v["probabilities"].as_object().unwrap().values().map(|x| (x.as_f64().unwrap() * 1e4).round() as i64).collect() };
    let (v, best) = q.answer_object_normalized(&[0.90004, 0.04998, 0.04998]);
    assert_eq!((best, units(&v)), (0, vec![9000, 500, 500]), "{v}");
    assert_eq!(v["confidence"].as_f64().unwrap(), 0.9);
    // rounding that would sum to 1.0001 or 0.9999 is apportioned instead
    for p in [[0.33335, 0.33335, 0.3333], [0.45005, 0.45005, 0.0999], [1.0 / 3.0; 3], [0.0001, 0.0001, 0.9998]] {
        let (v, best) = q.answer_object_normalized(&p);
        let u = units(&v);
        assert_eq!(u.iter().sum::<i64>(), 10_000, "{p:?} -> {v}");
        let name = v["choice"].as_str().unwrap();
        assert_eq!(v["confidence"], v["probabilities"][name], "confidence matches the chosen class: {v}");
        assert_eq!(q.options[best], name);
    }
    // many small classes lose no mass
    let crit: Vec<(String, String)> = (0..30).map(|i| (format!("k{i:02}"), "d".to_string())).collect();
    let crit: Vec<(&str, &str)> = crit.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let big = Question::from_wire(&choice("Which?", &crit), None).unwrap();
    let (v, _) = big.answer_object_normalized(&[1.0 / 30.0; 30]);
    assert_eq!(units(&v).iter().sum::<i64>(), 10_000);
}

#[test]
fn shutdown_waits_for_the_outstanding_race_audit() {
    let delay = Arc::new(AtomicU64::new(0));
    let (_up, srv, log) = graduated_race(&delay, 64);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    delay.store(500, Ordering::Relaxed);
    let out = post(srv.addr, &request(RUNE, "alpha error error beta error", spec()));
    assert_eq!(out.h("x-understudy"), Some("local"));
    // stop at once, with the lead's answer still on its way
    srv.stop();
    let lines = capture_lines(&log);
    let req = lines.iter().rev().find(|l| l["kind"] == "request" && l["routed"] == "local").expect("the local request line");
    assert!(lines.iter().any(|l| l["kind"] == "audit" && l["race_id"] == req["race_id"]), "the late audit was lost at shutdown");
}

#[test]
fn wait_idle_and_shutdown_wait_for_an_outstanding_serve_audit() {
    let delay = Arc::new(AtomicU64::new(0));
    let up = Fake::start(slowable(&delay));
    let dir = tmp("serve-audit");
    let mut c = config(ServeMode::Serve, &up.url(), &up.url());
    c.audit_rate = 1.0;
    c.capture = Some(dir.join("cap.jsonl"));
    let srv = start(c).unwrap();
    teach(&srv, RUNE, 220, 3, &spec);
    assert_eq!(learners(&srv, "rune", RUNE)[0].1, "graduated");
    let audits = |log: &std::path::Path| capture_lines(log).iter().filter(|l| l["kind"] == "audit").count();
    // wait_idle: the audit's lead answer is learned before it returns
    delay.store(300, Ordering::Relaxed);
    let n0 = audits(&dir.join("cap.jsonl"));
    assert_eq!(post(srv.addr, &request(RUNE, "alpha error error beta error", spec())).h("x-understudy"), Some("local"));
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert_eq!(audits(&dir.join("cap.jsonl")), n0 + 1, "wait_idle returned before the audit was recorded");
    // shutdown: stop at once, with the audit's lead answer still on its way
    assert_eq!(post(srv.addr, &request(RUNE, "alpha error error beta error", spec())).h("x-understudy"), Some("local"));
    srv.stop();
    assert_eq!(audits(&dir.join("cap.jsonl")), n0 + 2, "the outstanding audit was lost at shutdown");
    std::fs::remove_dir_all(dir).unwrap();
}

// ---- a chat route: callers speak System One, the upstream speaks chat -----------------------------------------------

/// A fake chat endpoint: the oracle lead as an OpenAI-compatible completion. The state is read back out of the prompt.
fn chat_oracle() -> Handler {
    Arc::new(|s: &Seen| {
        let v: Value = serde_json::from_slice(&s.body).unwrap();
        let user = v["messages"][1]["content"].as_str().unwrap();
        let err = user.split("State:\n").nth(1).unwrap_or("").contains("error");
        let schema = &v["response_format"]["json_schema"]["schema"]["properties"]["answer"];
        let content = if let Some(opts) = schema["enum"].as_array() {
            let mut keys: Vec<&str> = opts.iter().map(|o| o.as_str().unwrap()).collect();
            keys.sort();
            json!({"answer": if err { keys[0] } else { keys[keys.len() - 1] }})
        } else {
            json!({"answer": err})
        };
        let body = json!({"model": v["model"], "choices": [{"message": {"content": content.to_string()}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 30, "completion_tokens": 4}});
        reply(200, &[("content-type", "application/json")], serde_json::to_vec(&body).unwrap())
    })
}

fn chat_server(mode: ServeMode, up: &Fake) -> Server {
    let mut c = config(mode, "http://127.0.0.1:9/unused", "http://127.0.0.1:9/unused");
    let spec = understudy::chat::ChatSpec::new(&format!("http://{}/v1", up.addr));
    c.routes = vec![Route { name: "chat".into(), pattern: "chatm-*".into(), url: spec.url.clone(), bearer: Some("chat-key".into()), chat: Some(spec), clef: None, decisions: false, tenant: None }];
    start(c).unwrap()
}

#[test]
fn a_chat_route_answers_in_system_one_and_learns_and_serves_locally() {
    let up = Fake::start(chat_oracle());
    let srv = chat_server(ServeMode::Serve, &up);
    let questions = || json!({"decision": choice("Which way?", &[("A", "heal"), ("B", "tune")]), "urgent": {"type": "noul", "instructions": "Urgent?", "criteria": {"true": "yes", "false": "no"}}});
    let first = post(srv.addr, &request("chatm-1", "an error happened", questions()));
    assert_eq!((first.status, first.h("x-understudy")), (200, Some("lead")));
    let v = first.json();
    assert_eq!(v["model"], "chatm-1");
    assert_eq!(v["answers"]["decision"]["choice"], "A");
    assert_eq!(v["answers"]["decision"]["probabilities"], json!({"A": 0.9, "B": 0.1}));
    assert_eq!(v["answers"]["urgent"]["noul"], 0.9);
    assert_eq!(v["understudy"]["probabilities"]["decision"], "fixed");
    // one chat call per question, the key as the route's bearer
    assert_eq!(up.calls(), 2);
    for s in up.seen.lock().unwrap().iter() {
        assert_eq!(s.path, "/v1/chat/completions");
        assert!(s.headers.iter().any(|(k, v)| k == "authorization" && v == "Bearer chat-key"));
    }
    // it learns from chat answers like from any lead's, then answers locally
    teach(&srv, "chatm-1", 220, 5, &questions);
    let l = learners(&srv, "chat", "chatm-1");
    assert_eq!(l.len(), 2, "{l:?}");
    assert!(l.iter().all(|x| x.1 == "graduated"), "{l:?}");
    let calls = up.calls();
    let st = state_text(&mut Xoshiro::new(99), true);
    let out = post(srv.addr, &request("chatm-1", &st, questions()));
    assert_eq!(out.h("x-understudy"), Some("local"));
    assert_eq!(out.json()["answers"]["decision"]["choice"], "A");
    assert_eq!(up.calls(), calls);
}

#[test]
fn a_chat_route_passes_chat_errors_through_and_rejects_non_decisions() {
    let up = Fake::start(Arc::new(|_| reply(429, &[("content-type", "application/json"), ("retry-after", "3")], "{\"error\":{\"message\":\"rate limited\"}}")));
    let srv = chat_server(ServeMode::Forward, &up);
    let out = post(srv.addr, &request("chatm-1", "x", spec()));
    assert_eq!(out.status, 429);
    assert_eq!(out.body, b"{\"error\":{\"message\":\"rate limited\"}}");
    assert_eq!(out.h("retry-after"), Some("3"));
    // a reply that is not an answer is a 502, not a made-up answer
    let up = Fake::start(Arc::new(|_| reply(200, &[("content-type", "application/json")], "{\"choices\":[{\"message\":{\"content\":\"hmm, hard to say\"}}]}")));
    let srv = chat_server(ServeMode::Forward, &up);
    let out = post(srv.addr, &request("chatm-1", "x", spec()));
    assert_eq!(out.status, 502);
    assert!(String::from_utf8_lossy(&out.body).contains("unusable"));
    // a body that is not a decision request
    let out = post(srv.addr, b"{\"model\":\"chatm-1\"}");
    assert_eq!(out.status, 400);
}

#[test]
fn a_chat_route_answers_the_other_questions_when_one_answer_is_unusable() {
    // "Broken?" gets a reply that is not an answer; the other questions get the oracle's
    let oracle = chat_oracle();
    let up = Fake::start(Arc::new(move |s: &Seen| {
        let v: Value = serde_json::from_slice(&s.body).unwrap();
        if v["messages"][1]["content"].as_str().unwrap().contains("Broken?") {
            let body = json!({"choices": [{"message": {"content": "hmm, hard to say"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 30, "completion_tokens": 4}});
            return reply(200, &[("content-type", "application/json")], serde_json::to_vec(&body).unwrap());
        }
        oracle(s)
    }));
    let srv = chat_server(ServeMode::Shadow, &up);
    let noul = |i: &str| json!({"type": "noul", "instructions": i, "criteria": {"true": "yes", "false": "no"}});
    let questions = json!({"decision": choice("Which way?", &[("A", "heal"), ("B", "tune")]), "urgent": noul("Urgent?"), "broken": noul("Broken?")});
    let out = post(srv.addr, &request("chatm-1", "an error happened", questions));
    assert_eq!((out.status, out.h("x-understudy")), (200, Some("lead")), "{}", String::from_utf8_lossy(&out.body));
    let v = out.json();
    assert_eq!(v["answers"]["decision"]["choice"], "A");
    assert_eq!(v["answers"]["urgent"]["noul"], 0.9);
    assert!(v["answers"].get("broken").is_none(), "{v}");
    assert_eq!(v["errors"]["broken"]["type"], "bad_gateway");
    assert_eq!(v["errors"]["broken"]["status"], 502);
    assert!(v["errors"]["broken"]["message"].as_str().unwrap().contains("unusable"));
    assert_eq!(v["errors"].as_object().unwrap().len(), 1);
    assert_eq!(up.calls(), 3);
    // the answered questions are learned; the failed one gets no learner (#56)
    assert!(srv.wait_idle(Duration::from_secs(10)));
    let ex: Vec<usize> = learners(&srv, "chat", "chatm-1").iter().map(|l| l.2).collect();
    assert_eq!(ex, [1, 1]);
}

#[test]
fn a_chat_route_follows_the_serve_response_limit_not_the_spec_default() {
    // 17 MiB is over the chat spec's own 16 MiB default but under the configured 32 MiB
    const BIG: usize = 17 << 20;
    let serve_with = |up: &Fake| {
        let mut c = config(ServeMode::Forward, "http://127.0.0.1:9/unused", "http://127.0.0.1:9/unused");
        c.max_response = 32 << 20;
        let spec = understudy::chat::ChatSpec::new(&format!("http://{}/v1", up.addr));
        c.routes = vec![Route { name: "chat".into(), pattern: "chatm-*".into(), url: spec.url.clone(), bearer: None, chat: Some(spec), clef: None, decisions: false, tenant: None }];
        start(c).unwrap()
    };
    let one = || json!({"urgent": {"type": "noul", "instructions": "Urgent?", "criteria": {"true": "yes", "false": "no"}}});
    // a valid completion whose content carries 17 MiB of text after the answer's JSON
    let up = Fake::start(Arc::new(|_| {
        let body = json!({"model": "m", "choices": [{"message": {"content": "{\"answer\": true}", "padding": "p".repeat(BIG)}, "finish_reason": "stop"}], "usage": {}});
        reply(200, &[("content-type", "application/json")], serde_json::to_vec(&body).unwrap())
    }));
    let srv = serve_with(&up);
    let out = post(srv.addr, &request("chatm-1", "x", one()));
    assert_eq!(out.status, 200, "{}", String::from_utf8_lossy(&out.body[..out.body.len().min(300)]));
    assert_eq!(out.json()["answers"]["urgent"]["noul"], 0.9);
    // a 17 MiB 429 body passes through byte-exact
    let big: Vec<u8> = (0..BIG).map(|i| b'a' + (i % 26) as u8).collect();
    let b2 = big.clone();
    let up = Fake::start(Arc::new(move |_| reply(429, &[("content-type", "text/plain")], b2.clone())));
    let srv = serve_with(&up);
    let out = post(srv.addr, &request("chatm-1", "x", one()));
    assert_eq!(out.status, 429);
    assert!(out.body == big, "17 MiB error body not preserved ({} bytes)", out.body.len());
    // an error body over 1 MiB and under the limit is preserved byte-exact too
    let mid: Vec<u8> = (0..(3 << 20)).map(|i| b'A' + (i % 26) as u8).collect();
    let m2 = mid.clone();
    let up = Fake::start(Arc::new(move |_| reply(500, &[("content-type", "text/plain")], m2.clone())));
    let srv = serve_with(&up);
    let out = post(srv.addr, &request("chatm-1", "x", one()));
    assert_eq!(out.status, 500);
    assert!(out.body == mid, "3 MiB error body not preserved ({} bytes)", out.body.len());
}

// ---- defaults, --lead-url and pass-through -----------------------------------------------------------------------

#[derive(Parser)]
struct Wrap {
    #[command(flatten)]
    a: ServeArgs,
}

#[test]
fn snapshots_are_on_by_default_and_no_snapshots_turns_them_off() {
    let c = Wrap::parse_from(["x", "--lead-url", "http://l.example/v1/systemone"]).a.config_with(&Config::default(), 0.1, factory()).unwrap();
    assert_eq!(c.snapshot_dir.as_deref(), Some(std::path::Path::new("understudy-snapshots")));
    let c = Wrap::parse_from(["x", "--lead-url", "http://l.example/v1/systemone", "--no-snapshots"]).a.config_with(&Config::default(), 0.1, factory()).unwrap();
    assert!(c.snapshot_dir.is_none());
    let c = Wrap::parse_from(["x", "--lead-url", "http://l.example/v1/systemone", "--snapshot-dir", "elsewhere"]).a.config_with(&Config::default(), 0.1, factory()).unwrap();
    assert_eq!(c.snapshot_dir.as_deref(), Some(std::path::Path::new("elsewhere")));
}

#[test]
fn a_restart_in_serve_mode_keeps_what_shadow_mode_learned() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let dir = tmp("shadow-then-serve");
    let mut c = keyed(config(ServeMode::Shadow, &up.url(), &up.url()));
    c.snapshot_dir = Some(dir.join("s"));
    let srv = start(c).unwrap();
    teach(&srv, RUNE, 200, 4, &spec);
    assert_eq!(learners(&srv, "rune", RUNE)[0].1, "graduated");
    srv.stop();
    let mut c = keyed(config(ServeMode::Serve, &up.url(), &up.url()));
    c.snapshot_dir = Some(dir.join("s"));
    let srv = start(c).unwrap();
    // the namespace is restored from the snapshot at startup
    assert!(srv.wait_idle(Duration::from_secs(10)));
    let calls = up.calls();
    let out = post(srv.addr, &request(RUNE, "alpha error error beta error", spec()));
    assert_eq!(out.h("x-understudy"), Some("local"), "the restarted server answers from the snapshot");
    assert_eq!(up.calls(), calls, "no lead call was needed");
    drop(srv);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn lead_url_is_a_catch_all_for_any_model_and_passes_the_callers_authorization() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let w = Wrap::parse_from(["x", "--lead-url", &up.url(), "--no-snapshots", "--no-capture"]);
    let mut c = w.a.config_with(&Config::default(), 0.0, factory()).unwrap();
    c.bind = "127.0.0.1:0".into();
    let srv = start(c).unwrap();
    let out = post_with(&agent(), srv.addr, "/v1/systemone", &request("some-model-nobody-configured", "s", spec()), &[("authorization", "Bearer caller-key")]);
    assert_eq!((out.status, out.h("x-understudy")), (200, Some("lead")));
    let seen = up.seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 1);
    let auth = seen[0].headers.iter().find(|(k, _)| k == "authorization").map(|(_, v)| v.as_str());
    assert_eq!(auth, Some("Bearer caller-key"));
    // a configured route key replaces it
    unsafe { std::env::set_var("UNDERSTUDY_TEST_LEAD_KEY", "route-key") };
    let w = Wrap::parse_from(["x", "--lead-url", &up.url(), "--route-key-env", "lead=UNDERSTUDY_TEST_LEAD_KEY"]);
    let c = w.a.config_with(&Config::default(), 0.0, factory()).unwrap();
    assert_eq!(c.routes[0].bearer.as_deref(), Some("route-key"));
    // presets from the config file are tried first
    let cfg = Config::parse("[leads.rune]\nurl = \"http://r.example/v1/systemone\"\nmodel = \"m\"\n").unwrap();
    let c = Wrap::parse_from(["x", "--lead-url", &up.url()]).a.config_with(&cfg, 0.0, factory()).unwrap();
    assert_eq!(c.routes.iter().map(|r| r.pattern.as_str()).collect::<Vec<_>>(), vec!["m", "*"]);
}

/// An upstream that answers any request with a chunked event stream: one event at once, one 600 ms later. It records
/// each request's method, target, headers and body.
fn sse_upstream() -> (SocketAddr, Arc<Mutex<Vec<(String, String, Vec<(String, String)>, Vec<u8>)>>>) {
    use std::io::Write;
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let seen = Arc::new(Mutex::new(vec![]));
    let sn = seen.clone();
    std::thread::spawn(move || {
        for s in l.incoming() {
            let Ok(mut s) = s else { continue };
            let sn = sn.clone();
            std::thread::spawn(move || {
                let mut buf = vec![];
                let mut b = [0u8; 4096];
                let end = loop {
                    let n = s.read(&mut b).unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&b[..n]);
                    if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break i + 4;
                    }
                };
                let head = String::from_utf8_lossy(&buf[..end]).into_owned();
                let mut lines = head.lines();
                let mut first = lines.next().unwrap().split(' ');
                let (method, target) = (first.next().unwrap().to_string(), first.next().unwrap().to_string());
                let headers: Vec<(String, String)> = lines.filter_map(|l| l.split_once(':')).map(|(k, v)| (k.to_ascii_lowercase(), v.trim().to_string())).collect();
                let want: usize = headers.iter().find(|(k, _)| k == "content-length").map(|(_, v)| v.parse().unwrap()).unwrap_or(0);
                while buf.len() < end + want {
                    let n = s.read(&mut b).unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&b[..n]);
                }
                sn.lock().unwrap().push((method, target, headers, buf[end..end + want].to_vec()));
                let _ = s.write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nx-upstream: yes\r\n\r\n");
                let _ = s.write_all(b"d\r\ndata: first\n\n\r\n");
                let _ = s.flush();
                std::thread::sleep(Duration::from_millis(600));
                let _ = s.write_all(b"e\r\ndata: second\n\n\r\n0\r\n\r\n");
                let _ = s.flush();
            });
        }
    });
    (addr, seen)
}

#[test]
fn an_unknown_path_is_a_404_and_nothing_is_forwarded() {
    let (up, seen) = sse_upstream();
    let w = Wrap::parse_from(["x", "--lead-url", &format!("http://{up}/v1/systemone"), "--no-snapshots", "--no-capture"]);
    let mut c = w.a.config_with(&Config::default(), 0.0, factory()).unwrap();
    c.bind = "127.0.0.1:0".into();
    let srv = start(c).unwrap();
    for wire in ["GET /v1/models HTTP/1.1\r\nhost: t\r\nauthorization: Bearer caller-key\r\nconnection: close\r\n\r\n", "GET @127.0.0.1:1/leak HTTP/1.1\r\nhost: t\r\nconnection: close\r\n\r\n", "POST /v1/chat/completions HTTP/1.1\r\nhost: t\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"] {
        let r = raw_all(srv.addr, wire.as_bytes());
        let h = head_of(&r);
        assert!(h.starts_with("http/1.1 404") || h.starts_with("http/1.1 400"), "{r}");
        if h.starts_with("http/1.1 404") {
            assert!(r.contains("Understudy handles only /v1/systemone and /v1/decisions; this path is not forwarded"), "{r}");
        }
    }
    assert!(srv.wait_idle(Duration::from_secs(5)));
    assert!(seen.lock().unwrap().is_empty(), "nothing was forwarded");
}

#[test]
fn a_zstd_compressed_request_is_routed_and_learned_and_goes_upstream_as_sent() {
    // the upstream reads no body (a real one would decompress it): it answers a fixed choice
    let up = Fake::start(Arc::new(|_: &Seen| reply(200, &[("content-type", "application/json")], r#"{"model":"m","answers":{"decision":{"type":"choice","choice":"Tune up","confidence":0.9,"probabilities":{"Héal ✨":0.1,"Tune up":0.9}}},"usage":{}}"#.as_bytes().to_vec())));
    let srv = serve(ServeMode::Shadow, &up, &up);
    let plain = request(RUNE, &"alpha error ".repeat(200), spec());
    let packed = ruzstd::encoding::compress_to_vec(&plain[..], ruzstd::encoding::CompressionLevel::Fastest);
    let out = post_with(&agent(), srv.addr, "/v1/systemone", &packed, &[("content-encoding", "zstd")]);
    assert_eq!((out.status, out.h("x-understudy")), (200, Some("lead")));
    let seen = up.seen.lock().unwrap().clone();
    assert_eq!(seen[0].body, packed, "the upstream gets the compressed bytes");
    assert_eq!(seen[0].headers.iter().find(|(k, _)| k == "content-encoding").map(|(_, v)| v.as_str()), Some("zstd"));
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert_eq!(learners(&srv, "rune", RUNE).len(), 1, "it was read and learned from");
    let bad = post_with(&agent(), srv.addr, "/v1/systemone", b"not zstd", &[("content-encoding", "zstd")]);
    assert_eq!(bad.status, 400);
    let other = post_with(&agent(), srv.addr, "/v1/systemone", &plain, &[("content-encoding", "br")]);
    assert_eq!(other.status, 400);
}

#[test]
fn a_zstd_frame_may_not_declare_a_window_over_the_body_budget() {
    let up = Fake::start(Arc::new(|_: &Seen| reply(200, &[("content-type", "application/json")], r#"{"model":"m","answers":{"decision":{"type":"choice","choice":"Tune up","confidence":0.9,"probabilities":{"Héal ✨":0.1,"Tune up":0.9}}},"usage":{}}"#.as_bytes().to_vec())));
    let mut c = config(ServeMode::Shadow, &up.url(), &up.url());
    c.max_body = 1 << 20;
    let srv = start(c).unwrap();
    // magic, descriptor (no checksum, no size, multi-segment), window descriptor 0x88 = 2^(10+17) = 128 MiB, one last RLE block
    let frame = [0x28u8, 0xB5, 0x2F, 0xFD, 0x00, 0x88, 0x0B, 0x00, 0x00, b'x'];
    let out = post_with(&agent(), srv.addr, "/v1/systemone", &frame, &[("content-encoding", "zstd")]);
    assert_eq!(out.status, 400, "{}", String::from_utf8_lossy(&out.body));
    assert!(String::from_utf8_lossy(&out.body).contains("unreadable"), "{}", String::from_utf8_lossy(&out.body));
    assert_eq!(up.calls(), 0);
    // an ordinary compressed request still works under the same small budget
    let plain = request(RUNE, &"alpha error ".repeat(200), spec());
    let packed = ruzstd::encoding::compress_to_vec(&plain[..], ruzstd::encoding::CompressionLevel::Fastest);
    let ok = post_with(&agent(), srv.addr, "/v1/systemone", &packed, &[("content-encoding", "zstd")]);
    assert_eq!(ok.status, 200);
}

/// Parse the default flags (plus `extra`) into a config whose catch-all lead is `up`, and start it.
fn serve_from_flags(up: &Fake, extra: &[&str]) -> Server {
    #[derive(Parser)]
    struct W {
        #[command(flatten)]
        a: ServeArgs,
    }
    let url = up.url();
    let mut argv = vec!["x", "--lead-url", url.as_str(), "--bind", "127.0.0.1:0", "--no-snapshots"];
    argv.extend_from_slice(extra);
    let w = W::parse_from(argv);
    let mut c = w.a.config_with(&Config::default(), 0.0, factory()).unwrap();
    c.timeout = Duration::from_secs(10);
    start(c).unwrap()
}

#[test]
fn default_mode_forwards_until_graduation_then_answers_locally() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let srv = serve_from_flags(&up, &[]);
    let questions = || spec();
    // a fresh start answers nothing locally: the first N requests of one question all reach the lead
    let n = 10;
    let ag = agent();
    let mut r = Xoshiro::new(5);
    for _ in 0..n {
        let st = state_text(&mut r, true);
        let out = post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, &st, questions()), &[]);
        assert_eq!(out.h("x-understudy"), Some("lead"));
    }
    assert_eq!(up.calls(), n);
    // enough examples graduate the question without a restart, and later requests are local
    teach(&srv, RUNE, 220, 3, &questions);
    assert_eq!(learners(&srv, "lead", RUNE)[0].1, "graduated");
    let mut r = Xoshiro::new(77);
    let local = (0..50)
        .filter(|_| {
            let st = state_text(&mut r, false);
            post(srv.addr, &request(RUNE, &st, questions())).h("x-understudy") == Some("local")
        })
        .count();
    assert!(local >= 40, "a graduated question is answered locally by default: {local}/50");
}

#[test]
fn shadow_mode_never_answers_locally() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let srv = serve_from_flags(&up, &["--mode", "shadow"]);
    let questions = || spec();
    teach(&srv, RUNE, 220, 3, &questions);
    assert_eq!(learners(&srv, "lead", RUNE)[0].1, "graduated");
    let mut r = Xoshiro::new(77);
    for _ in 0..50 {
        let st = state_text(&mut r, false);
        assert_eq!(post(srv.addr, &request(RUNE, &st, questions())).h("x-understudy"), Some("lead"));
    }
}

// ---- encoded upstream responses (#19) ----------------------------------------------------------------------------

/// The oracle, gzip-encoded (one stored deflate block) whenever the request accepts gzip, as most HTTP servers do.
fn gzip_oracle() -> Handler {
    let inner = oracle(true, Duration::ZERO);
    Arc::new(move |s: &Seen| {
        let mut r = inner(s);
        let accepts = s.headers.iter().any(|(k, v)| k == "accept-encoding" && v.contains("gzip"));
        if accepts {
            r.body = gzip(&r.body);
            r.headers.push(("content-encoding".into(), "gzip".into()));
        }
        r
    })
}

#[test]
fn a_gzip_response_is_relayed_as_it_came_and_learned_from() {
    let up = Fake::start(gzip_oracle());
    let dir = tmp("gzip");
    let mut c = config(ServeMode::Serve, &up.url(), &up.url());
    c.capture = Some(dir.join("capture.jsonl"));
    let srv = start(c).unwrap();
    let ag = agent();
    let mut r = Xoshiro::new(4);
    for i in 0..200 {
        let error = r.uniform() < 0.35;
        let st = state_text(&mut r, error);
        let out = post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, &st, spec()), &[("accept-encoding", "gzip, deflate")]);
        assert_eq!(out.status, 200);
        if out.h("x-understudy") == Some("lead") {
            assert_eq!(out.h("content-encoding"), Some("gzip"), "the caller gets the lead's encoded bytes");
        }
        if i % 20 == 19 {
            assert!(srv.wait_idle(Duration::from_secs(30)));
        }
    }
    assert!(srv.wait_idle(Duration::from_secs(30)));
    let st = srv.status();
    assert_eq!(st["learned"], st["lead"], "every gzip answer was learned from: {st}");
    assert_eq!(learners(&srv, "rune", RUNE)[0].1, "graduated");
    assert!(st["local"].as_u64().unwrap() > 50, "and the graduated question answers locally: {st}");
    let first = capture_lines(&dir.join("capture.jsonl")).into_iter().next().unwrap();
    assert_eq!(first["learning"], "learned");
    assert_eq!(first["usage"]["input_tokens"], 100, "usage is read from the decoded copy");
    drop(srv);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_response_in_an_unreadable_coding_is_relayed_and_logged_as_not_learned() {
    let up = Fake::start(Arc::new(|_: &Seen| reply(200, &[("content-type", "application/json"), ("content-encoding", "br")], b"\x0b\x02\x80{}\x03".to_vec())));
    let dir = tmp("brotli");
    let mut c = config(ServeMode::Shadow, &up.url(), &up.url());
    c.capture = Some(dir.join("capture.jsonl"));
    let srv = start(c).unwrap();
    let out = post_with(&agent(), srv.addr, "/v1/systemone", &request(RUNE, "an error", spec()), &[("accept-encoding", "br")]);
    assert_eq!((out.status, out.h("content-encoding")), (200, Some("br")));
    assert!(srv.wait_idle(Duration::from_secs(10)));
    let line = capture_lines(&dir.join("capture.jsonl")).into_iter().next().unwrap();
    assert!(line["learning"].as_str().unwrap().contains("\"br\" can't be read"), "{line}");
    drop(srv);
    std::fs::remove_dir_all(dir).unwrap();
}

// ---- restart during a lead outage (#15) ----------------------------------------------------------------------------

#[test]
fn a_restart_during_a_lead_outage_answers_graduated_questions_from_the_snapshot() {
    let healthy = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let (h, inner) = (healthy.clone(), oracle(true, Duration::ZERO));
    let up = Fake::start(Arc::new(move |s: &Seen| {
        if h.load(Ordering::SeqCst) { inner(s) } else { reply(503, &[("content-type", "application/json"), ("retry-after", "5")], br#"{"error":"down"}"#.to_vec()) }
    }));
    let dir = tmp("outage");
    // routes with their own lead key: callers hold no lead credentials, so none need checking
    let mut c = keyed(config(ServeMode::Shadow, &up.url(), &up.url()));
    c.snapshot_dir = Some(dir.join("s"));
    let srv = start(c).unwrap();
    teach(&srv, RUNE, 200, 4, &spec);
    assert_eq!(learners(&srv, "rune", RUNE)[0].1, "graduated");
    srv.stop();
    // the lead goes down, and the proxy restarts in serve mode before it has seen a single lead answer
    healthy.store(false, Ordering::SeqCst);
    let mut c = keyed(config(ServeMode::Serve, &up.url(), &up.url()));
    c.snapshot_dir = Some(dir.join("s"));
    let srv = start(c).unwrap();
    assert!(srv.wait_idle(Duration::from_secs(10)), "the snapshot loads at startup");
    assert_eq!(learners(&srv, "rune", RUNE)[0].1, "graduated");
    let calls = up.calls();
    let out = post(srv.addr, &request(RUNE, "alpha error error beta error", spec()));
    assert_eq!((out.status, out.h("x-understudy")), (200, Some("local")), "a graduated question is answered during the outage");
    assert_eq!(up.calls(), calls, "without a lead call");
    // what the learners don't know is still forwarded, and the outage passes through
    let other = json!({"other": choice("Which colour?", &[("red", "warm"), ("blue", "cool")])});
    let out = post(srv.addr, &request(RUNE, "alpha error error beta error", other));
    assert_eq!((out.status, out.h("x-understudy"), out.h("retry-after")), (503, Some("lead"), Some("5")));
    let out = post(srv.addr, &request("jev-2", "alpha error error beta error", spec()));
    assert_eq!((out.status, out.h("x-understudy")), (503, Some("lead")), "a model with no snapshot is forwarded");
    drop(srv);
    // a snapshot whose route now points elsewhere is not restored: it waits for that route's first answer, as before
    let other_up = Fake::start(oracle(true, Duration::ZERO));
    let mut c = keyed(config(ServeMode::Serve, &other_up.url(), &up.url()));
    c.snapshot_dir = Some(dir.join("s"));
    let srv = start(c).unwrap();
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert!(ns_list(&srv).is_empty(), "nothing restored for a changed upstream: {:?}", ns_list(&srv));
    drop(srv);
    std::fs::remove_dir_all(dir).unwrap();
}

// ---- private files (#37) ----------------------------------------------------------------------------------------

#[cfg(unix)]
#[test]
fn the_capture_log_and_snapshots_are_private_to_the_user() {
    use std::os::unix::fs::PermissionsExt;
    let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    let up = Fake::start(oracle(true, Duration::ZERO));
    let dir = tmp("private");
    // a capture log left world-readable by an older version is tightened too
    std::fs::write(dir.join("capture.jsonl"), b"").unwrap();
    std::fs::set_permissions(dir.join("capture.jsonl"), std::fs::Permissions::from_mode(0o644)).unwrap();
    let mut c = config(ServeMode::Shadow, &up.url(), &up.url());
    c.capture = Some(dir.join("capture.jsonl"));
    c.snapshot_dir = Some(dir.join("snaps"));
    let srv = start(c).unwrap();
    teach(&srv, RUNE, 60, 4, &spec);
    srv.stop();
    assert_eq!(mode(&dir.join("capture.jsonl")), 0o600);
    assert_eq!(mode(&dir.join("snaps")), 0o700);
    let mut files = 0;
    let mut walk = vec![dir.join("snaps")];
    while let Some(d) = walk.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                assert_eq!(mode(&p), 0o700, "{}", p.display());
                walk.push(p);
            } else {
                assert_eq!(mode(&p), 0o600, "{}", p.display());
                files += 1;
            }
        }
    }
    assert!(files >= 3, "snapshot.json, a fit, and encodings were written");
    std::fs::remove_dir_all(dir).unwrap();
}

// ---- listener key and caller checks (#33) -----------------------------------------------------------------------

/// A lead that accepts only `Authorization: Bearer good` and answers like the oracle.
fn checking_lead() -> Handler {
    let inner = oracle(true, Duration::ZERO);
    Arc::new(move |s: &Seen| {
        if s.headers.iter().any(|(k, v)| k == "authorization" && v == "Bearer good") {
            inner(s)
        } else {
            reply(401, &[("content-type", "application/json")], br#"{"error":"bad key"}"#.to_vec())
        }
    })
}

#[test]
fn a_graduated_question_is_answered_locally_only_to_callers_the_lead_accepted() {
    for mode in [ServeMode::Serve, ServeMode::Race] {
        let up = Fake::start(checking_lead());
        let srv = serve(mode, &up, &up);
        let ag = agent();
        let mut r = Xoshiro::new(4);
        for i in 0..200 {
            let e = r.uniform() < 0.35;
            let st = state_text(&mut r, e);
            assert_eq!(post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, &st, spec()), &[("authorization", "Bearer good")]).status, 200);
            if i % 20 == 19 {
                assert!(srv.wait_idle(Duration::from_secs(30)));
            }
        }
        assert!(srv.wait_idle(Duration::from_secs(30)));
        assert_eq!(learners(&srv, "rune", RUNE)[0].1, "graduated");
        let st = "alpha error error beta error";
        if mode == ServeMode::Serve {
            let good = post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, st, spec()), &[("authorization", "Bearer good")]);
            assert_eq!(good.h("x-understudy"), Some("local"), "the accepted caller is answered locally");
        }
        // a caller with a bad key, or none, gets the lead's refusal, never a local answer
        for extra in [&[("authorization", "Bearer stolen")][..], &[][..]] {
            let bad = post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, st, spec()), extra);
            assert_eq!((bad.status, bad.h("x-understudy")), (401, Some("lead")), "{mode:?} {extra:?}");
        }
        assert!(srv.wait_idle(Duration::from_secs(10)));
        if mode == ServeMode::Serve {
            assert_eq!(srv.status()["local_unverified"], 2);
        }
    }
}

/// A lead that accepts `Bearer good` until `revoked` is set, then refuses everyone with a 401; every answer takes
/// `delay_ms`, so race mode's local answer wins when the test needs it to.
fn revocable_lead(revoked: Arc<std::sync::atomic::AtomicBool>, delay_ms: Arc<AtomicU64>) -> Handler {
    let inner = checking_lead();
    Arc::new(move |s: &Seen| {
        let mut r = if revoked.load(Ordering::SeqCst) { reply(401, &[("content-type", "application/json")], br#"{"error":"revoked"}"#.to_vec()) } else { inner(s) };
        r.delay = Duration::from_millis(delay_ms.load(Ordering::SeqCst));
        r
    })
}

/// Teach a graduated learner to the caller `Bearer good` on the server.
fn graduate_for_good(srv: &Server) {
    let ag = agent();
    let mut r = Xoshiro::new(4);
    for i in 0..200 {
        let e = r.uniform() < 0.35;
        let st = state_text(&mut r, e);
        assert_eq!(post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, &st, spec()), &[("authorization", "Bearer good")]).status, 200);
        if i % 20 == 19 {
            assert!(srv.wait_idle(Duration::from_secs(30)));
        }
    }
    assert!(srv.wait_idle(Duration::from_secs(30)));
    assert_eq!(learners(srv, "rune", RUNE)[0].1, "graduated");
}

#[test]
fn a_401_from_an_audit_or_a_race_lead_call_revokes_the_caller_at_once() {
    // #47: before, only a forwarded request's answer reached the caller cache, so a key revoked at the lead kept getting
    // local answers for --caller-check-secs while audits and race lead calls came back 401
    for mode in [ServeMode::Serve, ServeMode::Race] {
        let revoked = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let delay = Arc::new(AtomicU64::new(0));
        let up = Fake::start(revocable_lead(revoked.clone(), delay.clone()));
        let mut c = config(mode, &up.url(), &up.url());
        c.audit_rate = 1.0;
        // a request never gives up on the namespace while the worker learns the previous answer (a loaded runner)
        c.local_wait = Duration::from_secs(5);
        let srv = start(c).unwrap();
        graduate_for_good(&srv);
        // from here the lead is slow, so in race mode the local answer is returned first (not a timing assumption on
        // a loaded runner: 400 ms against a local prediction of well under a millisecond)
        delay.store(400, Ordering::SeqCst);
        let ag = agent();
        let good = [("authorization", "Bearer good")];
        let st = "alpha error error beta error";
        let out = post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, st, spec()), &good);
        assert_eq!((out.status, out.h("x-understudy")), (200, Some("local")), "{mode:?}: answered locally before the revocation");
        assert!(srv.wait_idle(Duration::from_secs(10)));
        revoked.store(true, Ordering::SeqCst);
        // this request is answered locally (the lead is only asked afterwards), and the lead's 401 to its audit or race
        // call revokes the caller
        let out = post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, st, spec()), &good);
        assert_eq!(out.status, 200, "{mode:?}");
        assert!(srv.wait_idle(Duration::from_secs(10)));
        for _ in 0..3 {
            let out = post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, st, spec()), &good);
            assert_eq!((out.status, out.h("x-understudy")), (401, Some("lead")), "{mode:?}: a revoked caller gets the lead's refusal");
        }
        drop(srv);
    }
}

#[test]
fn race_counts_and_marks_a_local_answer_withheld_from_an_unverified_caller() {
    // #47: `serve` counted these in local_unverified and the capture log; `race` did not
    let up = Fake::start(checking_lead());
    let dir = tmp("race-unverified");
    let mut c = config(ServeMode::Race, &up.url(), &up.url());
    c.capture = Some(dir.join("c.jsonl"));
    c.local_wait = Duration::from_secs(5);
    let srv = start(c).unwrap();
    graduate_for_good(&srv);
    let ag = agent();
    for extra in [&[("authorization", "Bearer stolen")][..], &[][..]] {
        let bad = post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, "alpha error error beta error", spec()), extra);
        assert_eq!((bad.status, bad.h("x-understudy")), (401, Some("lead")));
    }
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert_eq!(srv.status()["local_unverified"], 2);
    drop(srv);
    let marked = capture_lines(&dir.join("c.jsonl")).iter().filter(|l| l["caller_unverified"] == true).count();
    assert_eq!(marked, 2);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_lead_accepting_a_caller_for_one_model_or_tenant_does_not_verify_it_for_another() {
    // #52: the caller cache was keyed by route and Authorization only, so a key the lead accepted for one model (or
    // tenant) got local answers for every other graduated model (or tenant) on the route
    const JEV: &str = "jev-1";
    // the lead accepts each key for one model and tenant only
    let allowed = [("Bearer a", RUNE, "t"), ("Bearer b", JEV, "t"), ("Bearer c", JEV, "u")];
    let up = Fake::start(Arc::new(move |s: &Seen| {
        let v: Value = serde_json::from_slice(&s.body).unwrap();
        let h = |n: &str| s.headers.iter().find(|(k, _)| k == n).map(|(_, v)| v.clone()).unwrap_or_default();
        if allowed.iter().any(|(k, m, t)| h("authorization") == *k && v["model"] == *m && h("x-tenant") == *t) {
            oracle(true, Duration::ZERO)(s)
        } else {
            reply(403, &[("content-type", "application/json")], br#"{"error":"forbidden"}"#.to_vec())
        }
    }));
    let mut c = config(ServeMode::Serve, &up.url(), &up.url());
    c.routes = vec![Route { name: "lead".into(), pattern: "*".into(), url: up.url(), bearer: None, chat: None, clef: None, decisions: false, tenant: None }];
    c.tenant_header = Some("x-tenant".into());
    c.local_wait = Duration::from_secs(5);
    let srv = start(c).unwrap();
    let ag = agent();
    let mut r = Xoshiro::new(4);
    // b graduates JEV for tenant t, and c for tenant u
    for (key, tenant) in [("Bearer b", "t"), ("Bearer c", "u")] {
        for i in 0..200 {
            let e = r.uniform() < 0.35;
        let st = state_text(&mut r, e);
            assert_eq!(post_with(&ag, srv.addr, "/v1/systemone", &request(JEV, &st, spec()), &[("authorization", key), ("x-tenant", tenant)]).status, 200);
            if i % 20 == 19 {
                assert!(srv.wait_idle(Duration::from_secs(30)));
            }
        }
    }
    // a is accepted for RUNE under tenant t
    assert_eq!(post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, "zeta ok ok ok", spec()), &[("authorization", "Bearer a"), ("x-tenant", "t")]).status, 200);
    assert!(srv.wait_idle(Duration::from_secs(30)));
    let st = "alpha error error beta error";
    let ask = |key: &str, tenant: &str| {
        let out = post_with(&ag, srv.addr, "/v1/systemone", &request(JEV, st, spec()), &[("authorization", key), ("x-tenant", tenant)]);
        (out.status, out.h("x-understudy").map(String::from))
    };
    assert_eq!(ask("Bearer b", "t"), (200, Some("local".into())), "the accepted caller, model, and tenant");
    assert_eq!(ask("Bearer c", "u"), (200, Some("local".into())));
    assert_eq!(ask("Bearer a", "t"), (403, Some("lead".into())), "accepted for another model");
    assert_eq!(ask("Bearer b", "u"), (403, Some("lead".into())), "accepted for another tenant");
    drop(srv);
}

#[test]
fn a_route_with_its_own_key_answers_every_caller_locally_and_no_caller_check_turns_the_check_off() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let srv = start(keyed(config(ServeMode::Serve, &up.url(), &up.url()))).unwrap();
    teach(&srv, RUNE, 200, 4, &spec);
    let out = post_with(&agent(), srv.addr, "/v1/systemone", &request(RUNE, "alpha error error beta error", spec()), &[("authorization", "Bearer anything")]);
    assert_eq!(out.h("x-understudy"), Some("local"));
    let c = Wrap::parse_from(["x", "--lead-url", "http://l.example/v1/systemone", "--no-caller-check"]).a.config_with(&Config::default(), 0.1, factory()).unwrap();
    assert!(c.caller_ttl.is_none());
    let c = Wrap::parse_from(["x", "--lead-url", "http://l.example/v1/systemone", "--caller-check-secs", "30"]).a.config_with(&Config::default(), 0.1, factory()).unwrap();
    assert_eq!(c.caller_ttl, Some(Duration::from_secs(30)));
}

#[test]
fn a_listener_key_is_required_on_every_request_but_healthz_and_never_forwarded() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let mut c = config(ServeMode::Serve, &up.url(), &up.url());
    c.listener_key = Some("listener-secret".into());
    let srv = start(c).unwrap();
    let ag = agent();
    let body = request(RUNE, "an error", spec());
    for extra in [&[][..], &[("x-understudy-key", "wrong")][..], &[("authorization", "Bearer wrong")][..]] {
        let out = post_with(&ag, srv.addr, "/v1/systemone", &body, extra);
        assert_eq!((out.status, out.h("www-authenticate")), (401, Some("Bearer")), "{extra:?}");
    }
    assert_eq!(up.calls(), 0, "nothing reached the lead");
    assert_eq!(ag.get(&format!("http://{}/status", srv.addr)).call().err().map(|e| match e { ureq::Error::Status(s, _) => s, _ => 0 }), Some(401));
    assert_eq!(ag.get(&format!("http://{}/healthz", srv.addr)).call().unwrap().status(), 200);
    // the key in its own header: the caller's Authorization still goes to the lead, the key does not
    let out = post_with(&ag, srv.addr, "/v1/systemone", &body, &[("x-understudy-key", "listener-secret"), ("authorization", "Bearer lead-key")]);
    assert_eq!(out.status, 200);
    let seen = up.seen.lock().unwrap().last().unwrap().headers.clone();
    assert!(seen.contains(&("authorization".into(), "Bearer lead-key".into())));
    assert!(!seen.iter().any(|(k, _)| k == "x-understudy-key"));
    // the key as a bearer token: it is the listener's, so it is not forwarded
    let out = post_with(&ag, srv.addr, "/v1/systemone", &body, &[("authorization", "Bearer listener-secret")]);
    assert_eq!(out.status, 200);
    let seen = up.seen.lock().unwrap().last().unwrap().headers.clone();
    assert!(!seen.iter().any(|(k, v)| k == "authorization" && v.contains("listener-secret")), "{seen:?}");
    assert_eq!(srv.status()["unauthorized"], 4);
    // the flag reads the key from the environment, and refuses an unset variable
    // SAFETY: tests in this binary do not read this variable anywhere else
    unsafe { std::env::set_var("UNDERSTUDY_TEST_LISTENER_KEY", "k1") };
    let c = Wrap::parse_from(["x", "--lead-url", "http://l.example/v1/systemone", "--require-key-env", "UNDERSTUDY_TEST_LISTENER_KEY"]).a.config_with(&Config::default(), 0.1, factory()).unwrap();
    assert_eq!(c.listener_key.as_deref(), Some("k1"));
    assert!(Wrap::parse_from(["x", "--lead-url", "http://l.example/v1/systemone", "--require-key-env", "UNDERSTUDY_TEST_UNSET_KEY"]).a.config_with(&Config::default(), 0.1, factory()).is_err());
}

// ---- audits across refits of other questions (#28) -------------------------------------------------------------

#[test]
fn an_audit_is_kept_when_only_another_question_in_the_namespace_refits() {
    let gate = Arc::new(AtomicBool::new(true));
    let g = gate.clone();
    let inner = oracle(true, Duration::ZERO);
    let up = Fake::start(Arc::new(move |s: &Seen| {
        if s.headers.iter().any(|(k, v)| k == "x-audit-gate" && v == "hold") {
            while !g.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        inner(s)
    }));
    let dir = tmp("audit-other");
    let mut c = config(ServeMode::Serve, &up.url(), &up.url());
    c.audit_rate = 1.0;
    c.capture = Some(dir.join("cap.jsonl"));
    let srv = start(c).unwrap();
    teach(&srv, RUNE, 200, 6, &spec);
    let other = || json!({"other": choice("Which colour?", &[("red", "warm"), ("blue", "cool")])});
    let audits = || -> Vec<Value> { capture_lines(&dir.join("cap.jsonl")).into_iter().filter(|e| e["kind"] == "audit").collect() };
    let n0 = audits().len();
    let ag = agent();
    // a local answer for the first question, whose audit waits at the gate
    gate.store(false, Ordering::SeqCst);
    let out = post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, "alpha error error beta error", spec()), &[("x-audit-gate", "hold")]);
    assert_eq!(out.h("x-understudy"), Some("local"));
    // meanwhile a second question in the same namespace learns until it refits (40 examples)
    let v0 = ns_list(&srv)[0]["fit_version"].as_u64().unwrap();
    let mut r = Xoshiro::new(9);
    for _ in 0..90 {
        let e = r.uniform() < 0.5;
        let st = state_text(&mut r, e);
        assert_eq!(post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, &st, other()), &[]).status, 200);
    }
    let t = Instant::now();
    while (ns_list(&srv)[0]["fit_version"].as_u64().unwrap() == v0 || ns_list(&srv)[0]["pending"] != 0) && t.elapsed() < Duration::from_secs(30) {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(ns_list(&srv)[0]["fit_version"].as_u64().unwrap() > v0, "the other question refit");
    gate.store(true, Ordering::SeqCst);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    let held: Vec<Value> = audits().into_iter().skip(n0).filter(|e| e["questions"][0]["name"] == "decision").collect();
    assert_eq!(held.len(), 1, "{held:?}");
    let q = &held[0]["questions"][0];
    assert_eq!(q["served"]["audit_counted"], true, "the audit still counts: {}", held[0]);
    drop(srv);
    std::fs::remove_dir_all(dir).unwrap();
}

// ---- tenants on a shared route (#34) -----------------------------------------------------------------------------

/// A lead that answers by tenant: tenant "a" (its key) calls "error" states the first option, tenant "b" the second.
fn tenant_lead() -> Handler {
    Arc::new(move |s: &Seen| {
        let v: Value = serde_json::from_slice(&s.body).unwrap();
        let err = v["state"].as_str().unwrap_or("").contains("error");
        let b = s.headers.iter().any(|(k, v)| k == "authorization" && v == "Bearer tenant-b");
        let pick_first = err != b;
        let mut answers = Map::new();
        for (name, q) in v["questions"].as_object().unwrap() {
            let mut keys: Vec<&String> = q["criteria"].as_object().unwrap().keys().collect();
            keys.sort();
            let c = if pick_first { keys[0] } else { keys[keys.len() - 1] };
            let p: Map<String, Value> = keys.iter().map(|k| ((*k).clone(), json!(if *k == c { 0.97 } else { 0.03 }))).collect();
            answers.insert(name.clone(), json!({"type": "choice", "choice": c, "confidence": 0.97, "probabilities": p}));
        }
        reply(200, &[("content-type", "application/json")], serde_json::to_vec(&json!({"model": "m", "answers": answers, "usage": {}})).unwrap())
    })
}

/// Teach `n` states as tenant `t`, then return how many of 30 fresh "error" states tenant `who` gets answered locally with
/// the first option (what tenant a's lead says, and the opposite of what tenant b's says).
fn tenant_run(srv: &Server, extra_a: &[(&str, &str)], extra_b: &[(&str, &str)]) -> (usize, usize) {
    let ag = agent();
    let mut r = Xoshiro::new(11);
    for i in 0..220 {
        let e = r.uniform() < 0.4;
        let st = state_text(&mut r, e);
        assert_eq!(post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, &st, spec()), extra_a).status, 200);
        if i % 20 == 19 {
            assert!(srv.wait_idle(Duration::from_secs(30)));
        }
    }
    assert!(srv.wait_idle(Duration::from_secs(30)));
    // tenant b's credentials are accepted by the lead once (a forwarded request), so the caller check passes
    post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, "zeta ok ok ok", spec()), extra_b);
    assert!(srv.wait_idle(Duration::from_secs(30)));
    let (mut local, mut a_label) = (0, 0);
    for _ in 0..30 {
        let st = state_text(&mut r, true);
        let out = post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, &st, spec()), extra_b);
        if out.h("x-understudy") == Some("local") {
            local += 1;
            if out.json()["answers"]["decision"]["choice"] == "Héal ✨" {
                a_label += 1;
            }
        }
    }
    (local, a_label)
}

#[test]
fn without_a_tenant_header_tenants_on_one_route_share_learners() {
    // by design (and documented): without --tenant-header, a route and model have one set of learners for every caller
    let up = Fake::start(tenant_lead());
    let srv = serve(ServeMode::Serve, &up, &up);
    let (local, a_label) = tenant_run(&srv, &[("authorization", "Bearer tenant-a")], &[("authorization", "Bearer tenant-b")]);
    // the reproduction: tenant b is answered locally with what tenant a's lead said
    assert!(local >= 20 && a_label == local, "b got {local} local answers, {a_label} of them tenant a's label");
}

#[test]
fn with_a_tenant_header_each_tenant_learns_and_is_answered_from_its_own_lead_answers() {
    let up = Fake::start(tenant_lead());
    let dir = tmp("tenants");
    let mut c = config(ServeMode::Serve, &up.url(), &up.url());
    c.tenant_header = Some("x-tenant".into());
    c.snapshot_dir = Some(dir.join("s"));
    let srv = start(c).unwrap();
    let a = [("authorization", "Bearer tenant-a"), ("x-tenant", "a")];
    let b = [("authorization", "Bearer tenant-b"), ("x-tenant", "b")];
    let (local, a_label) = tenant_run(&srv, &a, &b);
    assert_eq!((local, a_label), (0, 0), "tenant b has its own learner, which has learned nothing yet");
    assert_eq!(ns_list(&srv).len(), 2, "one namespace per tenant");
    // tenant b's own traffic teaches it b's answers
    let (local, a_label) = tenant_run(&srv, &b, &b);
    assert!(local >= 20 && a_label == 0, "b: {local} local answers, {a_label} with tenant a's label");
    srv.stop();
    let dirs = std::fs::read_dir(dir.join("s")).unwrap().count();
    assert_eq!(dirs, 2, "a snapshot per tenant");
    // both restore at startup, and the tenant's raw header value is not written anywhere in them
    let mut c = config(ServeMode::Serve, &up.url(), &up.url());
    c.tenant_header = Some("x-tenant".into());
    c.snapshot_dir = Some(dir.join("s"));
    let srv = start(c).unwrap();
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert_eq!(ns_list(&srv).len(), 2);
    assert!(ns_list(&srv).iter().all(|n| n["identity"]["tenant"].as_str().is_some_and(|t| t.len() == 16)));
    drop(srv);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_repeated_tenant_header_is_refused_and_nothing_is_forwarded() {
    // #49: the namespace came from the first value while the lead got both, so it could answer for the second tenant
    // into the first one's learners
    let up = Fake::start(oracle(true, Duration::ZERO));
    let mut c = config(ServeMode::Shadow, &up.url(), &up.url());
    c.tenant_header = Some("x-tenant".into());
    let srv = start(c).unwrap();
    let body = request(RUNE, "alpha error", spec());
    for extra in ["X-Tenant: a\r\nX-Tenant: b\r\n", "X-Tenant: a\r\nx-tenant: a\r\n"] {
        let r = raw_all(srv.addr, &json_post_wire(extra, &body));
        assert!(head_of(&r).starts_with("http/1.1 400"), "{r}");
        assert!(r.contains("appears more than once"), "{r}");
    }
    assert_eq!(post_with(&agent(), srv.addr, "/v1/systemone", &body, &[("x-tenant", "a")]).status, 200);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert_eq!(up.calls(), 1, "only the request with one tenant reached the lead");
    assert_eq!(srv.status()["rejected"], 2);
}

#[test]
fn require_tenant_refuses_a_request_without_the_tenant_header() {
    // #51: without it, a request with no tenant header shares one namespace
    let up = Fake::start(oracle(true, Duration::ZERO));
    let mut c = config(ServeMode::Shadow, &up.url(), &up.url());
    c.tenant_header = Some("x-tenant".into());
    c.require_tenant = true;
    let srv = start(c).unwrap();
    let body = request(RUNE, "alpha error", spec());
    for extra in [&[][..], &[("x-tenant", " ")][..]] {
        let out = post_with(&agent(), srv.addr, "/v1/systemone", &body, extra);
        assert_eq!(out.status, 400, "{extra:?}");
        assert!(String::from_utf8_lossy(&out.body).contains("the tenant header x-tenant is required"));
    }
    assert_eq!(post_with(&agent(), srv.addr, "/v1/systemone", &body, &[("x-tenant", "a")]).status, 200);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert_eq!(up.calls(), 1);
    // the flag needs --tenant-header
    assert!(Wrap::try_parse_from(["x", "--lead-url", "http://l.example/v1/systemone", "--require-tenant"]).is_err());
    let w = Wrap::parse_from(["x", "--lead-url", "http://l.example/v1/systemone", "--tenant-header", "x-tenant", "--require-tenant"]);
    assert!(w.a.config_with(&Config::default(), 0.1, factory()).unwrap().require_tenant);
}

#[test]
fn tenant_snapshots_are_restored_only_when_tenants_are_told_apart() {
    // #49: restarted without --tenant-header, tenant snapshots were restored into namespaces no request could match,
    // and held --max-namespaces slots that the shared traffic then lacked
    let up = Fake::start(oracle(true, Duration::ZERO));
    let dir = tmp("tenant-restore");
    let run = |tenant_header: Option<&str>, require: bool, max: usize| {
        let mut c = config(ServeMode::Shadow, &up.url(), &up.url());
        c.tenant_header = tenant_header.map(String::from);
        c.require_tenant = require;
        c.snapshot_dir = Some(dir.join("s"));
        c.max_namespaces = max;
        start(c).unwrap()
    };
    let srv = run(Some("x-tenant"), false, 10);
    for t in [&[("x-tenant", "t1")][..], &[("x-tenant", "t2")][..], &[][..]] {
        assert_eq!(post_with(&agent(), srv.addr, "/v1/systemone", &request(RUNE, "alpha error", spec()), t).status, 200);
    }
    assert!(srv.wait_idle(Duration::from_secs(10)));
    srv.stop();
    // without --tenant-header: only the shared snapshot comes back, and shared traffic has room with a cap of 1
    let srv = run(None, false, 1);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    let ns = ns_list(&srv);
    assert_eq!(ns.len(), 1);
    assert!(ns[0]["identity"]["tenant"].is_null());
    assert_eq!(post(srv.addr, &request(RUNE, "alpha error", spec())).status, 200);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert_eq!(srv.status()["namespaces_refused"], 0);
    srv.stop();
    // with --require-tenant: only the two tenants come back
    let srv = run(Some("x-tenant"), true, 10);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    let ns = ns_list(&srv);
    assert_eq!(ns.len(), 2);
    assert!(ns.iter().all(|n| n["identity"]["tenant"].is_string()));
    drop(srv);
    std::fs::remove_dir_all(dir).unwrap();
}

// ---- refits off the serving lock (#44) ---------------------------------------------------------------------------

/// A rules LLM that takes `delay` to answer, so the refit that asks it is slow; it proposes "error" -> the first option.
struct SlowLlm {
    delay: Duration,
    calls: Arc<AtomicU64>,
}

impl understudy::rules::RulesLlm for SlowLlm {
    fn complete(&self, _: &Value) -> anyhow::Result<String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(self.delay);
        Ok(r#"{"rules": [{"pattern": "(?i)\\berror\\b", "label": "Héal ✨", "why": "the word error"}], "default": "Tune up"}"#.into())
    }
}

#[test]
fn a_slow_refit_does_not_hold_the_namespace_from_requests() {
    // #44: the learning thread held the namespace for the whole refit, so every request in the meantime found it busy and
    // was forwarded (local_busy), even when the question had graduated. A refit that takes 600 ms (its rules LLM call):
    let calls = Arc::new(AtomicU64::new(0));
    let c2 = calls.clone();
    let factory: ProxyFactory = Arc::new(move |_, lead| {
        let enc: Arc<dyn Encoder> = Arc::new(NoEncoder);
        let mut s = Settings::default();
        s.fit.understudent = UnderstudentKind::Rules;
        s.fit.min_examples = 40;
        s.refit_every = 40;
        s.audit_rate = 0.0;
        let fz = Featurizer::for_understudent(UnderstudentKind::Rules, None, None, None, enc.hidden())?;
        let mut p = Proxy::new(s, fz, enc, Some(lead));
        p.rules = Some(Arc::new(understudy::rules::RulesClient::new(Box::new(SlowLlm { delay: Duration::from_millis(600), calls: c2.clone() }))));
        Ok(p)
    });
    let up = Fake::start(oracle(true, Duration::from_millis(5)));
    let mut c = config(ServeMode::Serve, &up.url(), &up.url());
    c.factory = factory;
    // longer than learning one answer takes on a loaded machine, and half the refit: a refit under the lock still shows
    c.local_wait = Duration::from_millis(300);
    let srv = start(c).unwrap();
    // one sequential caller, never waiting for the learner
    let ag = agent();
    let mut r = Xoshiro::new(3);
    let t = Instant::now();
    for _ in 0..200 {
        let e = r.uniform() < 0.35;
        let st = state_text(&mut r, e);
        assert_eq!(post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, &st, spec()), &[]).status, 200);
    }
    let sent_in = t.elapsed();
    assert!(srv.wait_idle(Duration::from_secs(30)));
    assert!(calls.load(Ordering::SeqCst) >= 1, "the slow refit ran");
    assert!(sent_in > Duration::from_millis(600), "the stream outlasted the refit ({sent_in:?})");
    assert_eq!(srv.status()["local_busy"], 0, "no request waited out a refit");
}

// ---- per-question serving controls (#41) -------------------------------------------------------------------------

fn spec2() -> Value {
    json!({
        "decision": choice("Which way?", &[("Héal ✨", "heal up"), ("Tune up", "upgrade a card")]),
        "other": choice("Is it bad?", &[("bad", "it is bad"), ("fine", "it is fine")]),
    })
}

/// (status, x-understudy) for one request with the given questions.
fn ask_with(srv: &Server, questions: Value) -> (u16, Option<String>) {
    let out = post(srv.addr, &request(RUNE, "alpha error error beta error", questions));
    (out.status, out.h("x-understudy").map(String::from))
}

#[test]
fn question_policy_forwards_or_approves_questions_by_spec_hash_and_reloads_without_a_restart() {
    for mode in [ServeMode::Serve, ServeMode::Race] {
        // the lead is slow once the questions have graduated, so race's local answer wins when it is allowed
        let delay = Arc::new(AtomicU64::new(0));
        let up = Fake::start(slowable(&delay));
        let dir = tmp("policy");
        let file = dir.join("policy.txt");
        std::fs::write(&file, "# nothing yet\n").unwrap();
        let mut c = config(mode, &up.url(), &up.url());
        c.question_policy = Some(file.clone());
        let srv = start(c).unwrap();
        teach(&srv, RUNE, 200, 8, &spec2);
        let ls = learners(&srv, "rune", RUNE);
        assert!(ls.iter().all(|l| l.1 == "graduated"), "{ls:?}");
        let hash = |q: &str| {
            let one = json!({q: spec2()[q].clone()});
            let k = understudy::question::Question::from_wire(&one[q], None).unwrap().key();
            assert!(ls.iter().any(|l| l.0 == k));
            k
        };
        let (a, b) = (hash("decision"), hash("other"));
        delay.store(if mode == ServeMode::Race { 300 } else { 0 }, Ordering::Relaxed);
        let only = |q: &str| json!({q: spec2()[q].clone()});
        assert_eq!(ask_with(&srv, spec2()), (200, Some("local".into())), "{mode:?}: no rules: automatic serving");
        // forward one question: it, and any request that carries it, goes to the lead; the other still answers locally
        std::fs::write(&file, format!("forward {b}\n")).unwrap();
        srv.reload_policy().unwrap();
        assert_eq!(ask_with(&srv, only("decision")), (200, Some("local".into())), "{mode:?}");
        assert_eq!(ask_with(&srv, only("other")), (200, Some("lead".into())), "{mode:?}");
        assert_eq!(ask_with(&srv, spec2()), (200, Some("lead".into())), "{mode:?}: a mixed batch is forwarded whole");
        assert!(srv.wait_idle(Duration::from_secs(10)));
        let st = srv.status();
        assert_eq!(st["policy_forwarded"], 2);
        let pol: Vec<(String, String)> = st["namespaces"][0]["learners"].as_array().unwrap().iter().map(|l| (l["spec_hash"].as_str().unwrap().to_string(), l["policy"].as_str().unwrap().to_string())).collect();
        assert!(pol.contains(&(a.clone(), "auto".into())) && pol.contains(&(b.clone(), "forward".into())), "{pol:?}");
        // forwarded questions keep learning
        delay.store(0, Ordering::Relaxed);
        let before = learners(&srv, "rune", RUNE).iter().find(|l| l.0 == b).unwrap().2;
        teach(&srv, RUNE, 20, 99, &|| only("other"));
        assert!(learners(&srv, "rune", RUNE).iter().find(|l| l.0 == b).unwrap().2 > before, "{mode:?}: still learning");
        drop(srv);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn require_approval_serves_only_approved_questions_and_a_bad_reload_keeps_the_rules() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let dir = tmp("approval");
    let file = dir.join("policy.txt");
    std::fs::write(&file, "").unwrap();
    let mut c = config(ServeMode::Serve, &up.url(), &up.url());
    c.question_policy = Some(file.clone());
    c.require_approval = true;
    let srv = start(c).unwrap();
    teach(&srv, RUNE, 200, 8, &spec2);
    let ls = learners(&srv, "rune", RUNE);
    assert!(ls.iter().all(|l| l.1 == "graduated"), "{ls:?}");
    let only = |q: &str| json!({q: spec2()[q].clone()});
    let a = understudy::question::Question::from_wire(&spec2()["decision"], None).unwrap().key();
    assert_eq!(ask_with(&srv, only("decision")), (200, Some("lead".into())), "graduated but not approved");
    // approve one question (scoped to this model), picked up from the file within a couple of seconds, no restart
    std::thread::sleep(Duration::from_millis(1100)); // a new modification time on coarse file systems
    std::fs::write(&file, format!("approve {RUNE} {a}\n")).unwrap();
    let t = Instant::now();
    while ask_with(&srv, only("decision")).1.as_deref() != Some("local") {
        assert!(t.elapsed() < Duration::from_secs(5), "the changed file was not reloaded");
        std::thread::sleep(Duration::from_millis(100));
    }
    assert_eq!(ask_with(&srv, only("other")), (200, Some("lead".into())));
    assert_eq!(ask_with(&srv, spec2()), (200, Some("lead".into())), "one unapproved question forwards the request");
    // a bad file: the error is reported and the approved question keeps answering
    std::fs::write(&file, "approve not-a-hash\n").unwrap();
    assert!(srv.reload_policy().is_err());
    assert_eq!(ask_with(&srv, only("decision")), (200, Some("local".into())));
    let st = srv.status();
    assert!(st["question_policy"]["reload_error"].as_str().unwrap().contains("line 1"), "{st}");
    assert_eq!(st["question_policy"]["rules"], 1);
    drop(srv);
    // a bad file at startup stops serve
    let mut c = config(ServeMode::Serve, &up.url(), &up.url());
    c.question_policy = Some(file.clone());
    assert!(start(c).is_err());
    // the flags: --require-approval needs --question-policy
    assert!(Wrap::try_parse_from(["x", "--lead-url", "http://l.example/v1/systemone", "--require-approval"]).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}

// #55

#[test]
fn rejected_requests_get_a_capture_line() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let dir = tmp("rejected");
    let log = dir.join("cap.jsonl");
    let mut c = config(ServeMode::Shadow, &up.url(), &up.url());
    c.capture = Some(log.clone());
    c.listener_key = Some("listener-secret".into());
    let srv = start(c).unwrap();
    let ag = agent();
    let key = [("x-understudy-key", "listener-secret")];
    assert_eq!(post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, "s", spec()), &[]).status, 401);
    assert_eq!(post_with(&ag, srv.addr, "/v1/systemone", b"not json", &key).status, 400);
    assert_eq!(post_with(&ag, srv.addr, "/v1/systemone", &request("gpt-nope", "s", spec()), &key).status, 400);
    assert_eq!(post_with(&ag, srv.addr, "/nope", b"{}", &key).status, 404);
    assert_eq!(post_with(&ag, srv.addr, "/v1/systemone", &request(RUNE, "an error", spec()), &key).status, 200);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    drop(srv);
    let lines = capture_lines(&log);
    let mut rejected: Vec<(u64, String, String, Value)> = lines
        .iter()
        .filter(|l| l["kind"] == "rejected")
        .map(|l| (l["status"].as_u64().unwrap(), l["error"].as_str().unwrap().into(), l["path"].as_str().unwrap().into(), l["model"].clone()))
        .collect();
    rejected.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
    assert_eq!(rejected, vec![
        (400, "invalid_request".into(), "/v1/systemone".into(), Value::Null),
        (400, "unknown_model".into(), "/v1/systemone".into(), json!("gpt-nope")),
        (401, "unauthorized".into(), "/v1/systemone".into(), Value::Null),
        (404, "not_found".into(), "/nope".into(), Value::Null),
    ]);
    assert_eq!(lines.iter().filter(|l| l["kind"] == "request").count(), 1);
    assert!(!std::fs::read_to_string(&log).unwrap().contains("listener-secret"), "the listener key is never logged");
    std::fs::remove_dir_all(dir).unwrap();
}

// #56

#[test]
fn failed_and_partial_lead_answers_take_no_learner_slot() {
    let o = oracle(true, Duration::ZERO);
    let up = Fake::start(Arc::new(move |s: &Seen| {
        let v: Value = serde_json::from_slice(&s.body).unwrap();
        match v["state"].as_str().unwrap() {
            "fail" => reply(503, &[("content-type", "application/json")], r#"{"error":"busy"}"#),
            "partial" => reply(200, &[("content-type", "application/json")], r#"{"model":"m","answers":{}}"#),
            "unreadable" => reply(200, &[("content-type", "application/json")], r#"{"model":"m","answers":{"decision":{"type":"choice","choice":"nowhere"}}}"#),
            _ => o(s),
        }
    }));
    let mut c = config(ServeMode::Shadow, &up.url(), &up.url());
    c.max_learners = 2;
    let srv = start(c).unwrap();
    let q = |i: usize| json!({"decision": choice(&format!("Which way {i}?"), &[("a", "x"), ("b", "y")])});
    assert_eq!(post(srv.addr, &request(RUNE, "an error", q(0))).status, 200);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    for (i, state) in ["fail", "fail", "partial", "unreadable", "fail"].iter().enumerate() {
        post(srv.addr, &request(RUNE, state, q(i + 1)));
        assert!(srv.wait_idle(Duration::from_secs(10)));
    }
    assert_eq!(learners(&srv, "rune", RUNE).len(), 1, "no learner without a readable lead answer");
    assert_eq!(post(srv.addr, &request(RUNE, "an error", q(9))).status, 200);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    let l = learners(&srv, "rune", RUNE);
    assert_eq!(l.len(), 2, "{l:?}");
    assert!(l.iter().all(|(_, _, n)| *n == 1), "{l:?}");
    assert_eq!(srv.status()["learners_refused"], 0);
}

// #57

#[test]
fn a_failed_snapshot_save_is_retried_without_new_traffic() {
    let up = Fake::start(oracle(true, Duration::ZERO));
    let dir = tmp("savefail");
    let mut c = config(ServeMode::Shadow, &up.url(), &up.url());
    c.snapshot_dir = Some(dir.join("p"));
    c.save_every = 1;
    let srv = start(c).unwrap();
    assert_eq!(post(srv.addr, &request(RUNE, "an error", spec())).status, 200);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    // the save follows the learning job, so it can land just after the server looks idle
    let t = Instant::now();
    let snap = loop {
        let found = std::fs::read_dir(dir.join("p")).ok().and_then(|mut d| d.next()).map(|e| e.unwrap().path().join("snapshot.json")).filter(|p| p.is_file());
        if let Some(p) = found {
            break p;
        }
        assert!(t.elapsed() < Duration::from_secs(10), "no first snapshot");
        std::thread::sleep(Duration::from_millis(50));
    };
    let first = std::fs::read(&snap).unwrap();
    // a directory where the snapshot goes: the save cannot rename its new file into place
    std::fs::remove_file(&snap).unwrap();
    std::fs::create_dir(&snap).unwrap();
    assert_eq!(post(srv.addr, &request(RUNE, "all fine", spec())).status, 200);
    assert!(srv.wait_idle(Duration::from_secs(10)));
    let t = Instant::now();
    while srv.status()["snapshot_errors"].as_u64() == Some(0) && t.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(srv.status()["snapshot_errors"].as_u64().unwrap() >= 1, "{}", srv.status());
    // the disk recovers; with no request since, the idle tick saves what was learned
    std::fs::remove_dir(&snap).unwrap();
    let t = Instant::now();
    while !snap.is_file() && t.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(snap.is_file(), "the failed save was retried");
    assert_ne!(std::fs::read(&snap).unwrap(), first, "with the second example");
    drop(srv);
    std::fs::remove_dir_all(dir).unwrap();
}
