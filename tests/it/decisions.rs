//! `understudy serve` in front of an OpenAI Decisions lead, against a local fake `/v1/decisions` (no network, no paid
//! calls): the request bytes go upstream unchanged, learning reads the ordered answers, a graduated request is answered
//! locally in the Decisions shape, errors pass through, images and refusals are never learned, and snapshots survive a
//! restart. The response fixtures in `fixtures/decisions/` were recorded from the real API.

use clap::Parser;
use serde_json::{Value, json};
use std::io::Read;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use understudy::config::Config;
use understudy::encoder::{Encoder, Featurizer, NoEncoder};
use understudy::proxy::{Proxy, Settings};
use understudy::rng::Xoshiro;
use understudy::serve::{ProxyFactory, Route, ServeArgs, ServeConfig, ServeMode, Server, http, start};
use understudy::snapshot;
use understudy::understudent::UnderstudentKind;

const MODEL: &str = "gpt-6-luna";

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
}

fn reply(status: u16, headers: &[(&str, &str)], body: impl Into<Vec<u8>>) -> Reply {
    Reply { status, headers: headers.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), body: body.into() }
}

struct Fake {
    addr: SocketAddr,
    seen: Arc<Mutex<Vec<Seen>>>,
    _listener: http::Listener,
}

impl Fake {
    fn start(h: impl Fn(&Seen) -> Reply + Send + Sync + 'static) -> Fake {
        let seen = Arc::new(Mutex::new(vec![]));
        let sn = seen.clone();
        let handler: http::Handler = Arc::new(move |rq: http::Request| {
            let headers = rq.headers.iter().map(|(k, v)| (k.to_ascii_lowercase(), v.clone())).collect();
            let s = Seen { path: rq.target, body: rq.body, headers };
            sn.lock().unwrap().push(s.clone());
            let r = h(&s);
            (http::Response { status: r.status, headers: r.headers, body: r.body, stream: None }, None)
        });
        let l = http::listen("127.0.0.1:0", 1000, http::Limits::new(64 << 20), handler).unwrap();
        Fake { addr: l.addr, seen, _listener: l }
    }

    fn url(&self) -> String {
        format!("http://{}/v1/decisions", self.addr)
    }

    fn calls(&self) -> usize {
        self.seen.lock().unwrap().len()
    }
}

/// The oracle Decisions lead: the input mentions "error" or not, and every answer follows that. A predicate is 0.95 or
/// 0.05, a choice the first or last value, a score the top or bottom level; a question whose instructions mention
/// "refuse" is refused. Answers come in question order with the question's name (`null` when unnamed).
fn oracle(s: &Seen) -> Reply {
    let v: Value = serde_json::from_slice(&s.body).unwrap();
    let err = v["input"].to_string().contains("error");
    let answers: Vec<Value> = v["questions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|q| {
            let name = q.get("name").cloned().unwrap_or(Value::Null);
            if q["instructions"].to_string().contains("refuse") {
                return json!({"type": "refusal", "name": name});
            }
            match q["type"].as_str().unwrap() {
                "predicate" => json!({"type": "predicate", "name": name, "probability": if err { 0.95 } else { 0.05 }}),
                "choice" => {
                    let cs = q["choices"].as_array().unwrap();
                    let pick = if err { 0 } else { cs.len() - 1 };
                    let probs: Vec<Value> = cs.iter().enumerate().map(|(i, c)| json!({"value": c["value"], "probability": if i == pick { 0.97 } else { 0.03 / (cs.len() - 1) as f64 }})).collect();
                    json!({"type": "choice", "name": name, "choice": cs[pick]["value"], "probabilities": probs, "confidence": 0.97})
                }
                "score" => {
                    let ls = q["levels"].as_array().unwrap();
                    let pick = if err { ls.len() - 1 } else { 0 };
                    let probs: Vec<Value> = ls.iter().enumerate().map(|(i, l)| json!({"value": i, "label": l["label"], "probability": if i == pick { 0.9 } else { 0.1 / (ls.len() - 1) as f64 }})).collect();
                    let score: f64 = probs.iter().map(|p| p["value"].as_f64().unwrap() * p["probability"].as_f64().unwrap()).sum();
                    json!({"type": "score", "name": name, "score": score, "probabilities": probs, "confidence": 0.9})
                }
                t => panic!("question type {t}"),
            }
        })
        .collect();
    let body = json!({"model": MODEL, "answers": answers, "usage": {"input_tokens": 120, "input_tokens_details": {"cached_tokens": 20, "cache_write_tokens": 0}, "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 120}});
    reply(200, &[("content-type", "application/json"), ("x-request-id", "req_fake")], serde_json::to_vec(&body).unwrap())
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new().redirects(0).timeout(Duration::from_secs(20)).build()
}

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

fn post_to(addr: SocketAddr, path: &str, body: &[u8], extra: &[(&str, &str)]) -> Out {
    let mut rq = agent().post(&format!("http://{addr}{path}")).set("content-type", "application/json");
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

fn post(srv: &Server, body: &[u8]) -> Out {
    post_to(srv.addr, "/v1/decisions", body, &[])
}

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

fn route(url: &str) -> Route {
    Route { name: "openai".into(), pattern: "gpt-*".into(), url: url.into(), bearer: Some("lead-key".into()), chat: None, clef: None, decisions: true, tenant: None }
}

fn config(mode: ServeMode, up: &Fake) -> ServeConfig {
    let mut c = ServeConfig::new(factory());
    c.bind = "127.0.0.1:0".into();
    c.mode = mode;
    c.routes = vec![route(&up.url())];
    c.audit_rate = 0.0;
    c.timeout = Duration::from_secs(10);
    c
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("understudy-decisions-{name}-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Learner states of the namespace: (state, examples), in creation order.
fn learners(srv: &Server) -> Vec<(String, usize)> {
    srv.with_proxy("openai", MODEL, |p| p.understudents.iter().map(|u| (u.state().to_string(), u.examples.len())).collect()).unwrap_or_default()
}

/// A predicate, an unnamed choice with boolean values, and a three-level score.
fn mixed() -> Value {
    json!([
        {"type": "predicate", "name": "urgent", "instructions": "Is this support ticket urgent?"},
        {"type": "choice", "instructions": "Does the ticket need a reply from a person?", "choices": [{"value": true, "description": "A person must answer."}, {"value": false}]},
        {"type": "score", "name": "severity", "instructions": "How severe is the reported issue?", "levels": [{"label": "Cosmetic", "description": "Appearance only."}, {"label": "Degraded"}, {"label": "Blocked", "description": "No workaround."}]},
    ])
}

fn request(input: Value, questions: Value) -> Vec<u8> {
    serde_json::to_vec(&json!({"model": MODEL, "input": input, "questions": questions})).unwrap()
}

const FILLER: &[&str] = &["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu"];

/// Two filler words and three copies of the marker, shuffled.
fn ticket(r: &mut Xoshiro, error: bool) -> String {
    let marker = if error { "error" } else { "ok" };
    let mut w: Vec<&str> = (0..2).map(|_| FILLER[(r.next_u64() % FILLER.len() as u64) as usize]).collect();
    for _ in 0..3 {
        w.insert((r.next_u64() % (w.len() as u64 + 1)) as usize, marker);
    }
    w.join(" ")
}

/// Send `n` tickets (35% errors) as a string `input` or as one user message, alternately, and wait for learning.
fn teach(srv: &Server, n: usize, seed: u64, questions: &Value) {
    let mut r = Xoshiro::new(seed);
    for i in 0..n {
        let error = r.uniform() < 0.35;
        let t = ticket(&mut r, error);
        let input = if i % 2 == 0 { json!(t) } else { json!([{"role": "user", "content": [{"type": "input_text", "text": t}]}]) };
        let out = post(srv, &request(input, questions.clone()));
        assert_eq!(out.status, 200, "{}", String::from_utf8_lossy(&out.body));
        if i % 20 == 19 {
            assert!(srv.wait_idle(Duration::from_secs(30)));
        }
    }
    assert!(srv.wait_idle(Duration::from_secs(30)));
}

/// Check a local answer to `mixed()` for a ticket that does (or does not) mention an error.
fn check_local(v: &Value, error: bool) {
    assert_eq!(v["model"], MODEL);
    assert_eq!(v["usage"], json!({"input_tokens": 0, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0}, "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 0}));
    let a = v["answers"].as_array().unwrap();
    assert_eq!(a.len(), 3);
    assert_eq!((a[0]["type"].as_str(), a[0]["name"].as_str()), (Some("predicate"), Some("urgent")));
    let p = a[0]["probability"].as_f64().unwrap();
    assert_eq!(p > 0.5, error, "{v}");
    assert_eq!((a[1]["type"].as_str(), a[1]["name"].clone()), (Some("choice"), Value::Null), "an unnamed question's answer has a null name");
    assert_eq!(a[1]["choice"], json!(error), "boolean choice values come back as booleans: {v}");
    let probs = a[1]["probabilities"].as_array().unwrap();
    assert_eq!((probs[0]["value"].clone(), probs[1]["value"].clone()), (json!(true), json!(false)), "probabilities in the order of the choices");
    let total: f64 = probs.iter().map(|p| p["probability"].as_f64().unwrap()).sum();
    assert!((total - 1.0).abs() < 1e-9);
    assert_eq!(a[1]["confidence"], probs[usize::from(!error)]["probability"]);
    assert_eq!((a[2]["type"].as_str(), a[2]["name"].as_str()), (Some("score"), Some("severity")));
    let levels: Vec<(u64, &str)> = a[2]["probabilities"].as_array().unwrap().iter().map(|p| (p["value"].as_u64().unwrap(), p["label"].as_str().unwrap())).collect();
    assert_eq!(levels, vec![(0, "Cosmetic"), (1, "Degraded"), (2, "Blocked")]);
    let s = a[2]["score"].as_f64().unwrap();
    assert_eq!(s > 1.0, error, "{v}");
}

// ---- tests ---------------------------------------------------------------------------------------------------------

#[test]
fn learns_from_decisions_answers_until_graduation_then_answers_locally_in_the_decisions_shape() {
    let up = Fake::start(oracle);
    let srv = start(config(ServeMode::Serve, &up)).unwrap();
    // before graduation: the bytes go upstream unchanged, with the route's key, and the lead's answer comes back as it was
    let first = request(json!("checkout error error error"), mixed());
    let out = post_to(srv.addr, "/v1/decisions", &first, &[("authorization", "Bearer caller-key")]);
    assert_eq!((out.status, out.h("x-understudy"), out.h("x-request-id")), (200, Some("lead"), Some("req_fake")));
    {
        let seen = up.seen.lock().unwrap();
        assert_eq!(seen[0].body, first, "the original request bytes reach the lead");
        assert_eq!(seen[0].path, "/v1/decisions");
        let auth: Vec<&str> = seen[0].headers.iter().filter(|(k, _)| k == "authorization").map(|(_, v)| v.as_str()).collect();
        assert_eq!(auth, vec!["Bearer lead-key"]);
        assert_eq!(out.body, oracle(&seen[0]).body, "the lead's response is relayed unchanged");
    }
    teach(&srv, 220, 3, &mixed());
    let l = learners(&srv);
    assert_eq!(l.len(), 3, "{l:?}");
    assert!(l.iter().all(|(s, _)| s == "graduated"), "{l:?}");
    // local answers: no lead call, the Decisions shape, the lead's classes
    let calls = up.calls();
    let mut r = Xoshiro::new(99);
    let (mut local, total) = (0, 60);
    for i in 0..total {
        let error = r.uniform() < 0.35;
        let t = ticket(&mut r, error);
        let input = if i % 2 == 0 { json!(t) } else { json!([{"role": "user", "content": t}]) };
        let out = post(&srv, &request(input, mixed()));
        assert_eq!(out.status, 200);
        if out.h("x-understudy") != Some("local") {
            continue;
        }
        local += 1;
        assert_eq!(out.h("content-type"), Some("application/json"));
        check_local(&out.json(), error);
    }
    assert!(local >= 45, "graduated requests are answered locally: {local}/{total}");
    assert_eq!(up.calls(), calls + (total - local), "local answers cost no lead call");
    // a request with one question the learners have not seen is forwarded whole
    let mut qs = mixed();
    qs.as_array_mut().unwrap().push(json!({"type": "predicate", "name": "new", "instructions": "Does the ticket mention a refund?"}));
    let out = post(&srv, &request(json!("ok ok ok alpha beta"), qs));
    assert_eq!(out.h("x-understudy"), Some("lead"));
}

#[test]
fn lead_errors_pass_through_unchanged_and_teach_nothing() {
    let invalid = include_bytes!("fixtures/decisions/invalid.response.json").to_vec();
    let cases: Vec<(u16, Vec<(&str, &str)>, Vec<u8>)> = vec![
        (400, vec![("content-type", "application/json")], invalid),
        (429, vec![("content-type", "application/json"), ("retry-after", "7")], br#"{"error":{"message":"Rate limit reached","type":"requests","param":null,"code":"rate_limit_exceeded"}}"#.to_vec()),
        (500, vec![("content-type", "text/plain")], b"boom".to_vec()),
    ];
    for mode in [ServeMode::Shadow, ServeMode::Serve, ServeMode::Race] {
        for (status, headers, body) in &cases {
            let (st, h2, b2) = (*status, headers.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect::<Vec<_>>(), body.clone());
            let up = Fake::start(move |_| Reply { status: st, headers: h2.clone(), body: b2.clone() });
            let srv = start(config(mode, &up)).unwrap();
            let out = post(&srv, &request(json!("x"), mixed()));
            assert_eq!((out.status, &out.body, out.h("x-understudy")), (*status, body, Some("lead")), "{mode:?}");
            for (k, v) in headers {
                assert_eq!(out.h(k), Some(*v), "{mode:?} {status} {k}");
            }
            assert_eq!(up.calls(), 1, "never retried");
            assert!(srv.wait_idle(Duration::from_secs(5)));
            assert!(learners(&srv).iter().all(|(_, n)| *n == 0), "{mode:?} {status}");
        }
    }
}

#[test]
fn an_image_request_is_forwarded_and_never_learned() {
    let up = Fake::start(oracle);
    let dir = tmp("image");
    let log = dir.join("capture.jsonl");
    let mut c = config(ServeMode::Serve, &up);
    c.capture = Some(log.clone());
    let srv = start(c).unwrap();
    let input = json!([{"role": "user", "content": [{"type": "input_text", "text": "Inspect the product in this photo. error"}, {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="}]}]);
    let image_q = json!([{"type": "predicate", "name": "match", "instructions": [{"type": "input_text", "text": "Is it the same product?"}, {"type": "input_image", "image_url": "https://example.com/a.png"}]}]);
    for _ in 0..60 {
        assert_eq!(post(&srv, &request(input.clone(), mixed())).h("x-understudy"), Some("lead"));
        assert_eq!(post(&srv, &request(json!("text error"), image_q.clone())).h("x-understudy"), Some("lead"));
    }
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert_eq!(up.calls(), 120);
    assert!(learners(&srv).is_empty(), "no learner for an image request: {:?}", learners(&srv));
    srv.stop();
    let lines: Vec<Value> = std::fs::read_to_string(&log).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 120);
    for e in &lines {
        assert_eq!(e["api"], "decisions");
        assert!(e["questions"].as_array().unwrap().iter().all(|q| q["opaque"] == true), "{e}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn refusals_are_not_learned() {
    let up = Fake::start(oracle);
    let srv = start(config(ServeMode::Shadow, &up)).unwrap();
    let qs = json!([
        {"type": "predicate", "name": "urgent", "instructions": "Is this support ticket urgent?"},
        {"type": "predicate", "name": "never", "instructions": "A question the lead will refuse."},
    ]);
    teach(&srv, 50, 7, &qs);
    let l = learners(&srv);
    assert_eq!(l.len(), 2, "{l:?}");
    assert!(l[0].1 >= 40, "the answered question learns: {l:?}");
    assert_eq!(l[1].1, 0, "the refused question learns none");
}

#[test]
fn the_capture_log_keeps_the_decisions_request_and_response() {
    let up = Fake::start(oracle);
    let dir = tmp("capture");
    let log = dir.join("capture.jsonl");
    let mut c = config(ServeMode::Shadow, &up);
    c.capture = Some(log.clone());
    c.capture_bodies = true;
    let srv = start(c).unwrap();
    let req = request(json!("checkout error"), mixed());
    let out = post(&srv, &req);
    assert!(srv.wait_idle(Duration::from_secs(5)));
    srv.stop();
    let lines: Vec<Value> = std::fs::read_to_string(&log).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 1);
    let e = &lines[0];
    assert_eq!((e["api"].as_str(), e["routed"].as_str(), e["status"].as_u64(), e["learning"].as_str()), (Some("decisions"), Some("lead"), Some(200), Some("learned")));
    assert_eq!(e["request"], serde_json::from_slice::<Value>(&req).unwrap(), "the request as the caller sent it");
    assert_eq!(e["response"], out.json(), "the response as the lead sent it");
    assert_eq!(e["usage"], json!({"input_tokens": 120, "cached_input_tokens": 20, "output_tokens": 0}));
    let names: Vec<&str> = e["questions"].as_array().unwrap().iter().map(|q| q["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["urgent", "#1", "severity"]);
    let leads: Vec<Value> = e["questions"].as_array().unwrap().iter().map(|q| q["lead"].clone()).collect();
    assert_eq!(leads, vec![json!("true"), json!("true"), json!("2")]);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn graduated_learners_survive_a_restart() {
    let up = Fake::start(oracle);
    let dir = tmp("restart");
    let mut c = config(ServeMode::Shadow, &up);
    c.snapshot_dir = Some(dir.join("s"));
    let srv = start(c).unwrap();
    teach(&srv, 220, 4, &mixed());
    assert!(learners(&srv).iter().all(|(s, _)| s == "graduated"), "{:?}", learners(&srv));
    srv.stop(); // saves
    let mut c = config(ServeMode::Serve, &up);
    c.snapshot_dir = Some(dir.join("s"));
    let srv = start(c).unwrap();
    assert!(srv.wait_idle(Duration::from_secs(10)), "the snapshot loads at startup");
    let calls = up.calls();
    let out = post(&srv, &request(json!("alpha error error beta error"), mixed()));
    assert_eq!((out.status, out.h("x-understudy")), (200, Some("local")), "{}", String::from_utf8_lossy(&out.body));
    check_local(&out.json(), true);
    assert_eq!(up.calls(), calls);
    drop(srv);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn decisions_routes_from_flags_and_the_config_file_and_mismatched_requests() {
    #[derive(Parser)]
    struct W {
        #[command(flatten)]
        a: ServeArgs,
    }
    let file = Config::parse(
        r#"
[leads.fw]
kind = "decisions"
url = "http://f.example/inference/v1/decisions"
route = "fw-*"

[leads.sys]
url = "http://s.example/v1/systemone"
route = "sys-*"
"#,
    )
    .unwrap();
    let w = W::parse_from(["x", "--decisions-route", "luna=http://d.example/v1/dec", "--route", "oa-*=http://o.example/v1/decisions/", "--lead-url", "https://api.openai.com/v1/decisions"]);
    let c = w.a.config_with(&file, 0.0, factory()).unwrap();
    let got: Vec<(&str, bool)> = c.routes.iter().map(|r| (r.pattern.as_str(), r.decisions)).collect();
    assert_eq!(got, vec![("oa-*", true), ("luna", true), ("fw-*", true), ("sys-*", false), ("*", true)]);
    let w = W::parse_from(["x", "--lead-url", "https://lead.example/v1/systemone"]);
    assert!(!w.a.config_with(&Config::default(), 0.0, factory()).unwrap().routes[0].decisions);

    // a Decisions request to a System One route, and a System One request to a Decisions route, are refused unsent
    let up = Fake::start(oracle);
    let mut c = config(ServeMode::Serve, &up);
    c.routes.push(Route { name: "sys".into(), pattern: "sys-*".into(), url: up.url().replace("decisions", "systemone"), bearer: None, chat: None, clef: None, decisions: false, tenant: None });
    let srv = start(c).unwrap();
    let out = post(&srv, &serde_json::to_vec(&json!({"model": "sys-1", "input": "x", "questions": mixed()})).unwrap());
    assert_eq!((out.status, out.json()["error"]["type"].as_str()), (400, Some("invalid_request")));
    let so = serde_json::to_vec(&json!({"model": MODEL, "state": "x", "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}}})).unwrap();
    let out = post_to(srv.addr, "/v1/systemone", &so, &[]);
    assert_eq!(out.status, 400);
    assert!(out.json()["error"]["message"].as_str().unwrap().contains("POST /v1/decisions"));
    assert_eq!(up.calls(), 0);
    // the alias path works too
    assert_eq!(post_to(srv.addr, "/decisions", &request(json!("x"), mixed()), &[]).status, 200);
    assert_eq!(up.calls(), 1);
}

#[test]
fn audits_of_local_answers_read_the_leads_decisions_answers() {
    let up = Fake::start(oracle);
    let dir = tmp("audit");
    let log = dir.join("capture.jsonl");
    let mut c = config(ServeMode::Serve, &up);
    c.capture = Some(log.clone());
    c.audit_rate = 1.0;
    let srv = start(c).unwrap();
    teach(&srv, 220, 5, &mixed());
    let mut r = Xoshiro::new(11);
    let mut local = 0;
    for _ in 0..20 {
        let t = ticket(&mut r, true);
        local += usize::from(post(&srv, &request(json!(t), mixed())).h("x-understudy") == Some("local"));
        assert!(srv.wait_idle(Duration::from_secs(10)));
    }
    assert!(local >= 10, "{local}/20");
    srv.stop();
    let audits: Vec<Value> = std::fs::read_to_string(&log).unwrap().lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).filter(|l| l["kind"] == "audit").collect();
    assert!(!audits.is_empty());
    for a in &audits {
        assert_eq!(a["learning"], "learned", "{a}");
        // the lead's ordered answers were read for every question (audits from teaching mix both kinds of ticket)
        let leads: Vec<Value> = a["questions"].as_array().unwrap().iter().map(|q| q["lead"].clone()).collect();
        assert!(leads == [json!("true"), json!("true"), json!("2")] || leads == [json!("false"), json!("false"), json!("0")], "{a}");
        assert!(a["questions"].as_array().unwrap().iter().all(|q| q["agree"] == true), "{a}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}
