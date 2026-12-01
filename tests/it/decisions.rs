//! `understudy serve` in front of an OpenAI Decisions lead, against a local fake `/v1/decisions` (no network, no paid
//! calls): the request bytes go upstream unchanged, learning reads the ordered answers, a graduated request is answered
//! locally in the Decisions shape, errors pass through, images and refusals are never learned, and snapshots survive a
//! restart. Every error class (4xx, 429 with `Retry-After`, 5xx, refusals, partial, malformed, and truncated answers) is
//! relayed as the lead sent it and teaches nothing. The response fixtures in `fixtures/decisions/` were recorded from the
//! real APIs (OpenAI's, and Fireworks' as `fireworks.*`, with `request_id` removed).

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

#[derive(Clone)]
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

/// A fake lead that answers like `oracle`, or with the reply set in its switch while one is set.
fn switched() -> (Fake, Arc<Mutex<Option<Reply>>>) {
    let switch: Arc<Mutex<Option<Reply>>> = Arc::new(Mutex::new(None));
    let sw = switch.clone();
    let up = Fake::start(move |s| sw.lock().unwrap().clone().unwrap_or_else(|| oracle(s)));
    (up, switch)
}

/// Example counts of the namespace's learners, in creation order.
fn examples(srv: &Server) -> Vec<usize> {
    learners(srv).into_iter().map(|(_, n)| n).collect()
}

/// One error class: the status, the headers the lead sends, and its body. The 400 is OpenAI's and the 422 Fireworks'
/// (both recorded); the rest follow OpenAI's documented `{"error": {message, type, param, code}}` shape, or none.
fn error_cases() -> Vec<(u16, Vec<(&'static str, &'static str)>, Vec<u8>)> {
    let json = ("content-type", "application/json");
    vec![
        (400, vec![json], include_bytes!("fixtures/decisions/invalid.response.json").to_vec()),
        (401, vec![json, ("www-authenticate", "Bearer")], br#"{"error":{"message":"Incorrect API key provided.","type":"invalid_request_error","param":null,"code":"invalid_api_key"}}"#.to_vec()),
        (403, vec![json], br#"{"error":{"message":"The project does not have access to this model.","type":"invalid_request_error","param":null,"code":"permission_denied"}}"#.to_vec()),
        (404, vec![json], br#"{"error":{"message":"The model does not exist or you do not have access to it.","type":"invalid_request_error","param":null,"code":"model_not_found"}}"#.to_vec()),
        (422, vec![json], include_bytes!("fixtures/decisions/fireworks.invalid.response.json").to_vec()),
        (
            429,
            vec![json, ("retry-after", "7"), ("x-ratelimit-remaining-requests", "0"), ("x-ratelimit-reset-requests", "7s")],
            br#"{"error":{"message":"Rate limit reached for requests.","type":"requests","param":null,"code":"rate_limit_exceeded"}}"#.to_vec(),
        ),
        (429, vec![json], br#"{"error":{"message":"You exceeded your current quota.","type":"insufficient_quota","param":null,"code":"insufficient_quota"}}"#.to_vec()),
        (500, vec![("content-type", "text/plain")], b"boom".to_vec()),
        (502, vec![("content-type", "text/html")], b"<html><body>502 Bad Gateway</body></html>".to_vec()),
        (503, vec![json, ("retry-after", "30")], br#"{"error":{"message":"The engine is currently overloaded.","type":"server_error","param":null,"code":null}}"#.to_vec()),
        (504, vec![], vec![]),
    ]
}

#[test]
fn every_error_class_is_relayed_unchanged_and_teaches_nothing() {
    for mode in [ServeMode::Shadow, ServeMode::Serve, ServeMode::Race] {
        let (up, switch) = switched();
        let srv = start(config(mode, &up)).unwrap();
        // before any answer (no namespace yet), then once the learners exist and have examples
        for warm in [false, true] {
            if warm {
                teach(&srv, 30, 8, &mixed());
            }
            let before = examples(&srv);
            assert_eq!(before.len(), if warm { 3 } else { 0 }, "{mode:?}");
            for (status, headers, body) in error_cases() {
                *switch.lock().unwrap() = Some(reply(status, &headers, body.clone()));
                let calls = up.calls();
                let out = post(&srv, &request(json!("checkout error error error"), mixed()));
                let ctx = format!("{mode:?} warm={warm} {status}");
                assert_eq!((out.status, out.h("x-understudy")), (status, Some("lead")), "{ctx}");
                assert_eq!(out.body, body, "{ctx}: the body is relayed byte for byte");
                for (k, v) in &headers {
                    assert_eq!(out.h(k), Some(*v), "{ctx}: {k} is relayed");
                }
                assert_eq!(up.calls(), calls + 1, "{ctx}: never retried");
                assert!(srv.wait_idle(Duration::from_secs(10)));
                assert_eq!(examples(&srv), before, "{ctx}: nothing is learned");
            }
            *switch.lock().unwrap() = None;
        }
        assert_eq!(srv.status()["upstream_errors"], 0, "{mode:?}: a lead's error status is a response, not an upstream error");
    }
}

#[test]
fn a_401_or_403_from_the_lead_is_relayed_and_the_caller_is_never_answered_locally() {
    // the route sends no key of its own: callers' keys go to the lead, which accepts only "Bearer good" until revoked
    let revoked = Arc::new(Mutex::new(false));
    let rv = revoked.clone();
    let up = Fake::start(move |s| {
        let auth = s.headers.iter().find(|(k, _)| k == "authorization").map(|(_, v)| v.as_str());
        match auth {
            Some("Bearer good") if !*rv.lock().unwrap() => oracle(s),
            Some("Bearer good") => reply(403, &[("content-type", "application/json")], &br#"{"error":{"message":"This key was revoked.","type":"invalid_request_error","param":null,"code":"permission_denied"}}"#[..]),
            _ => reply(401, &[("content-type", "application/json"), ("www-authenticate", "Bearer")], &br#"{"error":{"message":"Incorrect API key provided.","type":"invalid_request_error","param":null,"code":"invalid_api_key"}}"#[..]),
        }
    });
    let mut c = config(ServeMode::Serve, &up);
    c.routes[0].bearer = None;
    let srv = start(c).unwrap();
    let good = [("authorization", "Bearer good")];
    let mut r = Xoshiro::new(12);
    for i in 0..220 {
        let error = r.uniform() < 0.35;
        let out = post_to(srv.addr, "/v1/decisions", &request(json!(ticket(&mut r, error)), mixed()), &good);
        assert_eq!(out.status, 200);
        if i % 20 == 19 {
            assert!(srv.wait_idle(Duration::from_secs(30)));
        }
    }
    assert!(srv.wait_idle(Duration::from_secs(30)));
    assert!(learners(&srv).iter().all(|(s, _)| s == "graduated"), "{:?}", learners(&srv));
    let graduated = request(json!("alpha error error beta error"), mixed());
    assert_eq!(post_to(srv.addr, "/v1/decisions", &graduated, &good).h("x-understudy"), Some("local"), "the accepted caller is answered locally");
    let before = examples(&srv);
    // a bad key, or none, gets the lead's 401 as it was sent, never a local answer
    for extra in [&[("authorization", "Bearer stolen")][..], &[][..]] {
        let out = post_to(srv.addr, "/v1/decisions", &graduated, extra);
        assert_eq!((out.status, out.h("x-understudy"), out.h("www-authenticate")), (401, Some("lead"), Some("Bearer")), "{extra:?}");
        assert_eq!(out.json()["error"]["code"], "invalid_api_key");
    }
    // the lead revokes the good key: a forwarded request (a new question) gets its 403, and the caller loses local answers
    *revoked.lock().unwrap() = true;
    let mut qs = mixed();
    qs.as_array_mut().unwrap().push(json!({"type": "predicate", "name": "refund", "instructions": "Does the ticket mention a refund?"}));
    let out = post_to(srv.addr, "/v1/decisions", &request(json!("alpha error"), qs), &good);
    assert_eq!((out.status, out.h("x-understudy")), (403, Some("lead")));
    assert_eq!(out.json()["error"]["code"], "permission_denied");
    let out = post_to(srv.addr, "/v1/decisions", &graduated, &good);
    assert_eq!((out.status, out.h("x-understudy")), (403, Some("lead")), "a revoked caller is forwarded, and gets the lead's 403");
    assert!(srv.wait_idle(Duration::from_secs(10)));
    assert_eq!(examples(&srv)[..3], before[..], "the refusals teach nothing");
}

#[test]
fn partial_answers_teach_only_the_questions_they_answer() {
    // the lead answers the two named questions, in reverse order, and leaves out the unnamed one
    let up = Fake::start(|s| {
        let r = oracle(s);
        let mut v: Value = serde_json::from_slice(&r.body).unwrap();
        let a: Vec<Value> = v["answers"].as_array().unwrap().iter().rev().filter(|a| !a["name"].is_null()).cloned().collect();
        v["answers"] = json!(a);
        reply(200, &[("content-type", "application/json")], serde_json::to_vec(&v).unwrap())
    });
    let dir = tmp("partial");
    let log = dir.join("capture.jsonl");
    let mut c = config(ServeMode::Serve, &up);
    c.capture = Some(log.clone());
    let srv = start(c).unwrap();
    teach(&srv, 60, 9, &mixed());
    let n = examples(&srv);
    assert_eq!(n.len(), 3);
    assert!(n[0] >= 40 && n[2] == n[0], "the named questions are matched by name and learned: {n:?}");
    assert_eq!(n[1], 0, "the unanswered question learns nothing: {n:?}");
    // a request whose question set has an unanswered member is never answered locally
    let calls = up.calls();
    assert_eq!(post(&srv, &request(json!("ok ok ok alpha"), mixed())).h("x-understudy"), Some("lead"));
    assert_eq!(up.calls(), calls + 1);
    srv.stop();
    let last: Value = serde_json::from_str(std::fs::read_to_string(&log).unwrap().lines().last().unwrap()).unwrap();
    let leads: Vec<Value> = last["questions"].as_array().unwrap().iter().map(|q| q["lead"].clone()).collect();
    assert_eq!((leads[0].clone(), leads[1].clone(), leads[2].clone()), (json!("false"), Value::Null, json!("0")), "{last}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// 200 responses that are not usable Decisions answers to `mixed()`: each is relayed as it is and teaches nothing.
fn malformed_bodies() -> Vec<(&'static str, Vec<u8>)> {
    let full = oracle(&Seen { path: String::new(), body: request(json!("checkout error"), mixed()), headers: vec![] }).body;
    let answers = |a: Value| serde_json::to_vec(&json!({"model": MODEL, "answers": a, "usage": {"input_tokens": 9}})).unwrap();
    let refused = json!({"type": "refusal", "refusal": "The request was refused."});
    let named = |n: Value| {
        let mut r = refused.clone();
        r["name"] = n;
        r
    };
    vec![
        ("truncated JSON", full[..full.len() / 2].to_vec()),
        ("not JSON", b"<html>upstream maintenance</html>".to_vec()),
        ("empty", vec![]),
        ("null", b"null".to_vec()),
        ("an array", b"[]".to_vec()),
        ("no answers", br#"{"model":"gpt-6-luna","usage":{}}"#.to_vec()),
        ("null answers", answers(Value::Null)),
        ("answers as an object", answers(json!({"urgent": {"type": "noul", "noul": 0.95}, "#1": {"type": "choice", "choice": "true"}, "severity": "2"}))),
        ("an error body with 200", br#"{"error":{"message":"internal","type":"server_error"}}"#.to_vec()),
        ("all refused", answers(json!([named(json!("urgent")), named(Value::Null), named(json!("severity"))]))),
        ("answers as strings", answers(json!(["yes", "true", "2"]))),
        ("every answer of the wrong type", answers(json!([{"type": "choice", "name": "urgent", "choice": true}, {"type": "predicate", "name": null, "probability": 0.9}, {"type": "predicate", "name": "severity", "probability": 0.9}]))),
        (
            "wrong value types",
            answers(json!([
                {"type": "predicate", "name": "urgent", "probability": "0.95"},
                {"type": "choice", "name": null, "choice": "yes"},
                {"type": "score", "name": "severity", "score": "high"},
            ])),
        ),
        (
            "values out of range",
            answers(json!([
                {"type": "predicate", "name": "urgent", "probability": 1.7},
                {"type": "choice", "name": null, "choice": true, "probabilities": [{"value": true, "probability": 2.0}, {"value": false, "probability": -1.0}]},
                {"type": "score", "name": "severity", "score": 7.0},
            ])),
        ),
        (
            "a choice and a level the questions do not have",
            answers(json!([
                {"type": "predicate", "name": "urgent", "probability": null},
                {"type": "choice", "name": null, "choice": "maybe", "probabilities": [{"value": true, "probability": 0.5}, {"value": false, "probability": 0.5}]},
                {"type": "score", "name": "severity", "score": -2.0, "probabilities": [{"value": 5, "probability": 1.0}]},
            ])),
        ),
    ]
}

#[test]
fn malformed_answers_are_relayed_unchanged_and_teach_nothing() {
    for (what, body) in malformed_bodies() {
        let b = body.clone();
        let up = Fake::start(move |_| reply(200, &[("content-type", "application/json")], b.clone()));
        let srv = start(config(ServeMode::Shadow, &up)).unwrap();
        let out = post(&srv, &request(json!("checkout error error error"), mixed()));
        assert_eq!((out.status, out.h("x-understudy")), (200, Some("lead")), "{what}");
        assert_eq!(out.body, body, "{what}: relayed byte for byte");
        assert!(srv.wait_idle(Duration::from_secs(10)));
        assert!(examples(&srv).iter().all(|&n| n == 0), "{what}: {:?}", learners(&srv));
    }
}

#[test]
fn audits_that_get_an_error_or_a_malformed_answer_teach_nothing() {
    let (up, switch) = switched();
    let mut c = config(ServeMode::Serve, &up);
    c.audit_rate = 1.0;
    let srv = start(c).unwrap();
    teach(&srv, 220, 13, &mixed());
    assert!(learners(&srv).iter().all(|(s, _)| s == "graduated"), "{:?}", learners(&srv));
    let mut bad: Vec<(String, Reply)> = error_cases().into_iter().map(|(s, h, b)| (s.to_string(), reply(s, &h, b))).collect();
    bad.extend(malformed_bodies().into_iter().map(|(w, b)| (w.to_string(), reply(200, &[("content-type", "application/json")], b))));
    let mut r = Xoshiro::new(14);
    let mut local = 0;
    for (what, rep) in bad {
        *switch.lock().unwrap() = Some(rep);
        let before = examples(&srv);
        let out = post(&srv, &request(json!(ticket(&mut r, true)), mixed()));
        assert!(srv.wait_idle(Duration::from_secs(10)));
        if out.h("x-understudy") == Some("local") {
            local += 1;
            assert_eq!(out.status, 200, "{what}");
            assert_eq!(examples(&srv), before, "{what}: the audit teaches nothing");
        }
    }
    assert!(local >= 15, "most requests are answered locally and audited: {local}");
}

/// A lead that reads the request, then sends a 200 whose body ends before its `Content-Length` and closes.
fn cut_off_lead(seen: Arc<Mutex<usize>>) -> SocketAddr {
    use std::io::Write;
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    std::thread::spawn(move || {
        for s in l.incoming() {
            let Ok(mut s) = s else { continue };
            *seen.lock().unwrap() += 1;
            let mut buf = vec![];
            let mut chunk = [0u8; 4096];
            // the headers, then as many body bytes as their Content-Length says
            loop {
                let n = s.read(&mut chunk).unwrap_or(0);
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&buf[..end]).to_ascii_lowercase();
                    let len: usize = head.lines().find_map(|l| l.strip_prefix("content-length:")).and_then(|v| v.trim().parse().ok()).unwrap_or(0);
                    if buf.len() >= end + 4 + len {
                        break;
                    }
                }
            }
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 400\r\nconnection: close\r\n\r\n{\"model\":\"gpt-6-luna\",\"answers\":[{\"type\":\"predicate\"");
            let _ = s.flush();
        }
    });
    addr
}

#[test]
fn a_response_cut_off_in_transit_is_a_502_and_teaches_nothing() {
    for mode in [ServeMode::Shadow, ServeMode::Serve, ServeMode::Race] {
        let seen = Arc::new(Mutex::new(0));
        let addr = cut_off_lead(seen.clone());
        let mut c = ServeConfig::new(factory());
        c.bind = "127.0.0.1:0".into();
        c.mode = mode;
        c.routes = vec![route(&format!("http://{addr}/v1/decisions"))];
        c.timeout = Duration::from_secs(10);
        let srv = start(c).unwrap();
        let out = post(&srv, &request(json!("checkout error"), mixed()));
        assert_eq!((out.status, out.h("x-understudy")), (502, Some("error")), "{mode:?}: {}", String::from_utf8_lossy(&out.body));
        assert_eq!(out.json()["error"]["type"], "upstream_unreachable", "{mode:?}");
        assert!(srv.wait_idle(Duration::from_secs(10)));
        assert_eq!(*seen.lock().unwrap(), 1, "{mode:?}: never retried");
        assert!(learners(&srv).is_empty(), "{mode:?}");
        assert_eq!(srv.status()["upstream_errors"], 1, "{mode:?}");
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
