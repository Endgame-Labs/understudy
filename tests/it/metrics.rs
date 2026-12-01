//! `GET /metrics`: the Prometheus text exposition format checked line by line, the listener key, the counters and
//! per-question series after real traffic (graduation, local answers, audits, and a demotion), and that neither
//! `GET /metrics` nor `GET /status` waits for, or reports, a namespace the worker holds.

use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Read;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use understudy::encoder::{Encoder, Featurizer, NoEncoder};
use understudy::proxy::{Proxy, Settings};
use understudy::serve::{ProxyFactory, Route, Server, ServeConfig, ServeMode, http, start};
use understudy::understudent::UnderstudentKind;

// ---- an exposition-format checker ----------------------------------------------------------------------------------

/// One sample: its metric name, labels, and value.
#[derive(Debug, Clone)]
struct Sample {
    name: String,
    labels: BTreeMap<String, String>,
    value: f64,
}

fn metric_name_ok(n: &str) -> bool {
    let mut c = n.chars();
    c.next().is_some_and(|f| f.is_ascii_alphabetic() || f == '_' || f == ':') && c.all(|x| x.is_ascii_alphanumeric() || x == '_' || x == ':')
}

fn label_name_ok(n: &str) -> bool {
    let mut c = n.chars();
    c.next().is_some_and(|f| f.is_ascii_alphabetic() || f == '_') && c.all(|x| x.is_ascii_alphanumeric() || x == '_') && !n.starts_with("__")
}

/// Parse `{a="x",b="y"}` (after the metric name) into labels and the rest of the line; label values may hold only the
/// escapes `\\`, `\"`, and `\n`.
fn parse_labels(s: &str) -> (BTreeMap<String, String>, &str) {
    let mut out = BTreeMap::new();
    let Some(mut rest) = s.strip_prefix('{') else { return (out, s) };
    loop {
        if let Some(r) = rest.strip_prefix('}') {
            return (out, r);
        }
        let eq = rest.find('=').unwrap_or_else(|| panic!("no '=' in labels: {s}"));
        let name = &rest[..eq];
        assert!(label_name_ok(name), "label name {name:?}: {s}");
        rest = rest[eq + 1..].strip_prefix('"').unwrap_or_else(|| panic!("unquoted label value: {s}"));
        let mut val = String::new();
        let mut chars = rest.char_indices();
        let end = loop {
            let (i, c) = chars.next().unwrap_or_else(|| panic!("unterminated label value: {s}"));
            match c {
                '"' => break i,
                '\\' => match chars.next().map(|(_, c)| c) {
                    Some('\\') => val.push('\\'),
                    Some('"') => val.push('"'),
                    Some('n') => val.push('\n'),
                    other => panic!("bad escape {other:?}: {s}"),
                },
                '\n' => panic!("raw line feed in a label value: {s}"),
                c => val.push(c),
            }
        };
        assert!(out.insert(name.to_string(), val).is_none(), "label {name} twice: {s}");
        rest = &rest[end + 1..];
        if let Some(r) = rest.strip_prefix(',') {
            rest = r;
        } else {
            assert!(rest.starts_with('}'), "labels not closed: {s}");
        }
    }
}

fn parse_value(v: &str) -> f64 {
    match v {
        "+Inf" => f64::INFINITY,
        "-Inf" => f64::NEG_INFINITY,
        "NaN" => f64::NAN,
        _ => v.parse().unwrap_or_else(|_| panic!("value {v:?}")),
    }
}

/// Check a whole exposition and return its samples. Checks: every line ends in a line feed; one `# HELP` and one
/// `# TYPE` per family, before its samples, with a known type; a family's samples are contiguous and belong to it (a
/// histogram's are `_bucket`, `_sum`, and `_count`; a counter's name ends in `_total`); names and labels are well formed;
/// no series appears twice; and every histogram series has increasing `le` bounds ending in `+Inf`, cumulative counts that
/// never decrease, a `+Inf` count equal to `_count`, and a `_sum`.
fn check(text: &str) -> Vec<Sample> {
    assert!(text.ends_with('\n'), "the exposition ends with a line feed");
    let mut types: HashMap<String, String> = HashMap::new();
    let mut helps: HashSet<String> = HashSet::new();
    let mut done: HashSet<String> = HashSet::new();
    let mut current: Option<String> = None;
    let mut seen: HashSet<String> = HashSet::new();
    let mut samples = vec![];
    for line in text.lines() {
        assert!(!line.is_empty(), "no blank lines");
        if let Some(rest) = line.strip_prefix("# HELP ") {
            let (name, help) = rest.split_once(' ').unwrap_or((rest, ""));
            assert!(metric_name_ok(name), "{line}");
            assert!(!help.is_empty(), "every family has help text: {line}");
            assert!(helps.insert(name.to_string()), "HELP twice: {line}");
            continue;
        }
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let (name, kind) = rest.split_once(' ').unwrap();
            assert!(metric_name_ok(name), "{line}");
            assert!(["counter", "gauge", "histogram", "summary", "untyped"].contains(&kind), "{line}");
            assert!(helps.contains(name), "HELP before TYPE: {line}");
            assert!(types.insert(name.to_string(), kind.to_string()).is_none(), "TYPE twice: {line}");
            if let Some(c) = current.replace(name.to_string()) {
                done.insert(c);
            }
            continue;
        }
        assert!(!line.starts_with('#'), "only HELP and TYPE comments: {line}");
        let name_end = line.find(['{', ' ']).unwrap_or_else(|| panic!("{line}"));
        let name = &line[..name_end];
        assert!(metric_name_ok(name), "metric name {name:?}");
        let (labels, rest) = parse_labels(&line[name_end..]);
        let value = parse_value(rest.strip_prefix(' ').unwrap_or_else(|| panic!("no value: {line}")));
        let fam = current.clone().unwrap_or_else(|| panic!("a sample before any TYPE: {line}"));
        let kind = &types[&fam];
        let belongs = match kind.as_str() {
            "histogram" => [format!("{fam}_bucket"), format!("{fam}_sum"), format!("{fam}_count")].contains(&name.to_string()),
            _ => name == fam,
        };
        assert!(belongs, "{name} under family {fam}");
        assert!(!done.contains(name), "{name}'s samples are not contiguous");
        if kind == "counter" {
            assert!(name.ends_with("_total"), "counter {name}");
            assert!(value >= 0.0, "{line}");
        }
        if name.ends_with("_bucket") {
            assert!(labels.contains_key("le"), "{line}");
        }
        assert!(seen.insert(format!("{name}{labels:?}")), "series twice: {line}");
        samples.push(Sample { name: name.to_string(), labels, value });
    }
    // histograms
    for (fam, kind) in &types {
        if kind != "histogram" {
            continue;
        }
        let mut series: BTreeMap<String, Vec<(f64, f64)>> = BTreeMap::new();
        for s in samples.iter().filter(|s| s.name == format!("{fam}_bucket")) {
            let mut l = s.labels.clone();
            let le = parse_value(&l.remove("le").unwrap());
            series.entry(format!("{l:?}")).or_default().push((le, s.value));
        }
        for (labels, b) in &series {
            assert!(b.windows(2).all(|w| w[0].0 < w[1].0), "{fam}{labels}: le increases");
            assert!(b.windows(2).all(|w| w[0].1 <= w[1].1), "{fam}{labels}: cumulative counts never decrease");
            assert_eq!(b.last().unwrap().0, f64::INFINITY, "{fam}{labels}: ends in +Inf");
            let count = samples.iter().find(|s| s.name == format!("{fam}_count") && format!("{:?}", s.labels) == *labels).unwrap_or_else(|| panic!("{fam}_count{labels}"));
            assert_eq!(count.value, b.last().unwrap().1, "{fam}{labels}: +Inf equals _count");
            assert!(samples.iter().any(|s| s.name == format!("{fam}_sum") && format!("{:?}", s.labels) == *labels), "{fam}_sum{labels}");
        }
    }
    samples
}

/// The value of the one sample named `name` whose labels include `with`.
fn value(samples: &[Sample], name: &str, with: &[(&str, &str)]) -> f64 {
    let m: Vec<&Sample> = samples.iter().filter(|s| s.name == name && with.iter().all(|(k, v)| s.labels.get(*k).map(String::as_str) == Some(*v))).collect();
    assert_eq!(m.len(), 1, "{name} {with:?}: {m:?}");
    m[0].value
}

#[test]
fn the_checker_rejects_malformed_expositions() {
    let ok = "# HELP a_total x\n# TYPE a_total counter\na_total{q=\"a\\\"b\\\\c\\nd\"} 1\n";
    assert_eq!(check(ok)[0].labels["q"], "a\"b\\c\nd");
    for bad in [
        "# HELP a_total x\n# TYPE a_total counter\na_total{q=\"a\\tb\"} 1\n",       // an unknown escape
        "# HELP a_total x\n# TYPE a_total counter\na_total 1\na_total 2\n",            // a series twice
        "# HELP 1a x\n# TYPE 1a gauge\n1a 1\n",                                         // a bad metric name
        "# HELP h x\n# TYPE h histogram\nh_bucket{le=\"1\"} 2\nh_bucket{le=\"+Inf\"} 1\nh_sum 1\nh_count 1\n", // decreasing buckets
        "# HELP h x\n# TYPE h histogram\nh_bucket{le=\"1\"} 1\nh_sum 1\nh_count 1\n",  // no +Inf
    ] {
        assert!(std::panic::catch_unwind(|| check(bad)).is_err(), "accepted: {bad}");
    }
}

// ---- a lead and a server --------------------------------------------------------------------------------------------

/// A System One lead: `noul` 0.95 when the state mentions "error", else 0.05; inverted while `flip` is set.
fn lead(flip: Arc<AtomicBool>) -> http::Listener {
    let handler: http::Handler = Arc::new(move |rq: http::Request| {
        let v: Value = serde_json::from_slice(&rq.body).unwrap_or(Value::Null);
        let err = v["state"].as_str().unwrap_or("").contains("error") != flip.load(Ordering::SeqCst);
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

const KEY: &str = "metrics-test-key";

fn server(lead: SocketAddr, tenant: bool) -> Server {
    let mut c = ServeConfig::new(factory());
    c.bind = "127.0.0.1:0".into();
    c.mode = ServeMode::Serve;
    c.routes = vec![Route { name: "lead".into(), pattern: "*".into(), url: format!("http://{lead}/v1/systemone"), bearer: Some("route-key".into()), chat: None, clef: None, decisions: false, tenant: None }];
    c.audit_rate = 1.0;
    c.max_audits = 64;
    c.audit_seed = Some(7);
    c.timeout = Duration::from_secs(10);
    c.listener_key = Some(KEY.into());
    if tenant {
        c.tenant_header = Some("x-tenant".into());
    }
    start(c).unwrap()
}

fn ask(addr: SocketAddr, state: &str, extra: &[(&str, &str)]) -> String {
    let body = json!({"model": "m-1", "state": state, "questions": {"failed": {"type": "noul", "instructions": "Is this tool output an error?", "criteria": {"true": "it reports an error", "false": "it does not"}}}});
    let mut rq = ureq::post(&format!("http://{addr}/v1/systemone")).set("x-understudy-key", KEY);
    for (k, v) in extra {
        rq = rq.set(k, v);
    }
    let r = rq.send_json(body).unwrap();
    assert_eq!(r.status(), 200);
    r.header("x-understudy").unwrap_or("").to_string()
}

fn get(addr: SocketAddr, path: &str, key: Option<&str>) -> (u16, String, String) {
    let mut rq = ureq::get(&format!("http://{addr}{path}"));
    if let Some(k) = key {
        rq = rq.set("x-understudy-key", k);
    }
    let r = match rq.call() {
        Ok(r) | Err(ureq::Error::Status(_, r)) => r,
        Err(e) => panic!("{e}"),
    };
    let (status, ct) = (r.status(), r.header("content-type").unwrap_or("").to_string());
    let mut s = String::new();
    r.into_reader().read_to_string(&mut s).unwrap();
    (status, ct, s)
}

fn metrics(addr: SocketAddr) -> Vec<Sample> {
    let (status, ct, body) = get(addr, "/metrics", Some(KEY));
    assert_eq!(status, 200);
    assert_eq!(ct, "text/plain; version=0.0.4; charset=utf-8");
    check(&body)
}

fn state(i: usize) -> String {
    format!("item {i} {}", if i % 3 == 0 { "error error error" } else { "fine fine fine" })
}

// ---- tests ----------------------------------------------------------------------------------------------------------

#[test]
fn metrics_count_coverage_audits_demotions_and_latency_per_question() {
    let flip = Arc::new(AtomicBool::new(false));
    let up = lead(flip.clone());
    let srv = server(up.addr, false);
    // the listener key guards /metrics as it guards /status
    assert_eq!(get(srv.addr, "/metrics", None).0, 401);
    assert_eq!(get(srv.addr, "/metrics", Some("wrong")).0, 401);
    // before any namespace: the global families, well formed
    let m = metrics(srv.addr);
    assert_eq!(value(&m, "understudy_requests_total", &[]), 0.0);
    assert_eq!(value(&m, "understudy_info", &[("mode", "serve")]), 1.0);

    // learn until the question graduates and answers locally
    let mut n = 0;
    let mut local = 0;
    while local < 30 {
        assert!(n < 400, "never answered locally");
        if ask(srv.addr, &state(n), &[]) == "local" {
            local += 1;
        }
        n += 1;
        assert!(srv.wait_idle(Duration::from_secs(30)));
    }
    let m = metrics(srv.addr);
    let q = m.iter().find(|s| s.name == "understudy_question_info").expect("one question").labels.clone();
    assert_eq!((q["name"].as_str(), q["type"].as_str(), q["route"].as_str(), q["model"].as_str(), q["tenant"].as_str()), ("failed", "noul", "lead", "m-1", ""));
    let h = q["question"].as_str();
    assert_eq!(value(&m, "understudy_requests_total", &[]), n as f64);
    assert_eq!(value(&m, "understudy_local_total", &[]), 30.0);
    assert_eq!(value(&m, "understudy_question_requests_total", &[("question", h), ("routed", "local")]), 30.0);
    assert_eq!(value(&m, "understudy_question_requests_total", &[("question", h), ("routed", "lead")]), (n - 30) as f64);
    assert_eq!(value(&m, "understudy_question_request_duration_seconds_count", &[("question", h), ("routed", "local")]), 30.0);
    assert_eq!(value(&m, "understudy_request_duration_seconds_count", &[("routed", "lead")]), (n - 30) as f64);
    assert_eq!(value(&m, "understudy_learners", &[("state", "graduated")]), 1.0);
    assert_eq!(value(&m, "understudy_question_state", &[("question", h), ("state", "graduated")]), 1.0);
    assert_eq!(value(&m, "understudy_question_state", &[("question", h), ("state", "demoted")]), 0.0);
    // every local answer was audited (--audit-rate 1), and the lead agreed
    let audits = value(&m, "understudy_audits_total", &[]);
    assert_eq!(audits, 30.0);
    let agree = value(&m, "understudy_question_audits_total", &[("question", h), ("result", "agree")]);
    let not_counted = value(&m, "understudy_question_audits_total", &[("question", h), ("result", "not_counted")]);
    assert_eq!(agree + not_counted, 30.0);
    assert_eq!(value(&m, "understudy_question_audits_total", &[("question", h), ("result", "disagree")]), 0.0);
    assert_eq!(value(&m, "understudy_demotions_total", &[]), 0.0);

    // the lead changes its mind: the audits disagree and the question is demoted
    flip.store(true, Ordering::SeqCst);
    let end = Instant::now() + Duration::from_secs(60);
    loop {
        ask(srv.addr, &state(n), &[]);
        n += 1;
        assert!(srv.wait_idle(Duration::from_secs(30)));
        if value(&metrics(srv.addr), "understudy_demotions_total", &[]) >= 1.0 {
            break;
        }
        assert!(Instant::now() < end && n < 2000, "never demoted");
    }
    let m = metrics(srv.addr);
    assert!(value(&m, "understudy_question_audits_total", &[("question", h), ("result", "disagree")]) > 0.0);
    assert_eq!(value(&m, "understudy_question_demotions_total", &[("question", h)]), value(&m, "understudy_demotions_total", &[]));
    assert_eq!(value(&m, "understudy_question_state", &[("question", h), ("state", "demoted")]), 1.0);
    assert_eq!(value(&m, "understudy_learners", &[("state", "demoted")]), 1.0);
    srv.stop();
}

#[test]
fn metrics_and_status_answer_while_the_worker_holds_the_namespace() {
    let up = lead(Arc::new(AtomicBool::new(false)));
    let srv = server(up.addr, true);
    for i in 0..60 {
        ask(srv.addr, &state(i), &[("x-tenant", "tenant a \"quoted\"")]);
    }
    assert!(srv.wait_idle(Duration::from_secs(30)));
    let addr = srv.addr;
    // hold the namespace's learner lock, as a job does, and read both endpoints meanwhile
    let (m, st, took) = srv
        .with_proxy("lead", "m-1", |_| {
            let t = Instant::now();
            let (status, _, body) = get(addr, "/metrics", Some(KEY));
            assert_eq!(status, 200);
            let (_, _, st) = get(addr, "/status", Some(KEY));
            (body, serde_json::from_str::<Value>(&st).unwrap(), t.elapsed())
        })
        .expect("the namespace exists");
    assert!(took < Duration::from_secs(2), "{took:?}");
    let m = check(&m);
    let learners = &st["namespaces"][0]["learners"];
    assert!(learners.is_array(), "never \"busy\": {st}");
    assert_eq!(learners[0]["examples"], json!(60), "{st}");
    assert_eq!(learners[0]["type"], json!("noul"), "{st}");
    // the tenant label is the tenant's hash, never the header's value
    let tenant = m.iter().find(|s| s.name == "understudy_learners").unwrap().labels["tenant"].clone();
    assert_eq!(tenant.len(), 16);
    assert!(tenant.chars().all(|c| c.is_ascii_hexdigit()), "{tenant}");
    assert_eq!(st["namespaces"][0]["identity"]["tenant"], json!(tenant));
    assert_eq!(value(&m, "understudy_question_examples", &[("tenant", &tenant)]), 60.0);
    srv.stop();
}
