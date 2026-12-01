//! `understudy demo`: try Understudy with no lead account. A built-in demo lead answers System One requests from the
//! recorded answers bundled with the binary (the synthetic `output_kind` dataset in `data/`, answered by Rune), and a
//! sender plays the dataset's 600 states through a proxy, in order, as a caller would.
//!
//! `demo run` does all three in one process: the demo lead on a free loopback port, `serve` in front of it with the
//! `keywords` understudent, and the traffic, with progress and a summary. `demo lead` and `demo send` run the two ends
//! on their own, so a real `understudy serve` can sit between them.

use crate::encoder::{Encoder, Featurizer, NoEncoder, state_hash};
use crate::proxy::{Proxy, Settings};
use crate::serve::{self, ProxyFactory, Route, ServeConfig, ServeMode, http};
use crate::understudent::UnderstudentKind;
use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::io::Read;
use std::sync::Arc;
use std::time::{Duration, Instant};

const QUESTION: &str = include_str!("../data/output_kind/question.json");
const ITEMS: &str = include_str!("../data/output_kind/items.jsonl");
const LEAD: &str = include_str!("../data/output_kind/lead.rune.jsonl");

/// The model name the demo's requests carry.
pub const MODEL: &str = "demo-lead";
/// The question's name in the demo's requests.
pub const NAME: &str = "output_kind";

/// The bundled dataset: the question, the states in order with their ground truth, and the lead's recorded answers.
pub struct Dataset {
    /// The System One question spec (`type`, `instructions`, `criteria`).
    pub question: Value,
    pub options: Vec<String>,
    /// `(state, ground-truth label)`, in stream order.
    pub items: Vec<(Value, usize)>,
    /// The lead's recorded answer and label, by state hash.
    pub answers: HashMap<String, (Value, usize)>,
}

impl Dataset {
    pub fn bundled() -> Result<Dataset> {
        let q: Value = serde_json::from_str(QUESTION).context("the bundled question")?;
        let options: Vec<String> = serde_json::from_value(q["options"].clone()).context("the bundled options")?;
        // the lead's answers by item id, then keyed by the state's hash as `serve` computes it
        let mut by_id: HashMap<String, (Value, usize)> = HashMap::new();
        for line in LEAD.lines().filter(|l| !l.trim().is_empty()) {
            let v: Value = serde_json::from_str(line).context("a bundled lead answer")?;
            let (Some(id), Some(label)) = (v["id"].as_str(), v["label"].as_u64()) else { bail!("a bundled lead answer without id or label") };
            by_id.insert(id.to_string(), (v["answer"].clone(), label as usize));
        }
        let (mut items, mut answers) = (vec![], HashMap::new());
        for line in ITEMS.lines().filter(|l| !l.trim().is_empty()) {
            let v: Value = serde_json::from_str(line).context("a bundled item")?;
            let truth = v["truth"].as_u64().ok_or_else(|| anyhow!("a bundled item without truth"))? as usize;
            let a = v["id"].as_str().and_then(|id| by_id.remove(id)).ok_or_else(|| anyhow!("a bundled item without a lead answer"))?;
            answers.insert(state_hash(&v["state"]), a);
            items.push((v["state"].clone(), truth));
        }
        Ok(Dataset { question: q["question"].clone(), options, items, answers })
    }

    /// The System One request for one state.
    pub fn request(&self, state: &Value) -> Value {
        json!({"model": MODEL, "questions": {NAME: self.question}, "state": state})
    }
}

/// Start the demo lead on `bind`: `POST /v1/systemone` answers every question of a request with the recorded answer for
/// its state, and a state the dataset does not hold gets a 404.
pub fn lead(bind: &str) -> Result<http::Listener> {
    let ds = Arc::new(Dataset::bundled()?);
    let handler: http::Handler = Arc::new(move |rq: http::Request| {
        let json = |status: u16, body: Value| http::Response { status, headers: vec![("content-type".into(), "application/json".into())], body: serde_json::to_vec(&body).unwrap_or_default(), stream: None };
        if rq.method != "POST" || !matches!(rq.target.split('?').next(), Some("/v1/systemone" | "/systemone")) {
            return (json(404, json!({"error": {"type": "not_found", "message": "the demo lead serves POST /v1/systemone"}})), None);
        }
        let Ok(req) = serde_json::from_slice::<Value>(&rq.body) else {
            return (json(400, json!({"error": {"type": "invalid_request", "message": "the body is not JSON"}})), None);
        };
        let Some((answer, _)) = ds.answers.get(&state_hash(&req["state"])) else {
            return (json(404, json!({"error": {"type": "unknown_state", "message": "the demo lead knows only the states of the bundled output_kind dataset"}})), None);
        };
        let answers: Map<String, Value> = req["questions"].as_object().into_iter().flatten().map(|(name, _)| (name.clone(), answer.clone())).collect();
        let model = req["model"].as_str().unwrap_or(MODEL);
        (json(200, json!({"model": model, "answers": answers, "usage": {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}})), None)
    });
    http::listen(bind, 64, http::Limits::new(16 << 20), handler).map_err(|e| anyhow!("binding {bind}: {e}"))
}

/// What a demo stream did.
#[derive(Debug, Default, Clone)]
pub struct Summary {
    pub sent: usize,
    pub local: usize,
    pub lead: usize,
    pub errors: usize,
    /// The 1-based number of the first request answered locally.
    pub first_local: Option<usize>,
    /// Local answers that equal the lead's recorded answer.
    pub local_agree: usize,
    /// Answers (local or lead) that equal the ground truth, and the lead's own, over the same requests.
    pub correct: usize,
    pub lead_correct: usize,
}

/// Send the first `n` states (all with `None`) to the proxy at `base` (`http://HOST:PORT`), in order, and count what
/// answered. `progress` is called after every request.
pub fn send(base: &str, n: Option<usize>, headers: &[(String, String)], progress: impl FnMut(&Summary)) -> Result<Summary> {
    send_at(base, n, headers, None, progress)
}

/// `send`, at most `rate` requests per second (None: each as soon as the previous one is answered).
pub fn send_at(base: &str, n: Option<usize>, headers: &[(String, String)], rate: Option<f64>, mut progress: impl FnMut(&Summary)) -> Result<Summary> {
    let ds = Dataset::bundled()?;
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(30)).build();
    let url = format!("{}/v1/systemone", base.trim_end_matches('/'));
    let mut s = Summary::default();
    let t0 = Instant::now();
    for (i, (state, truth)) in ds.items.iter().take(n.unwrap_or(usize::MAX)).enumerate() {
        if let Some(r) = rate.filter(|r| *r > 0.0) {
            let due = t0 + Duration::from_secs_f64(i as f64 / r);
            std::thread::sleep(due.saturating_duration_since(Instant::now()));
        }
        let mut rq = agent.post(&url).set("content-type", "application/json");
        for (k, v) in headers {
            rq = rq.set(k, v);
        }
        let resp = match rq.send_json(ds.request(state)) {
            Ok(r) | Err(ureq::Error::Status(_, r)) => r,
            Err(e) => return Err(anyhow!("{url}: {e}")),
        };
        s.sent += 1;
        let local = resp.header("x-understudy") == Some("local");
        let status = resp.status();
        let mut body = String::new();
        resp.into_reader().take(16 << 20).read_to_string(&mut body)?;
        let label = serde_json::from_str::<Value>(&body).ok().and_then(|v| v["answers"][NAME]["choice"].as_str().and_then(|c| ds.options.iter().position(|o| o == c)));
        let lead_label = ds.answers.get(&state_hash(state)).map(|a| a.1);
        match (status, label) {
            (200, Some(l)) => {
                if local {
                    s.local += 1;
                    s.first_local.get_or_insert(s.sent);
                    s.local_agree += usize::from(Some(l) == lead_label);
                } else {
                    s.lead += 1;
                }
                s.correct += usize::from(l == *truth);
            }
            _ => s.errors += 1,
        }
        s.lead_correct += usize::from(lead_label == Some(*truth));
        progress(&s);
    }
    Ok(s)
}

/// The seed of the demo's audit draws.
const DEMO_SEED: u64 = 20261201;

/// The demo's proxy: `serve` mode in memory (no snapshots, no capture log) with the `keywords` understudent and the
/// default graduation settings, forwarding every model to the lead at `lead_url`.
pub fn serve_config(bind: &str, lead_url: &str) -> Result<ServeConfig> {
    let factory: ProxyFactory = Arc::new(|_, lead| {
        let enc: Arc<dyn Encoder> = Arc::new(NoEncoder);
        let mut s = Settings::default();
        s.fit.understudent = UnderstudentKind::Keywords;
        let fz = Featurizer::for_understudent(UnderstudentKind::Keywords, None, None, None, enc.hidden())?;
        Ok(Proxy::new(s, fz, enc, Some(lead)))
    });
    let mut c = ServeConfig::new(factory);
    c.bind = bind.to_string();
    c.mode = ServeMode::Serve;
    // the same audits on every run, so `demo run` prints the same result every time
    c.audit_seed = Some(DEMO_SEED);
    c.routes = vec![Route { name: "demo".into(), pattern: "*".into(), url: lead_url.to_string(), bearer: None, chat: None, clef: None, tenant: None, decisions: false }];
    Ok(c)
}

fn line(s: &Summary) -> String {
    format!("{:>3} requests: {:>3} answered by the lead, {:>3} locally", s.sent, s.lead, s.local)
}

/// `understudy demo run`: the demo lead, `serve` in front of it, and the bundled traffic, with progress on stderr and a
/// summary. With `keep`, the proxy keeps running afterwards (until SIGINT or SIGTERM) so it can be tried by hand.
pub fn run(bind: &str, n: Option<usize>, keep: bool) -> Result<Summary> {
    let lead = lead("127.0.0.1:0")?;
    let lead_url = format!("http://{}/v1/systemone", lead.addr);
    let srv = serve::start(serve_config(bind, &lead_url)?)?;
    let base = format!("http://{}", srv.addr);
    eprintln!("understudy demo: the demo lead (recorded answers for \"{}\") is on {lead_url}", Dataset::bundled()?.question["instructions"].as_str().unwrap_or(NAME));
    eprintln!("understudy demo: understudy serve, with the keywords understudent, is on {base}/v1/systemone");
    eprintln!("understudy demo: sending the 600 bundled states in order, as a caller would; each answer carries x-understudy: lead or local");
    let t0 = Instant::now();
    let mut announced = false;
    let s = send(&base, n, &[], |s| {
        if s.local > 0 && !announced {
            announced = true;
            eprintln!("understudy demo: request {} was answered locally: the question graduated", s.first_local.unwrap_or(0));
        }
        if s.sent % 50 == 0 {
            eprintln!("understudy demo: {}", line(s));
        }
        // every answer is learned (and any refit installed) before the next request, so the result does not depend on
        // how fast this machine learns: the same on every run
        srv.wait_idle(Duration::from_secs(30));
    })?;
    srv.wait_idle(Duration::from_secs(30));
    eprintln!("understudy demo: done in {:.1} s: {}", t0.elapsed().as_secs_f64(), line(&s));
    println!("{}", serde_json::to_string_pretty(&summary_json(&s))?);
    if keep {
        let st = Dataset::bundled()?.items.first().map(|i| i.0.clone()).unwrap_or(Value::Null);
        eprintln!("understudy demo: still running; try it (Ctrl-C to stop):");
        eprintln!("  curl -si {base}/v1/systemone -H 'content-type: application/json' -d '{}'", Dataset::bundled()?.request(&st));
        eprintln!("  curl -s {base}/status");
        let mut signals = signal_hook::iterator::Signals::new([signal_hook::consts::SIGINT, signal_hook::consts::SIGTERM])?;
        signals.forever().next();
    }
    srv.stop();
    drop(lead);
    Ok(s)
}

/// The summary `demo run` and `demo send` print.
pub fn summary_json(s: &Summary) -> Value {
    let pct = |a: usize, b: usize| if b == 0 { Value::Null } else { json!((a as f64 * 1000.0 / b as f64).round() / 10.0) };
    json!({
        "requests": s.sent, "answered_by_lead": s.lead, "answered_locally": s.local, "errors": s.errors,
        "first_local_request": s.first_local,
        "local_share_pct": pct(s.local, s.sent),
        "local_agreement_with_lead_pct": pct(s.local_agree, s.local),
        "accuracy_vs_ground_truth_pct": pct(s.correct, s.sent),
        "lead_only_accuracy_vs_ground_truth_pct": pct(s.lead_correct, s.sent),
    })
}
