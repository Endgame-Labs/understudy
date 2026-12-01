//! `GET /metrics`: the Prometheus text exposition format (version 0.0.4), rendered without a dependency, and the
//! lock-free pieces `serve` records into: fixed-bucket latency histograms, per-question counters, and each namespace's
//! cached learner view. Recording is atomic adds; rendering reads the atomics and the cached views and never takes a
//! namespace's learner lock.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

/// The content type of `GET /metrics`.
pub const CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Upper bounds of the latency buckets, in seconds (`+Inf` follows): from a local answer's sub-millisecond time to a
/// slow lead call.
pub const BUCKETS: [f64; 16] = [0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0];

/// The learner states, in the order they are reported.
pub const STATES: [&str; 4] = ["learning", "graduated", "demoted", "lead_only"];

/// A latency histogram with fixed buckets: one atomic count per bucket (not cumulative; rendering sums them), a count,
/// and a sum in nanoseconds.
#[derive(Default)]
pub struct Histogram {
    buckets: [AtomicU64; BUCKETS.len() + 1],
    count: AtomicU64,
    sum_nanos: AtomicU64,
}

impl Histogram {
    pub fn observe(&self, d: Duration) {
        let s = d.as_secs_f64();
        let i = BUCKETS.iter().position(|&b| s <= b).unwrap_or(BUCKETS.len());
        self.buckets[i].fetch_add(1, Relaxed);
        self.sum_nanos.fetch_add(u64::try_from(d.as_nanos()).unwrap_or(u64::MAX), Relaxed);
        self.count.fetch_add(1, Relaxed);
    }
}

/// Which way a request was answered.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Routed {
    Local,
    Lead,
}

impl Routed {
    pub fn name(self) -> &'static str {
        match self {
            Routed::Local => "local",
            Routed::Lead => "lead",
        }
    }
}

/// A pair of histograms, one per `Routed`.
#[derive(Default)]
pub struct Latency {
    pub local: Histogram,
    pub lead: Histogram,
}

impl Latency {
    pub fn get(&self, r: Routed) -> &Histogram {
        match r {
            Routed::Local => &self.local,
            Routed::Lead => &self.lead,
        }
    }
}

/// One question's (one learner's) series within a namespace.
pub struct QuestionMetrics {
    /// The name the question was first submitted under (`understudy_question_info`); empty until a request names it.
    pub name: Mutex<String>,
    pub qtype: String,
    pub local: AtomicU64,
    pub lead: AtomicU64,
    pub audits_agree: AtomicU64,
    pub audits_disagree: AtomicU64,
    /// Audits that did not enter the demotion window: stale (the fit changed after serving), or no fit to audit.
    pub audits_not_counted: AtomicU64,
    pub demotions: AtomicU64,
    pub latency: Latency,
}

/// A learner as the last refresh saw it.
#[derive(Clone, Debug)]
pub struct LearnerView {
    pub spec_hash: String,
    pub state: &'static str,
    pub examples: usize,
    pub qtype: String,
    /// `auto` with `--eval-labels`: the question's labeled-evaluation report (null otherwise).
    pub labels: serde_json::Value,
}

/// A namespace's metrics: its questions' series, and its learners as of the worker's last job, refit, or upgrade.
#[derive(Default)]
pub struct NsMetrics {
    questions: RwLock<HashMap<String, Arc<QuestionMetrics>>>,
    /// None until the namespace's learners are built.
    view: Mutex<Option<Vec<LearnerView>>>,
}

impl NsMetrics {
    /// The series of a question (by spec hash), created on first sight while the namespace tracks fewer than `cap`
    /// questions; None past the cap.
    pub fn question(&self, spec_hash: &str, name: &str, qtype: &str, cap: usize) -> Option<Arc<QuestionMetrics>> {
        if let Some(q) = self.questions.read().unwrap_or_else(|e| e.into_inner()).get(spec_hash) {
            if !name.is_empty() {
                let mut n = q.name.lock().unwrap_or_else(|e| e.into_inner());
                if n.is_empty() {
                    *n = name.to_string();
                }
            }
            return Some(q.clone());
        }
        let mut m = self.questions.write().unwrap_or_else(|e| e.into_inner());
        if let Some(q) = m.get(spec_hash) {
            return Some(q.clone());
        }
        if m.len() >= cap {
            return None;
        }
        let q = Arc::new(QuestionMetrics {
            name: Mutex::new(name.to_string()),
            qtype: qtype.to_string(),
            local: AtomicU64::new(0),
            lead: AtomicU64::new(0),
            audits_agree: AtomicU64::new(0),
            audits_disagree: AtomicU64::new(0),
            audits_not_counted: AtomicU64::new(0),
            demotions: AtomicU64::new(0),
            latency: Latency::default(),
        });
        m.insert(spec_hash.to_string(), q.clone());
        Some(q)
    }

    /// Replace the cached learner view. Returns how many learners entered `demoted` since the previous view (a learner
    /// seen for the first time is not a transition).
    pub fn set_view(&self, learners: Vec<LearnerView>, cap: usize) -> u64 {
        let mut v = self.view.lock().unwrap_or_else(|e| e.into_inner());
        let mut demoted = 0;
        if let Some(old) = v.as_ref() {
            let before: HashMap<&str, &str> = old.iter().map(|l| (l.spec_hash.as_str(), l.state)).collect();
            for l in &learners {
                if l.state == "demoted" && before.get(l.spec_hash.as_str()).is_some_and(|&s| s != "demoted") {
                    demoted += 1;
                    if let Some(q) = self.question(&l.spec_hash, "", &l.qtype, cap) {
                        q.demotions.fetch_add(1, Relaxed);
                    }
                }
            }
        }
        *v = Some(learners);
        demoted
    }

    /// The cached learner view (None until the namespace's learners are built).
    pub fn view(&self) -> Option<Vec<LearnerView>> {
        self.view.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn questions(&self) -> Vec<(String, Arc<QuestionMetrics>)> {
        let mut q: Vec<_> = self.questions.read().unwrap_or_else(|e| e.into_inner()).iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        q.sort_by(|a, b| a.0.cmp(&b.0));
        q
    }
}

/// A namespace's labels and state, as `GET /metrics` reports it.
pub struct NsSnapshot<'a> {
    pub route: &'a str,
    pub model: &'a str,
    /// The tenant hash (`--tenant-header`), empty without one.
    pub tenant: &'a str,
    pub error: bool,
    pub pending: u64,
    pub fit_version: u64,
    pub metrics: &'a NsMetrics,
}

/// Escape a label value: backslash, double quote, and line feed.
pub fn escape(v: &str) -> String {
    let mut s = String::with_capacity(v.len());
    for c in v.chars() {
        match c {
            '\\' => s.push_str("\\\\"),
            '"' => s.push_str("\\\""),
            '\n' => s.push_str("\\n"),
            c => s.push(c),
        }
    }
    s
}

/// A float as the exposition format writes it.
fn num(v: f64) -> String {
    if v.is_infinite() {
        if v > 0.0 { "+Inf".into() } else { "-Inf".into() }
    } else if v.is_nan() {
        "NaN".into()
    } else {
        format!("{v}")
    }
}

/// The text exposition being written: one `# HELP` and `# TYPE` per family, then its samples.
#[derive(Default)]
pub struct Exposition {
    out: String,
}

impl Exposition {
    pub fn family(&mut self, name: &str, kind: &str, help: &str) {
        let help = help.replace('\\', "\\\\").replace('\n', "\\n");
        let _ = writeln!(self.out, "# HELP {name} {help}\n# TYPE {name} {kind}");
    }

    pub fn sample(&mut self, name: &str, labels: &[(&str, &str)], value: f64) {
        self.out.push_str(name);
        if !labels.is_empty() {
            self.out.push('{');
            for (i, (k, v)) in labels.iter().enumerate() {
                if i > 0 {
                    self.out.push(',');
                }
                let _ = write!(self.out, "{k}=\"{}\"", escape(v));
            }
            self.out.push('}');
        }
        let _ = writeln!(self.out, " {}", num(value));
    }

    /// A histogram's cumulative `_bucket` samples (ending in `le="+Inf"`), `_sum` in seconds, and `_count`.
    pub fn histogram(&mut self, name: &str, labels: &[(&str, &str)], h: &Histogram) {
        let mut cum = 0u64;
        let bucket = format!("{name}_bucket");
        for (i, n) in h.buckets.iter().enumerate() {
            cum += n.load(Relaxed);
            let le = BUCKETS.get(i).map_or("+Inf".to_string(), |b| num(*b));
            let mut l = labels.to_vec();
            l.push(("le", &le));
            self.sample(&bucket, &l, cum as f64);
        }
        self.sample(&format!("{name}_sum"), labels, h.sum_nanos.load(Relaxed) as f64 / 1e9);
        // the count is the buckets' total, so `+Inf` and `_count` agree even while observations land
        self.sample(&format!("{name}_count"), labels, cum as f64);
    }

    pub fn finish(self) -> String {
        self.out
    }
}

/// The per-namespace and per-question families of `GET /metrics`: each family once, with every namespace's samples
/// under it. Every sample carries the namespace's `route`, `model`, and `tenant` labels.
pub fn render_namespaces(e: &mut Exposition, nss: &[NsSnapshot]) {
    fn family(e: &mut Exposition, nss: &[NsSnapshot], name: &str, kind: &str, help: &str, each: impl Fn(&mut Exposition, &NsSnapshot, &dyn Fn(&[(&str, &str)]) -> Vec<(String, String)>)) {
        e.family(name, kind, help);
        for n in nss {
            let labels = |extra: &[(&str, &str)]| -> Vec<(String, String)> {
                [("route", n.route), ("model", n.model), ("tenant", n.tenant)].iter().chain(extra).map(|(k, v)| (k.to_string(), v.to_string())).collect()
            };
            each(e, n, &labels);
        }
    }
    family(e, nss, "understudy_namespace_error", "gauge", "1 when the namespace's learners could not be built (it forwards everything), else 0.", |e, n, l| {
        put(e, "understudy_namespace_error", &l(&[]), if n.error { 1.0 } else { 0.0 })
    });
    family(e, nss, "understudy_namespace_pending", "gauge", "Learning jobs queued or being processed.", |e, n, l| put(e, "understudy_namespace_pending", &l(&[]), n.pending as f64));
    family(e, nss, "understudy_namespace_fit_version", "gauge", "Refits installed (and encoder upgrades) since the namespace was created.", |e, n, l| {
        put(e, "understudy_namespace_fit_version", &l(&[]), n.fit_version as f64)
    });
    family(e, nss, "understudy_learners", "gauge", "Learners by state, as of the namespace's last job, refit, or upgrade.", |e, n, l| {
        let view = n.metrics.view().unwrap_or_default();
        for s in STATES {
            put(e, "understudy_learners", &l(&[("state", s)]), view.iter().filter(|x| x.state == s).count() as f64);
        }
    });
    family(e, nss, "understudy_question_info", "gauge", "1 per question: its spec hash, the name it was first submitted under, and its type.", |e, n, l| {
        for (h, q) in n.metrics.questions() {
            let name = q.name.lock().unwrap_or_else(|e| e.into_inner()).clone();
            put(e, "understudy_question_info", &l(&[("question", &h), ("name", &name), ("type", &q.qtype)]), 1.0);
        }
    });
    family(e, nss, "understudy_question_state", "gauge", "1 for the question's learner state, 0 for the others.", |e, n, l| {
        for x in n.metrics.view().unwrap_or_default() {
            for s in STATES {
                put(e, "understudy_question_state", &l(&[("question", &x.spec_hash), ("state", s)]), if x.state == s { 1.0 } else { 0.0 });
            }
        }
    });
    family(e, nss, "understudy_question_examples", "gauge", "Examples the question's learner holds.", |e, n, l| {
        for x in n.metrics.view().unwrap_or_default() {
            put(e, "understudy_question_examples", &l(&[("question", &x.spec_hash)]), x.examples as f64);
        }
    });
    family(e, nss, "understudy_question_requests_total", "counter", "Requests that carried the question, by who answered them.", |e, n, l| {
        for (h, q) in n.metrics.questions() {
            put(e, "understudy_question_requests_total", &l(&[("question", &h), ("routed", "local")]), q.local.load(Relaxed) as f64);
            put(e, "understudy_question_requests_total", &l(&[("question", &h), ("routed", "lead")]), q.lead.load(Relaxed) as f64);
        }
    });
    family(e, nss, "understudy_question_audits_total", "counter", "Background audits of the question's local answers: agree and disagree entered the demotion window, not_counted did not (stale or unfitted).", |e, n, l| {
        for (h, q) in n.metrics.questions() {
            for (r, c) in [("agree", &q.audits_agree), ("disagree", &q.audits_disagree), ("not_counted", &q.audits_not_counted)] {
                put(e, "understudy_question_audits_total", &l(&[("question", &h), ("result", r)]), c.load(Relaxed) as f64);
            }
        }
    });
    family(e, nss, "understudy_question_demotions_total", "counter", "Times the question's learner entered the demoted state.", |e, n, l| {
        for (h, q) in n.metrics.questions() {
            put(e, "understudy_question_demotions_total", &l(&[("question", &h)]), q.demotions.load(Relaxed) as f64);
        }
    });
    family(e, nss, "understudy_question_request_duration_seconds", "histogram", "Time to the response of the requests that carried the question, by who answered them.", |e, n, l| {
        for (h, q) in n.metrics.questions() {
            for r in [Routed::Local, Routed::Lead] {
                let labels = l(&[("question", &h), ("routed", r.name())]);
                let refs: Vec<(&str, &str)> = labels.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
                e.histogram("understudy_question_request_duration_seconds", &refs, q.latency.get(r));
            }
        }
    });
}

fn put(e: &mut Exposition, name: &str, labels: &[(String, String)], v: f64) {
    let refs: Vec<(&str, &str)> = labels.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    e.sample(name, &refs, v);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_buckets_are_cumulative_and_end_in_inf() {
        let h = Histogram::default();
        h.observe(Duration::from_micros(300));
        h.observe(Duration::from_millis(3));
        h.observe(Duration::from_secs(120));
        let mut e = Exposition::default();
        e.family("x_seconds", "histogram", "test");
        e.histogram("x_seconds", &[("a", "q\"\\\n")], &h);
        let s = e.finish();
        assert!(s.contains("x_seconds_bucket{a=\"q\\\"\\\\\\n\",le=\"0.0005\"} 1\n"), "{s}");
        assert!(s.contains("le=\"0.005\"} 2\n"), "{s}");
        assert!(s.contains("le=\"60\"} 2\n"), "{s}");
        assert!(s.contains("le=\"+Inf\"} 3\n"), "{s}");
        assert!(s.contains("x_seconds_count{a=\"q\\\"\\\\\\n\"} 3\n"), "{s}");
        assert!(s.contains("x_seconds_sum{a=\"q\\\"\\\\\\n\"} 120.0033\n"), "{s}");
    }

    #[test]
    fn a_new_demotion_is_counted_once() {
        let m = NsMetrics::default();
        let v = |s: &'static str| vec![LearnerView { spec_hash: "h".into(), state: s, examples: 1, qtype: "noul".into(), labels: serde_json::Value::Null }];
        assert_eq!(m.set_view(v("demoted"), 8), 0, "first sight is not a transition");
        assert_eq!(m.set_view(v("graduated"), 8), 0);
        assert_eq!(m.set_view(v("demoted"), 8), 1);
        assert_eq!(m.set_view(v("demoted"), 8), 0);
        assert_eq!(m.question("h", "", "noul", 8).unwrap().demotions.load(Relaxed), 1);
    }
}
