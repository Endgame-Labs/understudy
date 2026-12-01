//! `understudy serve`: a drop-in `POST /v1/systemone` HTTP proxy (SPEC.md, "serve").
//!
//! The hot path is a small thread-per-connection HTTP/1.1 server over `std::net` (`http` below: keep-alive, chunked
//! request bodies, `Expect: 100-continue`; `tiny_http` was tried and starves new connections behind idle keep-alive
//! ones, which is exactly how a client with a pool of keep-alive connections behaves). A request is parsed only to route it by `model` and (for the
//! capture log and `serve` mode) to read its questions; the ORIGINAL bytes go to the upstream and the upstream's
//! status, body bytes, content type and `Retry-After` come back unchanged. Learning never runs on that path: every
//! successful lead answer becomes a job on a bounded queue (dropped and counted when it is full), and one worker
//! thread per upstream/model namespace owns that namespace's `Proxy` (its own mutex, its own snapshot directory), so
//! a refit of one namespace stalls neither the HTTP threads nor the other namespaces.
//!
//! Modes: `forward` (pass-through and capture), `shadow` (forward, learn, log what the understudent would have said)
//! and `serve` (answer locally when every question is graduated and eligible, else forward as in shadow).
//!
//! Learner identity is `namespace + question spec`: a learner is named by its spec hash and the request's own
//! names are kept apart (`QInfo::name`), so `answers` keys always match the submitted names exactly, identical
//! specs under different names share one learner, and a question the learners don't parse (an unknown `type`) is
//! opaque: forwarded, never learned.

use crate::encoder::state_hash;
use crate::chat::{self, ChatError, ChatSpec};
use crate::clef::{self, ClefError, ClefSpec};
use crate::config::{self, Config, LeadKind};
use crate::decisions;
use crate::lead::Lead;
use crate::policy::{Policy, PolicyFile};
use crate::proxy::Proxy;
use crate::question::{Question, hex};
use crate::metrics::Routed;
use crate::understudent::Pred;
use anyhow::{Context, Result, anyhow, bail};
use clap::{Args, ValueEnum};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, RandomState};
use std::io::Read;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, TryLockError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ServeMode {
    /// Pure pass-through plus capture.
    Forward,
    /// Forward everything and return the lead's response; learn from it and log the understudent's would-be answers.
    Shadow,
    /// Answer locally when every question is graduated and eligible; otherwise forward as in shadow.
    Serve,
    /// Send every request to the lead at once and compute the local answer in parallel; the first usable one wins.
    Race,
}

impl ServeMode {
    pub fn name(self) -> &'static str {
        match self {
            ServeMode::Forward => "forward",
            ServeMode::Shadow => "shadow",
            ServeMode::Serve => "serve",
            ServeMode::Race => "race",
        }
    }
}

/// The command-line half of the configuration (the understudent flags come from `main.rs`'s `UnderstudentOpts`).
#[derive(Args, Clone, Debug)]
pub struct ServeArgs {
    /// Address to listen on.
    #[arg(long, default_value = "127.0.0.1:8787")]
    pub bind: String,
    /// serve (the default), shadow, forward, or race.
    #[arg(long, value_enum, default_value = "serve")]
    pub mode: ServeMode,
    /// An extra System One route `MODEL=URL`; MODEL is an exact model name or a prefix ending in `*`. Repeatable;
    /// tried before the routes from the lead config file.
    #[arg(long = "route", value_name = "MODEL=URL")]
    pub routes: Vec<String>,
    /// An extra chat route `MODEL=URL`: callers still speak System One, and understudy turns each request (and each
    /// audit) into OpenAI-compatible chat calls to URL (a base URL or the full /chat/completions URL), sending
    /// the request's model. Repeatable. For a different upstream model, or tuning, use a `kind = "chat"` lead in the
    /// config file.
    #[arg(long = "chat-route", value_name = "MODEL=URL")]
    pub chat_routes: Vec<String>,
    /// A Cloudflare Clef route for the request models matching MODEL (an exact name or a prefix ending in `*`, such as
    /// `clef*` for clef and clef-flash; `@cf/cloudflare/<model>` names match too). Callers send System One;
    /// understudy calls `$CLOUDFLARE_API_BASE` (default https://api.cloudflare.com) at
    /// `/client/v4/accounts/$CLOUDFLARE_ACCOUNT_ID/ai/run/@cf/cloudflare/<model>` and returns the unwrapped result. The
    /// bearer token is `$CLOUDFLARE_API_TOKEN` when set (or `--route-key-env`), else the caller's `Authorization`.
    /// Repeatable. For an `account` or `base` in a file, use a `kind = "clef"` lead.
    #[arg(long = "clef-route", value_name = "MODEL")]
    pub clef_routes: Vec<String>,
    /// An extra OpenAI Decisions route `MODEL=URL` (URL the lead's `/v1/decisions` endpoint): callers send native
    /// Decisions requests to `POST /v1/decisions`, the bytes go to URL unchanged, and understudy learns from the ordered
    /// answers. Repeatable. A `--route` or `--lead-url` whose URL ends in `/decisions` is a Decisions route too.
    #[arg(long = "decisions-route", value_name = "MODEL=URL")]
    pub decisions_routes: Vec<String>,
    /// Send `Authorization: Bearer $ENV` upstream for a route: `NAME_OR_MODEL=ENV_VAR` (the NAME is a lead's name in
    /// the config file). The key is read from the environment only, never from a file or argv; an unset variable is an
    /// error, and an empty one or `implicit` means no key. Without a key, the client's own `Authorization` header is
    /// forwarded (audits included).
    #[arg(long = "route-key-env", value_name = "ROUTE=ENV_VAR")]
    pub route_key_env: Vec<String>,
    /// A catch-all System One lead for any model, such as `https://their-lead/v1/systemone` (an OpenAI Decisions lead
    /// when the path ends in `/decisions`); needs no config file. Routes from the config file and `--route` are tried
    /// first. The caller's `Authorization` header goes to it unless a route key is set (`--route-key-env lead=VAR`).
    #[arg(long, value_name = "URL")]
    pub lead_url: Option<String>,
    /// Ignore the routes of the lead config file (use --route, --chat-route and --lead-url only).
    #[arg(long)]
    pub no_default_routes: bool,
    /// Persist each upstream/model's learners (one snapshot per namespace) under this directory, and reload them at
    /// the next start.
    #[arg(long, default_value = "understudy-snapshots")]
    pub snapshot_dir: Option<PathBuf>,
    /// Keep learning in memory only (nothing is saved or reloaded).
    #[arg(long)]
    pub no_snapshots: bool,
    /// Do not download the embedding model in the background (`--understudent auto` then races the model-free designs
    /// until you run `understudy model fetch`).
    #[arg(long)]
    pub no_model_download: bool,
    /// The capture log (JSONL, one line per request).
    #[arg(long, default_value = "understudy-capture.jsonl")]
    pub capture: PathBuf,
    /// Write no capture log.
    #[arg(long)]
    pub no_capture: bool,
    /// Put the full request and response bodies in the capture log (for building replay datasets).
    #[arg(long)]
    pub capture_bodies: bool,
    /// Rotate the capture log before a record would take it past this many MiB: FILE becomes FILE.1 (FILE.1 becomes
    /// FILE.2, and so on) and a new FILE starts. A record is never split. Off by default.
    #[arg(long, value_name = "MIB")]
    pub capture_max_mib: Option<u64>,
    /// Rotated capture segments kept (FILE.1 to FILE.K) with --capture-max-mib; older ones are removed. 0 keeps none.
    #[arg(long, value_name = "K", default_value_t = 5, requires = "capture_max_mib")]
    pub capture_keep: usize,
    /// Most concurrent client connections (one thread each); further ones get a 503.
    #[arg(long, default_value_t = 512)]
    pub max_conns: usize,
    /// Learning queue length per namespace; when full, jobs are dropped (and counted), never waited for.
    #[arg(long, default_value_t = 1024)]
    pub queue: usize,
    /// Upstream request timeout in seconds. The proxy never retries: callers do.
    #[arg(long, default_value_t = 120)]
    pub timeout_secs: u64,
    /// Save snapshots every this many learned requests (and when a worker has been idle).
    #[arg(long, default_value_t = 200)]
    pub save_every: usize,
    /// `serve`: how long a request waits for a namespace's lock (held by learning) before it is forwarded, in ms.
    #[arg(long, default_value_t = 5)]
    pub local_wait_ms: u64,
    /// `serve`: concurrent background audit calls to the lead (extra calls are skipped).
    #[arg(long, default_value_t = 4)]
    pub max_audits: usize,
    /// `race`: most lead calls in flight at once (each call is started before the local answer is known and, when
    /// the local answer wins, finishes in the background as an audit). Past it a request behaves as in `serve`.
    #[arg(long, default_value_t = 64)]
    pub race_max_inflight: usize,
    /// Largest request body accepted, in MiB.
    #[arg(long, default_value_t = 64)]
    pub max_body_mib: usize,
    /// Largest upstream response relayed, in MiB. A larger one is a 502 (and a capture-log note), never truncated.
    #[arg(long, default_value_t = 256)]
    pub max_response_mib: usize,
    /// Most upstream/model namespaces (each a worker thread and a snapshot); beyond it a request is forward-only.
    #[arg(long, default_value_t = 16)]
    pub max_namespaces: usize,
    /// Most learners (distinct question specs) per namespace; beyond it a new spec is forwarded and never learned.
    #[arg(long, default_value_t = 256)]
    pub max_learners: usize,
    /// Total time a client has to send one request's headers and body, in seconds.
    #[arg(long, default_value_t = 60)]
    pub read_deadline_secs: u64,
    /// Total time a client has to take one response, in seconds.
    #[arg(long, default_value_t = 30)]
    pub write_timeout_secs: u64,
    /// Require a listener key on every request but `GET /healthz`: the value of this environment variable, sent as
    /// `X-Understudy-Key: KEY` or `Authorization: Bearer KEY` (a caller's `Authorization` used this way is not forwarded).
    /// Others get a 401. An unset or empty variable is an error.
    #[arg(long, value_name = "ENV_VAR")]
    pub require_key_env: Option<String>,
    /// On a route without its own key (the caller's `Authorization` goes to the lead), answer a caller locally only when
    /// the lead accepted the same `Authorization` (or the same lack of one) within this many seconds; others are forwarded.
    #[arg(long, default_value_t = 600)]
    pub caller_check_secs: u64,
    /// Answer every caller locally on routes without their own key, whether or not the lead has accepted its
    /// credentials (only for a listener that only trusted callers reach).
    #[arg(long)]
    pub no_caller_check: bool,
    /// Keep each tenant's learners apart: the value of this request header names the tenant, and each tenant (per route
    /// and model) has its own namespace, learners, and snapshot. Requests without it share one namespace. Without the
    /// flag, every caller of a route and model shares one set of learners.
    #[arg(long, value_name = "HEADER")]
    pub tenant_header: Option<String>,
    /// Refuse a request without the `--tenant-header` header (400), instead of giving it the shared namespace. The header
    /// is taken as sent: put `serve` behind a gateway that strips it from callers, authenticates them, and sets it.
    #[arg(long, requires = "tenant_header")]
    pub require_tenant: bool,
    /// Per-question serving rules (`approve|forward [MODEL] SPEC_HASH`, one per line): `forward` keeps a question from
    /// being answered locally, `approve` allows it. Reloaded when the file changes, without a restart.
    #[arg(long, value_name = "FILE")]
    pub question_policy: Option<PathBuf>,
    /// With `--question-policy`: answer locally only questions the file approves (others are forwarded and keep learning).
    #[arg(long, requires = "question_policy")]
    pub require_approval: bool,
}

/// A way to build a namespace's `Proxy` (a fresh one, or the snapshot in the given directory) around the stash lead.
pub type ProxyFactory = Arc<dyn Fn(Option<&Path>, Box<dyn Lead>) -> Result<Proxy> + Send + Sync>;

#[derive(Clone)]
pub struct Route {
    /// Names the upstream in namespaces and the capture log (`rune`, `jev`, ...).
    pub name: String,
    /// Exact model, or a prefix ending in `*`.
    pub pattern: String,
    pub url: String,
    /// Sent as `Authorization: Bearer`; read from the environment by `ServeArgs::config`, never printed.
    pub bearer: Option<String>,
    /// A chat route: requests are translated to chat calls (`chat.rs`) and answered in System One. `url` is then
    /// the chat endpoint, and the spec's model, if any, replaces the request's.
    pub chat: Option<ChatSpec>,
    /// A Cloudflare Clef route (`clef.rs`): the System One body goes unchanged to the model's URL under the account,
    /// and the reply is unwrapped from Cloudflare's envelope. `url` is then only a display value (the account id as
    /// a placeholder); the call's URL is built per request from the model.
    pub clef: Option<ClefSpec>,
    /// A hash of the request's tenant (`--tenant-header`; `tenant_id`), set per request: part of the namespace, so tenants
    /// never share learners. None for a configured route and for a request without the header.
    pub tenant: Option<String>,
    /// An OpenAI Decisions route (`decisions.rs`): it takes `POST /v1/decisions` requests, whose bytes go to `url`
    /// unchanged; learning reads them, and the lead's answers, through the Decisions translation.
    pub decisions: bool,
}

impl Route {
    pub fn matches(&self, model: &str) -> bool {
        // `@cf/cloudflare/clef-flash` and `clef-flash` are the same model to a clef route
        let (model, pattern) = if self.clef.is_some() {
            (model.strip_prefix(clef::MODEL_PREFIX).unwrap_or(model), self.pattern.strip_prefix(clef::MODEL_PREFIX).unwrap_or(&self.pattern))
        } else {
            (model, self.pattern.as_str())
        };
        match pattern.strip_suffix('*') {
            Some(prefix) => model.starts_with(prefix),
            None => model == pattern,
        }
    }
}

pub struct ServeConfig {
    pub bind: String,
    pub mode: ServeMode,
    pub routes: Vec<Route>,
    pub snapshot_dir: Option<PathBuf>,
    pub capture: Option<PathBuf>,
    pub capture_bodies: bool,
    /// Rotate the capture log before a record would take it past this many bytes (`--capture-max-mib`); None never rotates.
    pub capture_max_bytes: Option<u64>,
    /// Rotated capture segments kept (`--capture-keep`).
    pub capture_keep: usize,
    pub max_conns: usize,
    pub queue: usize,
    pub timeout: Duration,
    pub save_every: usize,
    pub local_wait: Duration,
    /// How long shutdown waits for outstanding race audits (late lead calls) before abandoning them.
    pub shutdown_drain: Duration,
    /// `serve`: the share of local answers also sent to the lead in the background to audit them.
    pub audit_rate: f64,
    pub max_audits: usize,
    /// `race`: lead calls in flight at once, before a request falls back to `serve` behaviour.
    pub race_max_inflight: usize,
    pub max_body: usize,
    pub max_response: usize,
    pub max_namespaces: usize,
    pub max_learners: usize,
    pub read_deadline: Duration,
    pub write_timeout: Duration,
    /// Post-response work queued for the helper threads before it is dropped (and counted).
    pub post_queue: usize,
    /// The listener key every request but `GET /healthz` must carry (`--require-key-env`), if any.
    pub listener_key: Option<String>,
    /// How long a caller's credentials stay accepted after the lead accepted them, on routes without their own key: only
    /// such a caller is answered locally there. None answers every caller locally (`--no-caller-check`).
    pub caller_ttl: Option<Duration>,
    /// The request header that names a tenant (`--tenant-header`), if any.
    pub tenant_header: Option<String>,
    /// Refuse requests without the tenant header (`--require-tenant`).
    pub require_tenant: bool,
    /// Per-question serving rules (`--question-policy`), and whether only approved questions answer locally
    /// (`--require-approval`).
    pub question_policy: Option<PathBuf>,
    pub require_approval: bool,
    /// Seed the draws that pick which local answers are audited, so a run with the same traffic audits the same
    /// requests (`understudy demo run`). None draws from a random seed.
    pub audit_seed: Option<u64>,
    pub factory: ProxyFactory,
    /// Called under a namespace's lock before each job and when idle: lets an `auto` proxy grow once the encoder is
    /// ready. True when it changed the proxy.
    pub upgrade: Option<Upgrade>,
}

/// See `ServeConfig::upgrade`.
pub type Upgrade = Arc<dyn Fn(&mut Proxy) -> Result<bool> + Send + Sync>;

impl ServeConfig {
    /// Defaults (serve, loopback port 8787, built-in routes, no capture file) around a proxy factory.
    pub fn new(factory: ProxyFactory) -> Self {
        ServeConfig {
            bind: "127.0.0.1:8787".into(),
            mode: ServeMode::Serve,
            routes: vec![],
            snapshot_dir: None,
            capture: None,
            capture_bodies: false,
            capture_max_bytes: None,
            capture_keep: 5,
            max_conns: 512,
            queue: 1024,
            timeout: Duration::from_secs(120),
            save_every: 200,
            local_wait: Duration::from_millis(5),
            shutdown_drain: Duration::from_secs(30),
            audit_rate: 0.1,
            max_audits: 4,
            race_max_inflight: 64,
            max_body: 64 << 20,
            max_response: 256 << 20,
            max_namespaces: 16,
            max_learners: 256,
            read_deadline: Duration::from_secs(60),
            write_timeout: Duration::from_secs(30),
            post_queue: 8192,
            listener_key: None,
            caller_ttl: Some(Duration::from_secs(600)),
            tenant_header: None,
            require_tenant: false,
            question_policy: None,
            require_approval: false,
            audit_seed: None,
            factory,
            upgrade: None,
        }
    }
}

/// The routes the lead config file defines: every lead with a `route` or a `model`. The route's name is the
/// lead's, its bearer key the lead's `key_env`. An unset `key_env` variable is an error: without it the route would
/// forward callers' own `Authorization` headers instead of the operator's key. (`""` or `implicit` means no key.)
pub fn routes_from_config(cfg: &Config) -> Result<Vec<Route>> {
    let mut out = vec![];
    for (name, e) in &cfg.leads {
        let pattern = e.route.clone().or_else(|| e.model.clone());
        let Some(pattern) = pattern.or_else(|| (e.kind == LeadKind::Clef).then(|| "clef*".to_string())) else { continue };
        let bearer = match e.key_env.as_deref() {
            Some(v) => config::key_from_env(v).with_context(|| format!("route {name} (lead config file): set it, or pass --no-default-routes to ignore the file's routes"))?,
            None => None,
        };
        if e.kind == LeadKind::Clef {
            let spec = ClefSpec::resolve(Some(&e.url), e.account.as_deref());
            let bearer = bearer.or_else(|| e.key_env.is_none().then(clef_default_key).flatten());
            out.push(Route { name: name.clone(), pattern, url: spec.display_url(), bearer, chat: None, clef: Some(spec), decisions: false, tenant: None });
            continue;
        }
        let chat = (e.kind == LeadKind::Chat).then(|| ChatSpec::from_entry(e));
        let decisions = e.kind == LeadKind::Decisions || (e.kind == LeadKind::SystemOne && decisions::is_endpoint(&e.url));
        out.push(Route { name: name.clone(), pattern, url: if chat.is_some() { chat::endpoint(&e.url) } else { e.url.clone() }, bearer, chat, clef: None, decisions, tenant: None });
    }
    Ok(out)
}

/// The default bearer token of a clef route: `$CLOUDFLARE_API_TOKEN`, when set. Without it the caller's own
/// `Authorization` header is forwarded.
fn clef_default_key() -> Option<String> {
    std::env::var(clef::TOKEN_ENV).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty() && v != "implicit")
}

impl ServeArgs {
    /// The configuration these flags mean, with the routes of the lead config file (`$UNDERSTUDY_LEADS` or
    /// `~/.config/understudy/leads.toml`). Bearer keys come from the environment variables named by
    /// `--route-key-env` (empty or `implicit` means none).
    pub fn config(&self, audit_rate: f64, factory: ProxyFactory) -> Result<ServeConfig> {
        let file = if self.no_default_routes { Config::default() } else { Config::load()? };
        self.config_with(&file, audit_rate, factory)
    }

    /// [`ServeArgs::config`] over an explicit lead config.
    pub fn config_with(&self, file: &Config, audit_rate: f64, factory: ProxyFactory) -> Result<ServeConfig> {
        let mut routes = vec![];
        for r in &self.routes {
            let (pattern, url) = r.split_once('=').ok_or_else(|| anyhow!("--route wants MODEL=URL, got {r:?}"))?;
            routes.push(Route { name: slug(pattern), pattern: pattern.into(), url: url.into(), bearer: None, chat: None, clef: None, decisions: decisions::is_endpoint(url), tenant: None });
        }
        for r in &self.chat_routes {
            let (pattern, url) = r.split_once('=').ok_or_else(|| anyhow!("--chat-route wants MODEL=URL, got {r:?}"))?;
            let spec = ChatSpec::new(url);
            routes.push(Route { name: slug(pattern), pattern: pattern.into(), url: spec.url.clone(), bearer: None, chat: Some(spec), clef: None, decisions: false, tenant: None });
        }
        for pattern in &self.clef_routes {
            let spec = ClefSpec::resolve(None, None);
            routes.push(Route { name: slug(pattern), pattern: pattern.into(), url: spec.display_url(), bearer: clef_default_key(), chat: None, clef: Some(spec), decisions: false, tenant: None });
        }
        for r in &self.decisions_routes {
            let (pattern, url) = r.split_once('=').ok_or_else(|| anyhow!("--decisions-route wants MODEL=URL, got {r:?}"))?;
            routes.push(Route { name: slug(pattern), pattern: pattern.into(), url: url.into(), bearer: None, chat: None, clef: None, decisions: true, tenant: None });
        }
        if !self.no_default_routes {
            routes.extend(routes_from_config(file)?);
        }
        if let Some(u) = &self.lead_url {
            routes.push(Route { name: "lead".into(), pattern: "*".into(), url: u.clone(), bearer: None, chat: None, clef: None, decisions: decisions::is_endpoint(u), tenant: None });
        }
        for k in &self.route_key_env {
            let (which, var) = k.split_once('=').ok_or_else(|| anyhow!("--route-key-env wants ROUTE=ENV_VAR, got {k:?}"))?;
            let r = routes.iter_mut().find(|r| r.name == which || r.pattern == which).ok_or_else(|| anyhow!("--route-key-env: no route {which:?}"))?;
            r.bearer = config::key_from_env(var).with_context(|| format!("--route-key-env {k}"))?;
        }
        if let Some(r) = routes.iter().find(|r| r.clef.as_ref().is_some_and(|c| c.account.is_none())) {
            bail!("route {}: a clef route needs the Cloudflare account id: set `account` in its lead config or ${}", r.name, clef::ACCOUNT_ENV);
        }
        if routes.is_empty() {
            bail!("no routes: pass --lead-url URL (or --route MODEL=URL, --chat-route, or --decisions-route), or define leads in the lead config file ($UNDERSTUDY_LEADS or ~/.config/understudy/leads.toml; see examples/leads.example.toml)");
        }
        let mut c = ServeConfig::new(factory);
        c.bind = self.bind.clone();
        c.mode = self.mode;
        c.routes = routes;
        c.snapshot_dir = if self.no_snapshots { None } else { self.snapshot_dir.clone() };
        c.capture = (!self.no_capture).then(|| self.capture.clone());
        c.capture_bodies = self.capture_bodies;
        if self.capture_max_mib == Some(0) {
            bail!("--capture-max-mib must be at least 1");
        }
        c.capture_max_bytes = self.capture_max_mib.map(|m| m << 20);
        c.capture_keep = self.capture_keep;
        c.max_conns = self.max_conns.max(1);
        c.queue = self.queue.max(1);
        c.timeout = Duration::from_secs(self.timeout_secs);
        c.save_every = self.save_every.max(1);
        c.local_wait = Duration::from_millis(self.local_wait_ms);
        c.audit_rate = audit_rate;
        c.max_audits = self.max_audits;
        c.race_max_inflight = self.race_max_inflight.max(1);
        c.max_body = self.max_body_mib.max(1) << 20;
        c.max_response = self.max_response_mib.max(1) << 20;
        c.max_namespaces = self.max_namespaces;
        c.max_learners = self.max_learners;
        c.read_deadline = Duration::from_secs(self.read_deadline_secs.max(1));
        c.write_timeout = Duration::from_secs(self.write_timeout_secs.max(1));
        if let Some(var) = &self.require_key_env {
            let key = std::env::var(var).map(|v| v.trim().to_string()).unwrap_or_default();
            if key.is_empty() {
                bail!("--require-key-env {var}: the environment variable is unset or empty");
            }
            c.listener_key = Some(key);
        }
        c.caller_ttl = (!self.no_caller_check).then(|| Duration::from_secs(self.caller_check_secs));
        c.tenant_header = self.tenant_header.clone();
        c.require_tenant = self.require_tenant;
        c.question_policy = self.question_policy.clone();
        c.require_approval = self.require_approval;
        Ok(c)
    }
}

fn slug(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect()
}

// ---- shared state --------------------------------------------------------------------------------------------

#[derive(Default)]
struct Stats {
    requests: AtomicU64,
    local: AtomicU64,
    lead: AtomicU64,
    upstream_errors: AtomicU64,
    rejected: AtomicU64,
    queued: AtomicU64,
    dropped: AtomicU64,
    learned: AtomicU64,
    learn_errors: AtomicU64,
    audits: AtomicU64,
    audits_skipped: AtomicU64,
    /// `race`: requests answered locally while the lead call finished in the background.
    race_local: AtomicU64,
    /// `race`: requests answered with the lead's response.
    race_lead: AtomicU64,
    /// `race`: requests past `--race-max-inflight`, handled as in `serve`.
    race_capped: AtomicU64,
    local_busy: AtomicU64,
    /// A namespace was wanted but `--max-namespaces` was reached: the request stayed forward-only.
    ns_refused: AtomicU64,
    /// A question spec was wanted as a learner but `--max-learners` was reached: it was forwarded, never learned.
    learners_refused: AtomicU64,
    /// Post-response work (capture logging, queueing) dropped because the helpers' queue was full.
    post_dropped: AtomicU64,
    /// Upstream responses over `--max-response-mib` (answered 502, never truncated).
    response_too_large: AtomicU64,
    /// Requests without the listener key (`--require-key-env`), answered 401.
    unauthorized: AtomicU64,
    /// Requests forwarded because `--question-policy` does not let one of their questions be answered locally.
    policy_forwarded: AtomicU64,
    /// Requests that could have been answered locally but were forwarded, because the lead had not accepted the caller's
    /// credentials recently.
    local_unverified: AtomicU64,
    /// Learners that entered the demoted state (`understudy_demotions_total`).
    demotions: AtomicU64,
    /// Snapshot saves that failed (each is retried at the next save point, and at shutdown).
    snapshot_errors: AtomicU64,
}

/// What the stash lead answers: the upstream's answers for the request being learned, by learner name.
struct Stash(Arc<Mutex<Map<String, Value>>>, Value);

impl Lead for Stash {
    fn ask(&self, _id: Option<&str>, _state: &Value, _questions: &Map<String, Value>) -> Result<Map<String, Value>> {
        Ok(self.0.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Recorded in the saved snapshot: which upstream this namespace's learners learned from.
    fn describe(&self) -> Value {
        json!({"kind": "serve", "namespace": self.1})
    }
}

/// A URL with its scheme and host lowercased, a default port, fragment and trailing slashes dropped, so equal
/// upstreams compare equal.
fn normalize_url(u: &str) -> String {
    let u = u.trim();
    let (scheme, rest) = u.split_once("://").unwrap_or(("", u));
    let rest = rest.split('#').next().unwrap_or("");
    let (auth, tail) = match rest.find(['/', '?']) {
        Some(i) => rest.split_at(i),
        None => (rest, ""),
    };
    let scheme = scheme.to_ascii_lowercase();
    let mut auth = auth.to_ascii_lowercase();
    let default = match scheme.as_str() {
        "http" => ":80",
        "https" => ":443",
        _ => "\0",
    };
    if let Some(a) = auth.strip_suffix(default) {
        auth = a.to_string();
    }
    let (path, query) = match tail.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (tail, None),
    };
    let path = path.trim_end_matches('/');
    format!("{scheme}://{auth}{path}{}", query.map(|q| format!("?{q}")).unwrap_or_default())
}

/// What makes two namespaces the same one: route, model, normalized upstream URL and a hash of the route's
/// configuration (pattern, URL, whether it sends its own bearer key; never the key).
fn identity(route: &Route, model: &str) -> Value {
    let url = normalize_url(&route.url);
    let mut cfg = json!({"name": route.name, "pattern": route.pattern, "url": url, "bearer": route.bearer.is_some()});
    // a tenant's learners are its own: the tenant is part of the identity (absent, as before, without one)
    let tenant = route.tenant.clone();
    if let Some(c) = &route.chat {
        // a chat route answers differently from a System One one with the same URL; the key is absent for the rest
        cfg["chat"] = json!({"model": c.model, "reasoning_effort": c.reasoning_effort, "json_schema": c.json_schema, "logprobs": c.logprobs, "confidence": c.confidence});
    }
    if route.clef.is_some() {
        cfg["clef"] = json!(true);
    }
    if route.decisions {
        cfg["decisions"] = json!(true);
    }
    let config_hash = hex(&Sha256::digest(serde_json::to_string(&cfg).unwrap_or_default().as_bytes()))[..16].to_string();
    let mut id = json!({"route": route.name, "model": model, "upstream": url, "config_hash": config_hash});
    if let Some(t) = tenant {
        id["tenant"] = json!(t);
    }
    id
}

fn identity_key(id: &Value) -> String {
    ["route", "model", "upstream", "config_hash", "tenant"].iter().map(|k| id[k].as_str().unwrap_or("")).collect::<Vec<_>>().join("|")
}

/// The tenant of a request, as namespaces record it: a hash of the `--tenant-header` value, never the value itself.
fn tenant_id(value: &str) -> String {
    hex(&Sha256::digest(format!("tenant\0{value}").as_bytes()))[..16].to_string()
}

/// A namespace's snapshot directory under `--snapshot-dir`: route and model, and a hash of both (and of the tenant, when
/// the namespace has one).
fn namespace_dir(route: &Route, model: &str) -> String {
    let r = &route.name;
    match &route.tenant {
        None => format!("{}__{}-{}", slug(r), slug(model), &hex(&Sha256::digest(format!("{r}|{model}").as_bytes()))[..8]),
        Some(t) => format!("{}__{}-{}", slug(r), slug(model), &hex(&Sha256::digest(format!("{r}|{model}|tenant:{t}").as_bytes()))[..8]),
    }
}

/// At startup, load the namespaces whose snapshots are in `--snapshot-dir`, so learners that graduated before a restart
/// answer before the lead has answered anything (during a lead outage, for example). A snapshot is restored only when
/// the route its model is routed to now has the identity the snapshot recorded (route, model, upstream, and
/// configuration hash), and only up to `--max-namespaces`; any other is left for the first lead answer, as before. The
/// snapshots load on the namespaces' own worker threads, so startup does not wait for them.
fn restore_namespaces(sh: &Arc<Shared>) {
    let Some(root) = sh.cfg.snapshot_dir.as_ref() else { return };
    let Ok(entries) = std::fs::read_dir(root) else { return };
    let mut dirs: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| crate::snapshot::exists(p)).collect();
    dirs.sort();
    for dir in dirs {
        let Ok(meta) = crate::snapshot::read_meta(&dir) else { continue };
        let Some(rec) = meta.get("lead").and_then(|l| l.get("namespace")).filter(|n| n.is_object()) else { continue };
        let Some(model) = rec["model"].as_str() else { continue };
        let Some(mut route) = sh.route(model).cloned() else { continue };
        route.tenant = rec.get("tenant").and_then(Value::as_str).map(String::from);
        // a tenant's snapshot only when tenants are told apart, and a shared one only when requests may lack a tenant:
        // any other could never be matched by a request, and would hold a `--max-namespaces` slot
        let matchable = match route.tenant {
            Some(_) => sh.cfg.tenant_header.is_some(),
            None => !sh.cfg.require_tenant,
        };
        if !matchable {
            continue;
        }
        let same_dir = dir.file_name().and_then(|n| n.to_str()) == Some(namespace_dir(&route, model).as_str());
        if !same_dir || identity_key(&identity(&route, model)) != identity_key(rec) {
            continue;
        }
        if sh.namespace(&route, model).is_some() {
            eprintln!("understudy serve: restoring {} for model {model} from {}", route.name, dir.display());
        }
    }
}

/// One upstream/model's learners: the `Proxy` is built by the worker (loading a snapshot can take a while), so it is
/// None until then; a request that finds it busy or missing is forwarded.
struct NsCore {
    key: String,
    route: String,
    model: String,
    identity: Value,
    /// Why the namespace's proxy could not be built (e.g. a snapshot from another upstream), if it could not.
    error: Mutex<Option<String>>,
    /// Refits completed (the version of the fits serving now); bumped under the proxy lock.
    fit_version: AtomicU64,
    /// Upgrades that replaced every learner's candidates (the encoder designs joining); part of every learner's version.
    upgrades: AtomicU64,
    /// Refits per learner (by spec hash): with `upgrades`, the version of that learner's fits. An audit is stale only when
    /// its own learner's version moved, not when another question in the namespace refit.
    refits: Mutex<HashMap<String, u64>>,
    dir: Option<PathBuf>,
    proxy: Mutex<Option<Proxy>>,
    stash: Arc<Mutex<Map<String, Value>>>,
    /// Jobs queued or being processed.
    pending: AtomicUsize,
    /// Per-question counters and the learners as of the worker's last job, refit, or upgrade: what `GET /status` and
    /// `GET /metrics` read, so neither takes `proxy`.
    metrics: crate::metrics::NsMetrics,
}

struct Namespace {
    core: Arc<NsCore>,
    tx: SyncSender<Job>,
}

struct Job {
    entry: Map<String, Value>,
    req: Arc<Value>,
    infos: Vec<QInfo>,
    status: u16,
    body: Vec<u8>,
    group: Option<String>,
    /// An audit of a local answer: what was served, then.
    served: Option<Served>,
}

/// The prediction a local answer was served from, kept so its audit compares against it, not against whatever the
/// learner says by the time the lead has answered.
#[derive(Clone)]
struct Served {
    per: Vec<ServedQ>,
}

#[derive(Clone)]
struct ServedQ {
    spec_hash: String,
    /// The version of this learner's fits when it served (`NsCore::version`).
    fit_version: u64,
    tier: Option<usize>,
    label: usize,
}

impl NsCore {
    /// The version of one learner's fits: upgrades of the whole namespace plus that learner's own refits.
    fn version(&self, spec_hash: &str) -> u64 {
        self.upgrades.load(Relaxed) + self.refits.lock().unwrap_or_else(|e| e.into_inner()).get(spec_hash).copied().unwrap_or(0)
    }
}

struct Shared {
    cfg: ServeConfig,
    agent: ureq::Agent,
    nss: Mutex<HashMap<String, Arc<Namespace>>>,
    workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
    log: Option<crate::capture::CaptureLog>,
    stats: Stats,
    audits_inflight: AtomicUsize,
    /// `race`: lead calls started and not yet finished.
    race_inflight: AtomicUsize,
    seq: AtomicU64,
    rand: RandomState,
    /// Post-response work (queueing, capture logging) handed to a couple of helper threads, so a client reusing its
    /// connection never waits for it.
    post: Mutex<Option<SyncSender<After>>>,
    /// Requests whose post-response work was dropped (so their capture line was never written), not yet noted in the
    /// capture log by a `kind: "dropped"` record.
    unlogged: AtomicU64,
    /// Post-response work not yet finished.
    active: Arc<AtomicUsize>,
    /// Callers whose credentials the lead accepted, and when: a hash of route, model, tenant, and `Authorization` value.
    callers: Mutex<HashMap<[u8; 32], Instant>>,
    /// `--question-policy`: the rules in force, the file they came from, and the last reload error (the previous rules
    /// stay in force after a failed reload).
    policy: RwLock<Option<Arc<Policy>>>,
    policy_file: Mutex<Option<PolicyFile>>,
    policy_error: Mutex<Option<String>>,
    /// Time to the response of every answered or failed request, by who answered it (`GET /metrics`).
    latency: crate::metrics::Latency,
}

/// Most remembered callers; past it, expired entries are dropped, then the oldest.
const MAX_CALLERS: usize = 100_000;

/// A caller as the lead sees it: the route, the model, the tenant (when tenants are told apart), and the `Authorization`
/// it sent (or none), hashed. The lead's acceptance of a caller for one model or tenant says nothing about another.
fn caller_id(route: &Route, model: &str, headers: &[(String, String)]) -> [u8; 32] {
    let auth = headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case("authorization")).map(|(_, v)| v.as_str()).collect::<Vec<_>>().join("\n");
    let tenant = route.tenant.as_deref().unwrap_or("");
    Sha256::digest(format!("{}\0{model}\0{tenant}\0{auth}", route.name).as_bytes()).into()
}

/// Equal strings, compared in time that depends only on their lengths.
fn same_secret(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

impl Shared {
    fn log(&self, entry: Map<String, Value>) {
        let Some(log) = &self.log else { return };
        self.log_dropped();
        let mut line = serde_json::to_vec(&Value::Object(entry)).unwrap_or_default();
        line.push(b'\n');
        if log.write_line(&line).is_err() {
            eprintln!("understudy: capture log write failed");
        }
    }

    /// Note in the capture log how many requests lost their capture line to a full post-response queue since the last
    /// note: one `kind: "dropped"` record, written before the next record (and at shutdown), so the log says where it
    /// has gaps. It runs on helper and worker threads only, never on a connection's.
    fn log_dropped(&self) {
        let Some(log) = &self.log else { return };
        let n = self.unlogged.swap(0, Relaxed);
        if n == 0 {
            return;
        }
        let rec = json!({"ts": iso_now(), "kind": "dropped", "requests": n, "reason": "the post-response queue was full: these requests have no capture line and taught nothing"});
        let mut line = serde_json::to_vec(&rec).unwrap_or_default();
        line.push(b'\n');
        if log.write_line(&line).is_err() {
            eprintln!("understudy: capture log write failed");
        }
    }

    /// Run `work` on a helper thread, never on the caller's: when the helpers' queue is full (or they are gone) the
    /// work is dropped and counted in `post_dropped`. The caller has already counted it in `active` (when the handler
    /// made it, before the response was written), so `wait_idle` never sees a gap between a response reaching its
    /// client and its post-response work being registered; this releases the count when the work finishes or is dropped.
    fn post_work(&self, work: After) {
        let tx = self.post.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let active = self.active.clone();
        let job: After = Box::new(move || {
            work();
            active.fetch_sub(1, Relaxed);
        });
        let sent = tx.is_some_and(|t| t.try_send(job).is_ok());
        if !sent {
            self.active.fetch_sub(1, Relaxed);
            self.stats.post_dropped.fetch_add(1, Relaxed);
            self.unlogged.fetch_add(1, Relaxed);
        }
    }

    /// Re-read `--question-policy`. On an error the rules in force stay, and the error is shown in `/status`.
    fn reload_policy(&self) -> Result<()> {
        let mut g = self.policy_file.lock().unwrap_or_else(|e| e.into_inner());
        let Some(f) = g.as_mut() else { return Ok(()) };
        match f.load() {
            Ok(p) => {
                eprintln!("understudy serve: question policy {} reloaded: {} rules", f.path.display(), p.rules());
                *self.policy.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(p));
                *self.policy_error.lock().unwrap_or_else(|e| e.into_inner()) = None;
                Ok(())
            }
            Err(e) => {
                eprintln!("understudy serve: question policy not reloaded, the previous rules stay in force: {e:#}");
                *self.policy_error.lock().unwrap_or_else(|e| e.into_inner()) = Some(format!("{e:#}"));
                Err(e)
            }
        }
    }

    /// Whether `--question-policy` lets every question of the request be answered locally (always, without one).
    fn policy_allows(&self, model: &str, infos: &[QInfo]) -> bool {
        let g = self.policy.read().unwrap_or_else(|e| e.into_inner());
        let Some(p) = g.as_ref() else { return true };
        infos.iter().all(|i| p.verdict(model, &i.spec_hash).allows())
    }

    /// Whether a local answer may go to this caller on this route: always when the route sends its own key (the lead never
    /// checks callers there), else only when the lead accepted the caller's credentials within `caller_ttl`.
    fn may_answer_locally(&self, route: &Route, caller: &[u8; 32]) -> bool {
        let Some(ttl) = self.cfg.caller_ttl else { return true };
        if route.bearer.is_some() {
            return true;
        }
        self.callers.lock().unwrap_or_else(|e| e.into_inner()).get(caller).is_some_and(|t| t.elapsed() < ttl)
    }

    /// Record what the lead said about a caller's credentials: a 2xx answer accepts them, a 401 or 403 revokes them. Every
    /// lead answer to the caller's request counts: a forwarded request, an audit, and a `race` lead call.
    fn caller_seen(&self, route: &Route, caller: [u8; 32], status: u16) {
        if self.cfg.caller_ttl.is_none() || route.bearer.is_some() {
            return;
        }
        let mut m = self.callers.lock().unwrap_or_else(|e| e.into_inner());
        if (200..300).contains(&status) {
            if m.len() >= MAX_CALLERS && !m.contains_key(&caller) {
                let ttl = self.cfg.caller_ttl.unwrap_or_default();
                m.retain(|_, t| t.elapsed() < ttl);
                if m.len() >= MAX_CALLERS {
                    if let Some(oldest) = m.iter().min_by_key(|(_, t)| **t).map(|(k, _)| *k) {
                        m.remove(&oldest);
                    }
                }
            }
            m.insert(caller, Instant::now());
        } else if status == 401 || status == 403 {
            m.remove(&caller);
        }
    }

    /// Check the listener key (`--require-key-env`), when one is set. Ok carries whether it came in `Authorization`.
    fn listener_auth(&self, headers: &[(String, String)]) -> Result<bool, ()> {
        let Some(key) = &self.cfg.listener_key else { return Ok(false) };
        let get = |n: &str| headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(n)).map(|(_, v)| v.trim());
        if get("x-understudy-key").is_some_and(|v| same_secret(v, key)) {
            return Ok(false);
        }
        let bearer = get("authorization").and_then(|v| v.split_once(' ')).filter(|(s, _)| s.eq_ignore_ascii_case("bearer")).map(|(_, t)| t.trim());
        if bearer.is_some_and(|t| same_secret(t, key)) {
            return Ok(true);
        }
        Err(())
    }

    fn rand01(&self) -> f64 {
        let n = self.seq.fetch_add(1, Relaxed);
        let bits = match self.cfg.audit_seed {
            // splitmix64 of the seed and the draw's number
            Some(seed) => {
                let mut z = seed.wrapping_add(n.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }
            None => self.rand.hash_one(n),
        };
        (bits >> 11) as f64 / (1u64 << 53) as f64
    }

    fn route(&self, model: &str) -> Option<&Route> {
        self.cfg.routes.iter().find(|r| r.matches(model))
    }

    /// The namespace of a route/model, if it exists.
    fn find_namespace(&self, route: &Route, model: &str) -> Option<Arc<Namespace>> {
        let key = identity_key(&identity(route, model));
        self.nss.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned()
    }

    /// The namespace of a route/model, created (with its worker) on first use. None when `--max-namespaces` is
    /// reached (counted): the request then stays forward-only. Only a successful upstream answer for the model
    /// should get here.
    fn namespace(self: &Arc<Self>, route: &Route, model: &str) -> Option<Arc<Namespace>> {
        let id = identity(route, model);
        let key = identity_key(&id);
        let mut map = self.nss.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ns) = map.get(&key) {
            return Some(ns.clone());
        }
        if map.len() >= self.cfg.max_namespaces {
            self.stats.ns_refused.fetch_add(1, Relaxed);
            return None;
        }
        // the directory names route and model only: a changed upstream finds the old snapshot and is refused by the
        // worker, instead of quietly starting a second one
        let dir = self.cfg.snapshot_dir.as_ref().map(|d| d.join(namespace_dir(route, model)));
        let core = Arc::new(NsCore {
            key: key.clone(),
            route: route.name.clone(),
            model: model.to_string(),
            identity: id,
            error: Mutex::new(None),
            fit_version: AtomicU64::new(0),
            upgrades: AtomicU64::new(0),
            refits: Mutex::new(HashMap::new()),
            dir,
            proxy: Mutex::new(None),
            stash: Arc::new(Mutex::new(Map::new())),
            pending: AtomicUsize::new(0),
            metrics: crate::metrics::NsMetrics::default(),
        });
        let (tx, rx) = sync_channel(self.cfg.queue);
        let (sh, c) = (self.clone(), core.clone());
        let h = std::thread::Builder::new().name(format!("understudy-learn-{}", route.name)).spawn(move || worker(sh, c, rx)).expect("spawn worker");
        self.workers.lock().unwrap_or_else(|e| e.into_inner()).push(h);
        let ns = Arc::new(Namespace { core, tx });
        map.insert(key, ns.clone());
        Some(ns)
    }

    /// Queue a learning job; when the queue is full (or the worker is gone) drop it, count it and log it now.
    fn enqueue(&self, ns: &Namespace, mut job: Job) {
        ns.core.pending.fetch_add(1, Relaxed);
        match ns.tx.try_send(job) {
            Ok(()) => {
                self.stats.queued.fetch_add(1, Relaxed);
            }
            Err(TrySendError::Full(j) | TrySendError::Disconnected(j)) => {
                ns.core.pending.fetch_sub(1, Relaxed);
                self.stats.dropped.fetch_add(1, Relaxed);
                job = j;
                job.entry.insert("learning".into(), json!("dropped"));
                job.entry.insert("questions".into(), json!(basic_questions(&job.infos)));
                self.log(job.entry);
            }
        }
    }
}

// ---- questions of a request ---------------------------------------------------------------------------------

/// A request question: its submitted name, its spec hash (the learner's identity within a namespace) and the parsed
/// question, or None when the learners don't understand it (it is then opaque: forwarded, never learned).
#[derive(Clone)]
struct QInfo {
    name: String,
    spec_hash: String,
    qtype: String,
    question: Option<Question>,
}

fn question_infos(req: &Value) -> Vec<QInfo> {
    let Some(qs) = req.get("questions").and_then(Value::as_object) else { return vec![] };
    qs.iter()
        .map(|(name, q)| {
            let qtype = q.get("type").and_then(Value::as_str).unwrap_or("?").to_string();
            match Question::from_wire(q, None) {
                Ok(question) => QInfo { name: name.clone(), spec_hash: question.key(), qtype, question: Some(question) },
                Err(_) => {
                    let h = Sha256::digest(serde_json::to_string(q).unwrap_or_default().as_bytes());
                    QInfo { name: name.clone(), spec_hash: hex(&h)[..16].to_string(), qtype, question: None }
                }
            }
        })
        .collect()
}

fn basic_questions(infos: &[QInfo]) -> Vec<Value> {
    infos.iter().map(|i| json!({"name": i.name, "spec_hash": i.spec_hash, "type": i.qtype, "opaque": i.question.is_none()})).collect()
}

/// A lead's answer in the form `Question::parse_answer` reads: a bare `{"choice": ...}` (no probabilities) is its label.
fn normalize(a: &Value) -> Value {
    if let Value::Object(m) = a {
        if !m.contains_key("probabilities") {
            if let Some(c @ Value::String(_)) = m.get("choice") {
                return c.clone();
            }
        }
    }
    a.clone()
}

// ---- predictions ---------------------------------------------------------------------------------------------

/// What an understudent says about one question of one request.
struct QPred {
    probs: Option<Vec<f64>>,
    eligible: bool,
    novel: bool,
    demoted: bool,
    /// Eligible and not demoted: it would answer.
    local: bool,
    mode: Option<String>,
    readout: Option<String>,
    /// The tier that predicted (the one a local answer is served from).
    tier: Option<usize>,
}

impl QPred {
    fn json(&self, q: &Question) -> Value {
        let best = self.probs.as_ref().map(|p| crate::stats::argmax(p));
        json!({
            "label": best.map(|b| &q.options[b]),
            "probs": self.probs.as_ref().map(|p| q.options.iter().zip(p).map(|(o, x)| (o.clone(), json!(x))).collect::<Map<_, _>>()),
            "eligible": self.eligible, "novel": self.novel, "demoted": self.demoted, "would_answer_local": self.local,
            "mode": self.mode, "readout": self.readout,
        })
    }
}

/// Predict learners `sis` for a state without learning or auditing: the same tier order and eligibility as
/// `Proxy::answer`. A local tier (graduated, confident, not novel, not demoted) is reported when there is one, else
/// the first eligible, else the last that predicted.
fn predict(p: &mut Proxy, state: &Value, sis: &[usize]) -> Result<Vec<QPred>> {
    let nt = p.tier_fz.len();
    let none = || QPred { probs: None, eligible: false, novel: false, demoted: false, local: false, mode: None, readout: None, tier: None };
    if sis.iter().all(|&i| p.understudents[i].lead_only.is_some()) {
        return Ok(sis.iter().map(|_| none()).collect());
    }
    let mut w = p.work(state);
    let mut preds: Vec<Vec<Option<Pred>>> = vec![vec![None; nt]; sis.len()];
    let mut chosen: Vec<Option<usize>> = vec![None; sis.len()];
    for t in 0..nt {
        let live: Vec<usize> = (0..sis.len())
            .filter(|&q| chosen[q].is_none() && p.understudents[sis[q]].tries(t) && p.understudents[sis[q]].tiers[t].serving.fit.has_model())
            .collect();
        if live.is_empty() {
            continue;
        }
        p.ensure(&mut w, &[t])?;
        for q in live {
            let s = &p.understudents[sis[q]];
            let tier = &s.tiers[t];
            let pr = tier.serving.predict(&tier.fz, &w.enc, s.question.k());
            if pr.local {
                chosen[q] = Some(t);
            }
            preds[q][t] = Some(pr);
        }
        if chosen.iter().all(Option::is_some) {
            break;
        }
    }
    Ok((0..sis.len())
        .map(|q| {
            let ti = chosen[q]
                .or_else(|| (0..nt).find(|&t| preds[q][t].as_ref().is_some_and(|p| p.eligible)))
                .or_else(|| (0..nt).rev().find(|&t| preds[q][t].is_some()));
            let (Some(ti), s) = (ti, &p.understudents[sis[q]]) else { return none() };
            let pr = preds[q][ti].as_ref().unwrap();
            let serving = &s.tiers[ti].serving;
            QPred {
                probs: pr.p.clone(),
                eligible: pr.eligible,
                novel: pr.novel,
                demoted: serving.demoted,
                local: pr.local,
                mode: serving.mode().map(|m| m.name().to_string()),
                readout: s.label(ti),
                tier: Some(ti),
            }
        })
        .collect())
}

// ---- upstream ------------------------------------------------------------------------------------------------

struct Upstream {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

/// A failed upstream call.
struct UpErr {
    msg: String,
    timed_out: bool,
    too_large: bool,
}

/// Headers that belong to one connection, not to the message (RFC 9110 7.6.1), plus `Host` and `Content-Length`,
/// which the proxy sets itself, and `Expect`, which it answers itself.
const HOP: [&str; 12] = ["connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "proxy-connection", "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length", "expect"];

/// The header names the `Connection` header(s) nominate as hop-by-hop.
fn nominated(headers: &[(String, String)]) -> HashSet<String> {
    headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case("connection")).flat_map(|(_, v)| v.split(',')).map(|t| t.trim().to_ascii_lowercase()).filter(|t| !t.is_empty()).collect()
}

/// The end-to-end headers of a message: everything except the hop-by-hop ones (fixed list and `Connection`'s).
fn end_to_end(headers: &[(String, String)]) -> Vec<(String, String)> {
    let nom = nominated(headers);
    headers.iter().filter(|(k, _)| {
        let k = k.to_ascii_lowercase();
        !HOP.contains(&k.as_str()) && !nom.contains(&k)
    }).cloned().collect()
}

/// What goes upstream with the request's original bytes: the caller's end-to-end headers (all values of repeated
/// ones), a default content type, `identity` encoding unless the caller chose one (an encoded answer is relayed as it
/// is, and learned from through a decoded copy), and the route's own bearer key in place of the caller's authorization.
fn upstream_headers(route: &Route, client: &[(String, String)]) -> Vec<(String, String)> {
    upstream_headers_with(route, client, true)
}

/// `upstream_headers`; with `defaults` false (pass-through) no header is added that the caller did not send, except the
/// route's own key.
fn upstream_headers_with(route: &Route, client: &[(String, String)], defaults: bool) -> Vec<(String, String)> {
    let mut h = end_to_end(client);
    if route.bearer.is_some() {
        h.retain(|(k, _)| !k.eq_ignore_ascii_case("authorization"));
    }
    if defaults && !h.iter().any(|(k, _)| k.eq_ignore_ascii_case("content-type")) {
        h.push(("content-type".into(), "application/json".into()));
    }
    if defaults && !h.iter().any(|(k, _)| k.eq_ignore_ascii_case("accept-encoding")) {
        h.push(("accept-encoding".into(), "identity".into()));
    }
    if let Some(k) = &route.bearer {
        h.push(("authorization".into(), format!("Bearer {k}")));
    }
    // the HTTP client keeps one value per header name (except `x-*`): fold repeats into one field line, which for
    // list-valued fields is the same message (RFC 9110 5.3); cookies join with `; `
    let mut out: Vec<(String, String)> = vec![];
    for (k, v) in h {
        let k = k.to_ascii_lowercase();
        match out.iter_mut().find(|(n, _)| *n == k && !k.starts_with("x-")) {
            Some((_, old)) => {
                old.push_str(if k == "cookie" { "; " } else { ", " });
                old.push_str(&v);
            }
            None => out.push((k, v)),
        }
    }
    out
}

/// Send the original bytes upstream once. Statuses of 4xx and 5xx are responses, not errors; only a transport
/// failure (or a response over `max_response`, which is never truncated) is an Err.
fn call_upstream(agent: &ureq::Agent, route: &Route, headers: &[(String, String)], body: &[u8], max_response: usize) -> Result<Upstream, UpErr> {
    let err = |msg: String, timed_out: bool| UpErr { msg, timed_out, too_large: false };
    if let Some(spec) = &route.chat {
        return call_chat(agent, spec, headers, body, max_response);
    }
    if let Some(spec) = &route.clef {
        return call_clef(agent, spec, headers, body, max_response);
    }
    let mut rq = agent.post(&route.url);
    for (k, v) in headers {
        rq = rq.set(k, v);
    }
    let resp = match rq.send_bytes(body) {
        Ok(r) | Err(ureq::Error::Status(_, r)) => r,
        Err(ureq::Error::Transport(t)) => {
            let m = t.to_string();
            let timed_out = m.contains("timed out") || m.contains("timeout");
            return Err(err(m, timed_out));
        }
    };
    let status = resp.status();
    let mut names: Vec<String> = vec![];
    for n in resp.headers_names() {
        if !names.iter().any(|x| x.eq_ignore_ascii_case(&n)) {
            names.push(n);
        }
    }
    let headers = names.iter().flat_map(|n| resp.all(n).into_iter().map(|v| (n.clone(), v.to_string()))).collect();
    let mut buf = vec![];
    resp.into_reader().take(max_response as u64 + 1).read_to_end(&mut buf).map_err(|e| err(format!("reading the upstream response: {e}"), e.kind() == std::io::ErrorKind::TimedOut))?;
    if buf.len() > max_response {
        return Err(UpErr { msg: format!("the upstream response is over the {max_response}-byte limit (--max-response-mib); it is not relayed truncated"), timed_out: false, too_large: true });
    }
    Ok(Upstream { status, headers, body: buf })
}

/// A chat route's "upstream": the System One request is answered by chat calls (`chat::ask`) and returned as the
/// System One response. A chat endpoint's own error status and body are relayed as they are.
fn call_chat(agent: &ureq::Agent, spec: &ChatSpec, headers: &[(String, String)], body: &[u8], max_response: usize) -> Result<Upstream, UpErr> {
    let json_headers = |extra: Option<String>| vec![("content-type".to_string(), extra.unwrap_or_else(|| "application/json".into()))];
    let reject = |status: u16, msg: &str| Ok(Upstream { status, headers: json_headers(None), body: error_body("invalid_request", msg) });
    let Ok(req) = serde_json::from_slice::<Value>(body) else { return reject(400, "the request body is not JSON") };
    let (Some(model), Some(questions)) = (req["model"].as_str(), req["questions"].as_object()) else {
        return reject(400, "a chat route needs a request with a string model and a questions object");
    };
    let auth = headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("authorization")).map(|(_, v)| v.as_str());
    let mut spec = spec.clone();
    spec.max_response.get_or_insert(max_response);
    match chat::ask(agent, &spec, auth, model, &req["state"], questions) {
        Ok(r) => {
            let body = serde_json::to_vec(&r.to_systemone()).unwrap_or_default();
            if body.len() > max_response {
                return Err(UpErr { msg: format!("the chat response is over the {max_response}-byte limit"), timed_out: false, too_large: true });
            }
            Ok(Upstream { status: 200, headers: json_headers(None), body })
        }
        Err(ChatError::Http { status, content_type, retry_after, body }) => {
            let mut headers = json_headers(content_type);
            if let Some(ra) = retry_after {
                headers.push(("retry-after".to_string(), ra));
            }
            Ok(Upstream { status, headers, body })
        }
        Err(ChatError::TooLarge(n)) => Err(UpErr { msg: format!("the chat endpoint's response is over the {n}-byte limit (--max-response-mib); it is not relayed truncated"), timed_out: false, too_large: true }),
        Err(ChatError::Transport { msg, timed_out }) => Err(UpErr { msg, timed_out, too_large: false }),
        Err(ChatError::Unusable(m)) => Ok(Upstream { status: 502, headers: json_headers(None), body: error_body("bad_gateway", &format!("the chat lead's answer was unusable: {m}")) }),
    }
}

/// A clef route's "upstream": the request body goes to Cloudflare as it is, and the envelope's `result` comes back as
/// the System One response. A failed envelope or a non-2xx status keeps Cloudflare's status (502 for a failed envelope
/// with a 2xx), its `Retry-After`, and a JSON error body with its messages.
fn call_clef(agent: &ureq::Agent, spec: &ClefSpec, headers: &[(String, String)], body: &[u8], max_response: usize) -> Result<Upstream, UpErr> {
    let json_headers = || vec![("content-type".to_string(), "application/json".to_string())];
    let reject = |status: u16, kind: &str, msg: &str| Ok(Upstream { status, headers: json_headers(), body: error_body(kind, msg) });
    let Some(model) = serde_json::from_slice::<Value>(body).ok().and_then(|v| v["model"].as_str().map(String::from)) else {
        return reject(400, "invalid_request", "a clef route needs a request with a string model");
    };
    let url = match spec.url(&model) {
        Ok(u) => u,
        Err(m) => return reject(400, "invalid_request", &m),
    };
    let auth = headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("authorization")).map(|(_, v)| v.as_str());
    match clef::call(agent, &url, auth, body, max_response) {
        Ok(body) => Ok(Upstream { status: 200, headers: json_headers(), body }),
        Err(ClefError::Http { status, retry_after, body }) => {
            let mut headers = json_headers();
            if let Some(ra) = retry_after {
                headers.push(("retry-after".to_string(), ra));
            }
            Ok(Upstream { status, headers, body })
        }
        Err(ClefError::TooLarge(n)) => Err(UpErr { msg: format!("the Clef response is over the {n}-byte limit (--max-response-mib); it is not relayed truncated"), timed_out: false, too_large: true }),
        Err(ClefError::Transport { msg, timed_out }) => Err(UpErr { msg, timed_out, too_large: false }),
        Err(ClefError::Unusable(m)) => Ok(Upstream { status: 502, headers: json_headers(), body: error_body("bad_gateway", &format!("the Clef response was unusable: {m}")) }),
    }
}

/// A response to the client: the upstream's end-to-end headers (every value), tagged `x-understudy`. Its own framing
/// is dropped (`Content-Length` stays only on a 304, where it describes the representation, RFC 9110 8.6).
fn reply(status: u16, headers: &[(String, String)], body: Vec<u8>, tag: &str) -> http::Response {
    let keep_len = status == 304;
    let mut h: Vec<(String, String)> = end_to_end(headers).into_iter().filter(|(k, _)| !k.eq_ignore_ascii_case("x-understudy")).collect();
    if keep_len {
        h.extend(headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case("content-length")).cloned());
    }
    h.push(("x-understudy".into(), tag.into()));
    http::Response { status, headers: h, body, stream: None }
}

fn json_reply(status: u16, body: Vec<u8>, tag: &str) -> http::Response {
    reply(status, &[("content-type".into(), "application/json".into())], body, tag)
}

fn error_body(kind: &str, message: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({"error": {"type": kind, "message": message}})).unwrap()
}

// ---- the HTTP handler ----------------------------------------------------------------------------------------

fn iso_now() -> String {
    let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let (days, rem) = ((d.as_secs() / 86400) as i64, d.as_secs() % 86400);
    // Howard Hinnant's civil_from_days
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z", rem / 3600, rem % 3600 / 60, rem % 60, d.subsec_millis())
}

fn ms(d: Duration) -> f64 {
    (d.as_secs_f64() * 1e6).round() / 1e3
}

fn lock_wait<T>(m: &Mutex<T>, wait: Duration) -> Option<MutexGuard<'_, T>> {
    let end = Instant::now() + wait;
    loop {
        match m.try_lock() {
            Ok(g) => return Some(g),
            Err(TryLockError::Poisoned(_)) => return None,
            Err(TryLockError::WouldBlock) => {
                if Instant::now() >= end {
                    return None;
                }
                std::thread::sleep(Duration::from_micros(100));
            }
        }
    }
}

fn usage_of(body: &[u8]) -> Value {
    serde_json::from_slice::<Value>(body).ok().and_then(|v| v.get("usage").cloned()).unwrap_or(Value::Null)
}

/// The request as the capture log records it: a Decisions request as the caller sent it, not its translation.
fn captured_request(is_decisions: bool, parsed: &Value) -> Value {
    match parsed.get(decisions::ORIGINAL) {
        Some(orig) if is_decisions => orig.clone(),
        _ => parsed.clone(),
    }
}

fn bodies_json(raw: &[u8]) -> Value {
    serde_json::from_slice::<Value>(raw).unwrap_or_else(|_| Value::String(String::from_utf8_lossy(raw).into_owned()))
}

type After = http::After;
type Handled = (http::Response, Option<After>);

/// A request Understudy refused before any lead call (no listener key, an unknown path or model, a bad body, a tenant
/// header problem): the response, and its capture line (`kind: "rejected"`) written after it, like any other request's.
fn rejected(sh: &Arc<Shared>, path: &str, model: Option<&str>, status: u16, kind: &str, message: &str) -> Handled {
    let mut r = json_reply(status, error_body(kind, message), "error");
    if status == 401 {
        r.headers.push(("www-authenticate".into(), "Bearer".into()));
    }
    if sh.log.is_none() {
        return (r, None);
    }
    let mut entry = Map::new();
    entry.insert("ts".into(), json!(iso_now()));
    entry.insert("kind".into(), json!("rejected"));
    entry.insert("path".into(), json!(path));
    if let Some(m) = model {
        entry.insert("model".into(), json!(m));
    }
    entry.insert("status".into(), json!(status));
    entry.insert("error".into(), json!(kind));
    entry.insert("message".into(), json!(message));
    sh.active.fetch_add(1, Relaxed);
    let sh = sh.clone();
    (r, Some(Box::new(move || {
        let s2 = sh.clone();
        sh.post_work(Box::new(move || s2.log(entry)))
    })))
}

fn handle(sh: &Arc<Shared>, rq: http::Request) -> Handled {
    let t0 = Instant::now();
    let path = rq.target.split('?').next().unwrap_or("").to_string();
    let post = rq.method == "POST";
    if (post, path.as_str()) == (false, "/healthz") {
        return (healthz(sh), None);
    }
    // the listener key, when one is required, before anything else is read or answered
    let Ok(key_in_auth) = sh.listener_auth(&rq.headers) else {
        sh.stats.unauthorized.fetch_add(1, Relaxed);
        return rejected(sh, &path, None, 401, "unauthorized", "this understudy requires a listener key: X-Understudy-Key or Authorization: Bearer");
    };
    match (post, path.as_str()) {
        (false, "/status" | "/understudy/status") => return (json_reply(200, serde_json::to_vec_pretty(&status_json(sh)).unwrap(), "local"), None),
        (false, "/metrics") => return (reply(200, &[("content-type".into(), crate::metrics::CONTENT_TYPE.into())], metrics_text(sh).into_bytes(), "local"), None),
        (true, "/v1/systemone" | "/systemone" | "/v1/decisions" | "/decisions") => {}
        (_, "/healthz" | "/status" | "/understudy/status" | "/metrics" | "/v1/systemone" | "/systemone" | "/v1/decisions" | "/decisions") => return rejected(sh, &path, None, 404, "not_found", "understudy serves POST /v1/systemone (alias /systemone), POST /v1/decisions (alias /decisions), GET /healthz, GET /status, and GET /metrics"),
        _ => {
            sh.stats.rejected.fetch_add(1, Relaxed);
            return rejected(sh, &path, None, 404, "not_found", "Understudy handles only /v1/systemone and /v1/decisions; this path is not forwarded");
        }
    }
    let decisions_api = path.ends_with("/decisions");
    sh.stats.requests.fetch_add(1, Relaxed);
    let mut client_headers = rq.headers.clone();
    // the listener key is Understudy's, never the lead's
    client_headers.retain(|(k, _)| !k.eq_ignore_ascii_case("x-understudy-key") && !(key_in_auth && k.eq_ignore_ascii_case("authorization")));
    let group = rq.header("x-understudy-group").map(|g| format!("{g}#{}", sh.seq.fetch_add(1, Relaxed)));
    let mut raw = rq.body;
    // A compressed body (the TypeSafe SDK zstd-compresses requests of 1 KiB or more) is read for routing and learning;
    // the upstream still gets the original bytes and the `Content-Encoding` header.
    let decoded = match decode_body(rq.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("content-encoding")).map(|(_, v)| v.as_str()), &raw, sh.cfg.max_body) {
        Ok(d) => d,
        Err(m) => {
            sh.stats.rejected.fetch_add(1, Relaxed);
            return rejected(sh, &path, None, 400, "invalid_request", &m);
        }
    };
    let parsed: Option<Value> = serde_json::from_slice(decoded.as_deref().unwrap_or(&raw)).ok();
    let model = parsed.as_ref().and_then(|v| v.get("model")).and_then(Value::as_str).map(String::from);
    let (Some(parsed), Some(model)) = (parsed, model) else {
        sh.stats.rejected.fetch_add(1, Relaxed);
        return rejected(sh, &path, None, 400, "invalid_request", "understudy routes by the request's model: the body must be a JSON object with a string model");
    };
    let Some(mut route) = sh.route(&model).cloned() else {
        sh.stats.rejected.fetch_add(1, Relaxed);
        return rejected(sh, &path, Some(&model), 400, "unknown_model", &format!("no upstream is configured for model {model:?}"));
    };
    // a Decisions request goes only to a Decisions lead, and a System One request only to a System One one
    if decisions_api != route.decisions {
        sh.stats.rejected.fetch_add(1, Relaxed);
        let msg = if decisions_api {
            format!("model {model:?} is routed to {:?}, a System One lead; POST /v1/decisions needs an OpenAI Decisions route (a lead URL ending in /decisions, --decisions-route, or kind = \"decisions\")", route.name)
        } else {
            format!("model {model:?} is routed to {:?}, an OpenAI Decisions lead; send Decisions requests to POST /v1/decisions", route.name)
        };
        return rejected(sh, &path, Some(&model), 400, "invalid_request", &msg);
    }
    // learning reads a Decisions request as the System One question set it means; the lead still gets the original bytes
    let parsed = if route.decisions { decisions::to_systemone(&parsed) } else { parsed };
    if let (Some(d), true) = (decoded, route.chat.is_some() || route.clef.is_some()) {
        // a chat or clef route builds its own call from the decoded request
        raw = d;
        client_headers.retain(|(k, _)| !k.eq_ignore_ascii_case("content-encoding"));
    }
    if let Some(h) = &sh.cfg.tenant_header {
        let values: Vec<&str> = client_headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case(h)).map(|(_, v)| v.trim()).collect();
        // one value or none: with two, the lead may answer for a tenant other than the one whose learners would learn it
        if values.len() > 1 {
            sh.stats.rejected.fetch_add(1, Relaxed);
            return rejected(sh, &path, Some(&model), 400, "invalid_request", &format!("the tenant header {h} appears more than once; send it once"));
        }
        let value = values.first().copied().filter(|v| !v.is_empty());
        if value.is_none() && sh.cfg.require_tenant {
            sh.stats.rejected.fetch_add(1, Relaxed);
            return rejected(sh, &path, Some(&model), 400, "invalid_request", &format!("the tenant header {h} is required"));
        }
        route.tenant = value.map(tenant_id);
    }
    let fwd = upstream_headers(&route, &client_headers);
    let mode = sh.cfg.mode;
    let caller = caller_id(&route, &model, &client_headers);
    let local_ok = sh.may_answer_locally(&route, &caller);
    // `--question-policy`: a question it does not let answer locally forwards the whole request (and it still learns)
    let policy_ok = sh.cfg.question_policy.is_none() || !matches!(mode, ServeMode::Serve | ServeMode::Race) || sh.policy_allows(&model, &question_infos(&parsed));
    let parsed = Arc::new(parsed);
    let mut entry = Map::new();
    entry.insert("ts".into(), json!(iso_now()));
    entry.insert("kind".into(), json!("request"));
    entry.insert("model".into(), json!(model));
    entry.insert("upstream".into(), json!(route.name));
    entry.insert("mode".into(), json!(mode.name()));
    entry.insert("request_bytes".into(), json!(raw.len()));
    if route.decisions {
        entry.insert("api".into(), json!("decisions"));
    }
    if let Some(g) = &group {
        entry.insert("group".into(), json!(g));
    }
    if !policy_ok {
        sh.stats.policy_forwarded.fetch_add(1, Relaxed);
        entry.insert("policy_forwarded".into(), json!(true));
    }
    // Work after the response is on the wire: capture logging, queueing for the learners, audits.
    let work = |sh: &Arc<Shared>, f: Box<dyn FnOnce() + Send>| -> Option<After> {
        sh.active.fetch_add(1, Relaxed); // counted now, not when it runs after the response: see `post_work`
        let sh = sh.clone();
        Some(Box::new(move || sh.post_work(f)))
    };

    // race: the lead call starts now; the local answer is computed beside it
    let mut raced: Option<Race> = None;
    if mode == ServeMode::Race {
        if sh.race_inflight.fetch_add(1, Relaxed) >= sh.cfg.race_max_inflight {
            sh.race_inflight.fetch_sub(1, Relaxed);
            sh.stats.race_capped.fetch_add(1, Relaxed);
            entry.insert("race_capped".into(), json!(true));
        } else {
            raced = Some(Race::start(sh, &route, &model, &fwd, &raw, &parsed, local_ok, policy_ok));
        }
    }
    let mut local_ms: Option<f64> = None;
    let mut early: Option<(Result<Upstream, UpErr>, f64)> = None;
    if let Some(r) = &mut raced {
        let rid = sh.seq.fetch_add(1, Relaxed);
        entry.insert("race_id".into(), json!(rid));
        loop {
            match r.rx.recv() {
                Ok(Ev::Local(ans, took, withheld)) => {
                    local_ms = Some(took);
                    if withheld {
                        sh.stats.local_unverified.fetch_add(1, Relaxed);
                        entry.insert("caller_unverified".into(), json!(true));
                    }
                    let Some((body, preds, served)) = ans else { continue };
                    sh.stats.local.fetch_add(1, Relaxed);
                    sh.stats.race_local.fetch_add(1, Relaxed);
                    let r = raced.take().unwrap();
                    let took = t0.elapsed();
                    sh.latency.local.observe(took);
                    entry.insert("routed".into(), json!("local"));
                    entry.insert("status".into(), json!(200));
                    entry.insert("latency_ms".into(), json!(ms(took)));
                    entry.insert("local_ms".into(), json!(local_ms));
                    entry.insert("upstream_ms".into(), Value::Null);
                    entry.insert("lead_ms".into(), Value::Null);
                    entry.insert("usage".into(), json!({"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}));
                    let resp = reply(200, &[("content-type".into(), "application/json".into())], body.clone(), "local");
                    let qi = r.infos;
                    // the lead's answer is still coming: it becomes the audit (counted as active work, so idle waits for it)
                    sh.active.fetch_add(1, Relaxed);
                    let (shf, route2, model2, parsed2, qi2, group2) = (sh.clone(), route.clone(), model.clone(), parsed.clone(), qi.clone(), group.clone());
                    let (rx, t_lead) = (r.rx, r.started);
                    std::thread::spawn(move || {
                        race_finish(&shf, route2, model2, rx, t_lead, parsed2, qi2, group2, served, rid, local_ms, caller);
                        shf.active.fetch_sub(1, Relaxed);
                    });
                    let (sh2, dec) = (sh.clone(), route.decisions);
                    let (route3, model3) = (route.clone(), model.clone());
                    let after = work(sh, Box::new(move || {
                        let sh = sh2;
                        if let Some(ns) = sh.find_namespace(&route3, &model3) {
                            count_questions(&sh, &ns.core, &qi, Routed::Local, took);
                        }
                        entry.insert("state_sha".into(), json!(state_hash(parsed.get("state").unwrap_or(&Value::Null))));
                        let qs: Vec<Value> = qi.iter().zip(&preds).map(|(i, p)| {
                            let mut v = json!({"name": i.name, "spec_hash": i.spec_hash, "type": i.qtype, "opaque": false});
                            v["understudent"] = p.json(i.question.as_ref().unwrap());
                            v
                        }).collect();
                        entry.insert("questions".into(), json!(qs));
                        if sh.cfg.capture_bodies {
                            entry.insert("request".into(), captured_request(dec, &parsed));
                            entry.insert("response".into(), bodies_json(&body));
                        }
                        sh.log(entry);
                    }));
                    return (resp, after);
                }
                Ok(Ev::Lead(res, up_ms)) => {
                    early = Some((res, up_ms));
                    break;
                }
                Err(_) => {
                    early = Some((Err(UpErr { msg: "the race's lead thread ended without an answer".into(), timed_out: false, too_large: false }), ms(t0.elapsed())));
                    break;
                }
            }
        }
        sh.stats.race_lead.fetch_add(1, Relaxed);
        entry.insert("local_ms".into(), json!(local_ms));
    }
    // the lead answered first, for a caller it has not accepted: whether a local answer was withheld from them is known
    // once the local computation ends, which the post-response work waits for (the response does not)
    let mut pending_local: Option<Receiver<Ev>> = None;
    let race_infos = raced.take().map(|r| {
        if !local_ok && local_ms.is_none() {
            pending_local = Some(r.rx);
        }
        r.infos
    });

    // serve: answer locally when every question may be (race falls back to this past `--race-max-inflight`)
    let mut infos: Option<Vec<QInfo>> = race_infos;
    if mode == ServeMode::Serve || (mode == ServeMode::Race && entry.contains_key("race_capped")) {
        let qi = question_infos(&parsed);
        let local = if !policy_ok {
            None
        } else if local_ok {
            try_local(sh, &route, &model, &parsed, &qi)
        } else {
            if try_local(sh, &route, &model, &parsed, &qi).is_some() {
                sh.stats.local_unverified.fetch_add(1, Relaxed);
                entry.insert("caller_unverified".into(), json!(true));
            }
            None
        };
        if let Some((body, preds, served)) = local {
            sh.stats.local.fetch_add(1, Relaxed);
            let took = t0.elapsed();
            sh.latency.local.observe(took);
            entry.insert("routed".into(), json!("local"));
            entry.insert("status".into(), json!(200));
            entry.insert("latency_ms".into(), json!(ms(took)));
            entry.insert("upstream_ms".into(), Value::Null);
            entry.insert("usage".into(), json!({"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}));
            let audit = sh.cfg.audit_rate > 0.0 && sh.rand01() < sh.cfg.audit_rate;
            let resp = reply(200, &[("content-type".into(), "application/json".into())], body.clone(), "local");
            let (sh2, route2) = (sh.clone(), route.clone());
            let after = work(sh, Box::new(move || {
                let sh = sh2;
                if let Some(ns) = sh.find_namespace(&route2, &model) {
                    count_questions(&sh, &ns.core, &qi, Routed::Local, took);
                }
                entry.insert("state_sha".into(), json!(state_hash(parsed.get("state").unwrap_or(&Value::Null))));
                let qs: Vec<Value> = qi.iter().zip(&preds).map(|(i, p)| {
                    let mut v = json!({"name": i.name, "spec_hash": i.spec_hash, "type": i.qtype, "opaque": false});
                    v["understudent"] = p.json(i.question.as_ref().unwrap());
                    v
                }).collect();
                entry.insert("questions".into(), json!(qs));
                if sh.cfg.capture_bodies {
                    entry.insert("request".into(), captured_request(route2.decisions, &parsed));
                    entry.insert("response".into(), bodies_json(&body));
                }
                sh.log(entry);
                if audit {
                    spawn_audit(&sh, route2, model, raw, parsed, qi, fwd, group, served, caller);
                }
            }));
            return (resp, after);
        }
        infos = Some(qi);
    }

    // forward the original bytes
    let (result, up_ms) = match early {
        Some(e) => e,
        None => {
            let t_up = Instant::now();
            let r = call_upstream(&sh.agent, &route, &fwd, &raw, sh.cfg.max_response);
            (r, ms(t_up.elapsed()))
        }
    };
    let took = t0.elapsed();
    sh.latency.lead.observe(took);
    entry.insert("routed".into(), json!("lead"));
    entry.insert("latency_ms".into(), json!(ms(took)));
    entry.insert("upstream_ms".into(), json!(up_ms));
    if mode == ServeMode::Race {
        entry.insert("lead_ms".into(), json!(up_ms));
    }
    let up = match result {
        Ok(u) => u,
        Err(UpErr { msg, timed_out, too_large }) => {
            sh.stats.upstream_errors.fetch_add(1, Relaxed);
            let status = if timed_out { 504 } else { 502 };
            entry.insert("status".into(), json!(status));
            entry.insert("error".into(), json!(msg));
            if too_large {
                sh.stats.response_too_large.fetch_add(1, Relaxed);
                entry.insert("response_too_large".into(), json!(true));
            }
            let resp = json_reply(status, error_body(if too_large { "upstream_response_too_large" } else { "upstream_unreachable" }, &msg), "error");
            let sh2 = sh.clone();
            let after = work(sh, Box::new(move || {
                note_withheld(&sh2, pending_local, &mut entry);
                let qs = infos.unwrap_or_else(|| question_infos(&parsed));
                entry.insert("questions".into(), json!(basic_questions(&qs)));
                sh2.log(entry);
            }));
            return (resp, after);
        }
    };
    sh.stats.lead.fetch_add(1, Relaxed);
    entry.insert("status".into(), json!(up.status));
    sh.caller_seen(&route, caller, up.status);
    let Upstream { status, headers, body } = up;
    let resp = reply(status, &headers, body.clone(), "lead");
    let (sh2, route2) = (sh.clone(), route);
    let after = work(sh, Box::new(move || {
        let sh = sh2;
        note_withheld(&sh, pending_local, &mut entry);
        let infos = infos.unwrap_or_else(|| question_infos(&parsed));
        // an encoded response (the caller asked for gzip, say) is relayed as it came; learning reads a decoded copy
        let (body, unreadable) = match plain_response(&headers, &body, sh.cfg.max_response) {
            Ok(b) => (b.into_owned(), None),
            Err(m) => (vec![], Some(m)),
        };
        // a Decisions lead's answers are read as the System One answers they mean; the capture log keeps the original
        let learned = if route2.decisions && (200..300).contains(&status) { decisions::lead_answers(&parsed[decisions::ORIGINAL], &body) } else { None };
        entry.insert("usage".into(), usage_of(learned.as_deref().unwrap_or(&body)));
        if sh.cfg.capture_bodies {
            entry.insert("request".into(), captured_request(route2.decisions, &parsed));
            entry.insert("response".into(), bodies_json(&body));
        }
        // a 2xx that is not a Decisions response is relayed but teaches nothing (it is never read as System One)
        let body = if route2.decisions { learned.unwrap_or_default() } else { body };
        if mode == ServeMode::Forward {
            entry.insert("state_sha".into(), json!(state_hash(parsed.get("state").unwrap_or(&Value::Null))));
            entry.insert("questions".into(), json!(basic_questions(&infos)));
            sh.log(entry);
            return;
        }
        // shadow, serve and race learn from the lead's answers. A namespace is made only by a successful answer for this
        // model (one with an `answers` object); anything else is predicted from an existing namespace or just logged.
        let answered = (200..300).contains(&status) && serde_json::from_slice::<Value>(&body).ok().is_some_and(|v| v.get("answers").is_some_and(Value::is_object));
        let ns = if answered { sh.namespace(&route2, &model) } else { sh.find_namespace(&route2, &model) };
        let Some(ns) = ns else {
            entry.insert("state_sha".into(), json!(state_hash(parsed.get("state").unwrap_or(&Value::Null))));
            let why = match &unreadable {
                Some(m) => format!("not learned: {m}"),
                None if answered => "forward-only: --max-namespaces reached".into(),
                None => "not learned: the lead did not give an answer".into(),
            };
            entry.insert("learning".into(), json!(why));
            entry.insert("questions".into(), json!(basic_questions(&infos)));
            sh.log(entry);
            return;
        };
        count_questions(&sh, &ns.core, &infos, Routed::Lead, took);
        let body = if answered { body } else { vec![] };
        sh.enqueue(&ns, Job { entry, req: parsed, infos, status, body, group, served: None });
    }));
    (resp, after)
}

/// An upstream response body as the learners read it: decoded when its `Content-Encoding` is `gzip`, `x-gzip`, `deflate`,
/// or `zstd` (codings applied in order are undone in reverse), the body itself when it has none. The caller still gets
/// the original bytes and header; this copy is only for learning, audits, `usage`, and the capture log. A coding it
/// cannot read, or a decoded body over `max` bytes, is an Err that says so.
fn plain_response<'a>(headers: &[(String, String)], body: &'a [u8], max: usize) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    use std::borrow::Cow;
    let codings: Vec<String> = headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("content-encoding"))
        .flat_map(|(_, v)| v.split(','))
        .map(|c| c.trim().to_ascii_lowercase())
        .filter(|c| !c.is_empty() && c != "identity")
        .collect();
    if codings.is_empty() {
        return Ok(Cow::Borrowed(body));
    }
    let mut cur = body.to_vec();
    for c in codings.iter().rev() {
        let mut out = vec![];
        let read = match c.as_str() {
            "gzip" | "x-gzip" => flate2::read::MultiGzDecoder::new(&cur[..]).take(max as u64 + 1).read_to_end(&mut out),
            "deflate" => flate2::read::ZlibDecoder::new(&cur[..]).take(max as u64 + 1).read_to_end(&mut out),
            "zstd" => {
                let window = (max as u64).max(8 << 20);
                let mut dec = ruzstd::decoding::StreamingDecoder::new_with_max_window_size(&cur[..], window).map_err(|e| format!("the zstd response is unreadable: {e}"))?;
                (&mut dec).take(max as u64 + 1).read_to_end(&mut out)
            }
            other => return Err(format!("the response's Content-Encoding {other:?} can't be read for learning (gzip, deflate, and zstd can)")),
        };
        read.map_err(|e| format!("the {c} response is unreadable: {e}"))?;
        if out.len() > max {
            return Err(format!("the decoded response is over the {max}-byte limit (--max-response-mib)"));
        }
        cur = out;
    }
    Ok(Cow::Owned(cur))
}

/// The request body decoded, when its `Content-Encoding` is `zstd` (None when it has none). Other codings are refused
/// with a message that says so; a decoded body over `max` bytes is refused too.
fn decode_body(encoding: Option<&str>, raw: &[u8], max: usize) -> Result<Option<Vec<u8>>, String> {
    let enc = encoding.map(|e| e.trim().to_ascii_lowercase()).unwrap_or_default();
    match enc.as_str() {
        "" | "identity" => Ok(None),
        "zstd" => {
            // the decoder holds a whole declared window before it yields a byte, so a frame may not declare one over the
            // body budget (or 8 MiB, the window every zstd encoder is allowed to use, so ordinary clients still work)
            let window = (max as u64).max(8 << 20);
            let mut dec = ruzstd::decoding::StreamingDecoder::new_with_max_window_size(raw, window).map_err(|e| format!("the zstd request body is unreadable: {e}"))?;
            let mut out = vec![];
            (&mut dec).take(max as u64 + 1).read_to_end(&mut out).map_err(|e| format!("the zstd request body is unreadable: {e}"))?;
            if out.len() > max {
                return Err("the decompressed request body is over --max-body-mib".into());
            }
            Ok(Some(out))
        }
        other => Err(format!("understudy reads request bodies with Content-Encoding zstd or none, not {other:?}")),
    }
}

/// What the race's two threads report to the request thread.
enum Ev {
    /// The local answer when every question may be answered locally (None otherwise), the ms it took, and whether a
    /// local answer was withheld because the lead has not accepted the caller (who is forwarded instead).
    Local(Option<(Vec<u8>, Vec<QPred>, Served)>, f64, bool),
    /// The lead call's result and the ms it took.
    Lead(Result<Upstream, UpErr>, f64),
}

/// One `race` request in flight: the lead call and the local computation run on their own threads, so the request
/// thread adds nothing to the lead's latency and answers as soon as a usable result exists.
struct Race {
    rx: Receiver<Ev>,
    started: Instant,
    infos: Vec<QInfo>,
}

impl Race {
    /// Start the lead call (counted in `race_inflight` by the caller, released when it ends) and the local computation.
    #[allow(clippy::too_many_arguments)]
    fn start(sh: &Arc<Shared>, route: &Route, model: &str, fwd: &[(String, String)], raw: &[u8], parsed: &Arc<Value>, local_ok: bool, policy_ok: bool) -> Race {
        let (tx, rx) = std::sync::mpsc::channel();
        let started = Instant::now();
        let infos = question_infos(parsed);
        {
            let (sh, route, fwd, raw, tx) = (sh.clone(), route.clone(), fwd.to_vec(), raw.to_vec(), tx.clone());
            std::thread::spawn(move || {
                let t = Instant::now();
                let r = call_upstream(&sh.agent, &route, &fwd, &raw, sh.cfg.max_response);
                let took = ms(t.elapsed());
                sh.race_inflight.fetch_sub(1, Relaxed);
                let _ = tx.send(Ev::Lead(r, took));
            });
        }
        {
            let (sh, route, model, parsed, infos) = (sh.clone(), route.clone(), model.to_string(), parsed.clone(), infos.clone());
            std::thread::spawn(move || {
                let t = Instant::now();
                let ans = if policy_ok { try_local(&sh, &route, &model, &parsed, &infos) } else { None };
                let withheld = !local_ok && ans.is_some();
                let _ = tx.send(Ev::Local(if local_ok { ans } else { None }, ms(t.elapsed()), withheld));
            });
        }
        Race { rx, started, infos }
    }
}

/// `race`, when the lead answered a caller it had not accepted before the local computation ended: wait for it, and count
/// and mark the request as `local_unverified` when a local answer was withheld, as `serve` does.
fn note_withheld(sh: &Shared, pending: Option<Receiver<Ev>>, entry: &mut Map<String, Value>) {
    let Some(rx) = pending else { return };
    while let Ok(ev) = rx.recv() {
        if let Ev::Local(_, _, withheld) = ev {
            if withheld {
                sh.stats.local_unverified.fetch_add(1, Relaxed);
                entry.insert("caller_unverified".into(), json!(true));
            }
            return;
        }
    }
}

/// A local answer was returned: wait for the lead call, which is only an audit and a learning example now (never
/// returned). A lead error is logged and nothing else.
#[allow(clippy::too_many_arguments)]
fn race_finish(sh: &Arc<Shared>, route: Route, model: String, rx: Receiver<Ev>, started: Instant, parsed: Arc<Value>, infos: Vec<QInfo>, group: Option<String>, served: Served, rid: u64, local_ms: Option<f64>, caller: [u8; 32]) {
    let (r, took) = loop {
        match rx.recv() {
            Ok(Ev::Lead(r, took)) => break (r, took),
            Ok(Ev::Local(..)) => continue,
            Err(_) => break (Err(UpErr { msg: "the race's lead thread ended without an answer".into(), timed_out: false, too_large: false }), ms(started.elapsed())),
        }
    };
    let mut entry = Map::new();
    entry.insert("race_id".into(), json!(rid));
    entry.insert("mode".into(), json!("race"));
    entry.insert("routed".into(), json!("local"));
    entry.insert("local_ms".into(), json!(local_ms));
    entry.insert("lead_ms".into(), json!(took));
    complete_audit(sh, route, model, r, took, parsed, infos, group, served, entry, caller);
}

/// `serve` mode's local answer: the response bytes, the predictions and what was served, when every question is a
/// known learner that is graduated and eligible. Waits at most `local_wait` for the namespace (learning holds it);
/// otherwise None and the request is forwarded. Never creates a namespace.
fn try_local(sh: &Arc<Shared>, route: &Route, model: &str, req: &Value, infos: &[QInfo]) -> Option<(Vec<u8>, Vec<QPred>, Served)> {
    if infos.is_empty() || infos.iter().any(|i| i.question.is_none()) {
        return None;
    }
    let state = req.get("state")?;
    let ns = sh.find_namespace(route, model)?;
    let Some(mut guard) = lock_wait(&ns.core.proxy, sh.cfg.local_wait) else {
        sh.stats.local_busy.fetch_add(1, Relaxed);
        return None;
    };
    let p = guard.as_mut()?;
    let mut sis: Vec<usize> = vec![];
    let mut at: Vec<usize> = vec![];
    for i in infos {
        let si = p.understudents.iter().position(|s| s.key == i.spec_hash)?;
        at.push(sis.iter().position(|&x| x == si).unwrap_or_else(|| {
            sis.push(si);
            sis.len() - 1
        }));
    }
    let preds = predict(p, state, &sis).ok()?;
    if !preds.iter().all(|q| q.local) {
        return None;
    }
    let mut answers = Map::new();
    let mut label_of: Vec<usize> = vec![0; sis.len()];
    for (k, &si) in sis.iter().enumerate() {
        label_of[k] = p.understudents[si].question.answer_object_normalized(preds[k].probs.as_ref()?).1;
    }
    for (i, &k) in infos.iter().zip(&at) {
        answers.insert(i.name.clone(), p.understudents[sis[k]].question.answer_object_normalized(preds[k].probs.as_ref()?).0);
    }
    let body = if route.decisions {
        serde_json::to_vec(&decisions::local_response(model, req.get(decisions::ORIGINAL)?, &answers)?).ok()?
    } else {
        serde_json::to_vec(&json!({
            "model": model,
            "answers": answers,
            "usage": {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0},
        }))
        .ok()?
    };
    let out = at.iter().map(|&k| QPred { probs: preds[k].probs.clone(), eligible: preds[k].eligible, novel: preds[k].novel, demoted: preds[k].demoted, local: true, mode: preds[k].mode.clone(), readout: preds[k].readout.clone(), tier: preds[k].tier }).collect();
    let per = sis.iter().enumerate().map(|(k, &si)| { let key = p.understudents[si].key.clone(); ServedQ { fit_version: ns.core.version(&key), spec_hash: key, tier: preds[k].tier, label: label_of[k] } }).collect();
    let served = Served { per };
    Some((body, out, served))
}

/// Audit a local answer: send the same request to the lead in the background and learn from (and audit against)
/// its answer. At most `max_audits` run at once; the rest are skipped.
#[allow(clippy::too_many_arguments)]
fn spawn_audit(sh: &Arc<Shared>, route: Route, model: String, raw: Vec<u8>, parsed: Arc<Value>, infos: Vec<QInfo>, fwd: Vec<(String, String)>, group: Option<String>, served: Served, caller: [u8; 32]) {
    if sh.audits_inflight.fetch_add(1, Relaxed) >= sh.cfg.max_audits {
        sh.audits_inflight.fetch_sub(1, Relaxed);
        sh.stats.audits_skipped.fetch_add(1, Relaxed);
        return;
    }
    sh.stats.audits.fetch_add(1, Relaxed);
    let sh = sh.clone();
    std::thread::spawn(move || {
        let t = Instant::now();
        let r = call_upstream(&sh.agent, &route, &fwd, &raw, sh.cfg.max_response);
        let mut entry = Map::new();
        entry.insert("mode".into(), json!("serve"));
        entry.insert("routed".into(), json!("lead"));
        complete_audit(&sh, route, model, r, ms(t.elapsed()), parsed, infos, group, served, entry, caller);
        // released only once the audit is queued (or logged): until then it is outstanding work for `wait_idle` and
        // shutdown, never a gap between the lead's answer and the learning queue
        sh.audits_inflight.fetch_sub(1, Relaxed);
    });
}

/// Finish a background audit's capture entry and queue it as a learning job (an upstream error is only logged).
/// `entry` already holds the caller's `mode`, `routed` and any extra fields. The lead's status is what it said about the
/// caller's credentials too: a 401 or 403 revokes them at once, so the caller's next request is forwarded.
#[allow(clippy::too_many_arguments)]
fn complete_audit(sh: &Arc<Shared>, route: Route, model: String, r: Result<Upstream, UpErr>, took_ms: f64, parsed: Arc<Value>, infos: Vec<QInfo>, group: Option<String>, served: Served, mut entry: Map<String, Value>, caller: [u8; 32]) {
    entry.insert("ts".into(), json!(iso_now()));
    entry.insert("kind".into(), json!("audit"));
    entry.insert("model".into(), json!(model));
    entry.insert("upstream".into(), json!(route.name));
    entry.insert("upstream_ms".into(), json!(took_ms));
    match r {
        Ok(u) => {
            sh.caller_seen(&route, caller, u.status);
            entry.insert("status".into(), json!(u.status));
            let body = match plain_response(&u.headers, &u.body, sh.cfg.max_response) {
                Ok(b) => b.into_owned(),
                Err(m) => {
                    entry.insert("learning".into(), json!(format!("audit not learned: {m}")));
                    entry.insert("questions".into(), json!(basic_questions(&infos)));
                    sh.log(entry);
                    return;
                }
            };
            let body = if route.decisions { (200..300).contains(&u.status).then(|| decisions::lead_answers(&parsed[decisions::ORIGINAL], &body)).flatten().unwrap_or_default() } else { body };
            entry.insert("usage".into(), usage_of(&body));
            match sh.find_namespace(&route, &model) {
                Some(ns) => sh.enqueue(&ns, Job { entry, req: parsed, infos, status: u.status, body, group, served: Some(served) }),
                None => {
                    entry.insert("learning".into(), json!("audit not learned: the namespace is gone"));
                    entry.insert("questions".into(), json!(basic_questions(&infos)));
                    sh.log(entry);
                }
            }
        }
        Err(e) => {
            entry.insert("error".into(), json!(e.msg));
            entry.insert("questions".into(), json!(basic_questions(&infos)));
            sh.log(entry);
        }
    }
}

/// `GET /healthz`: `ok`, or a 503 naming each namespace that can never learn (its proxy failed to build). The errors
/// themselves are only in `/status`, which the listener key guards.
fn healthz(sh: &Arc<Shared>) -> http::Response {
    let failed: Vec<String> = sh
        .nss
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .filter(|ns| ns.core.error.lock().unwrap_or_else(|e| e.into_inner()).is_some())
        .map(|ns| format!("route {} model {}", ns.core.route, ns.core.model))
        .collect();
    let (status, body) = if failed.is_empty() {
        (200, "ok\n".to_string())
    } else {
        (503, format!("unhealthy: {} namespace(s) cannot learn ({}); GET /status shows each error\n", failed.len(), failed.join(", ")))
    };
    reply(status, &[("content-type".into(), "text/plain".into())], body.into_bytes(), "local")
}

fn status_json(sh: &Arc<Shared>) -> Value {
    let s = &sh.stats;
    let policy = sh.policy.read().unwrap_or_else(|e| e.into_inner()).clone();
    let nss: Vec<Value> = sh
        .nss
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .map(|ns| {
            // the cached view: never waits for, or reports, a worker holding the namespace
            let learners: Value = ns
                .core
                .metrics
                .view()
                .map(|v| {
                    v.iter()
                        .map(|u| {
                            let mut j = json!({"spec_hash": u.spec_hash, "state": u.state, "examples": u.examples, "type": u.qtype});
                            if !u.labels.is_null() {
                                j["labels"] = u.labels.clone();
                            }
                            if let Some(pol) = policy.as_ref() {
                                j["policy"] = json!(pol.verdict(&ns.core.model, &u.spec_hash).name());
                            }
                            j
                        })
                        .collect::<Vec<_>>()
                })
                .into();
            json!({"namespace": ns.core.key, "route": ns.core.route, "model": ns.core.model, "identity": ns.core.identity, "error": ns.core.error.lock().unwrap_or_else(|e| e.into_inner()).clone(), "pending": ns.core.pending.load(Relaxed), "fit_version": ns.core.fit_version.load(Relaxed), "learners": learners})
        })
        .collect();
    json!({
        "mode": sh.cfg.mode.name(),
        "requests": s.requests.load(Relaxed), "local": s.local.load(Relaxed), "lead": s.lead.load(Relaxed),
        "upstream_errors": s.upstream_errors.load(Relaxed), "rejected": s.rejected.load(Relaxed),
        "learn_queued": s.queued.load(Relaxed), "learn_dropped": s.dropped.load(Relaxed), "learned": s.learned.load(Relaxed),
        "learn_errors": s.learn_errors.load(Relaxed), "audits": s.audits.load(Relaxed), "audits_skipped": s.audits_skipped.load(Relaxed),
        "race_local": s.race_local.load(Relaxed), "race_lead": s.race_lead.load(Relaxed), "race_capped": s.race_capped.load(Relaxed), "race_inflight": sh.race_inflight.load(Relaxed),
        "local_busy": s.local_busy.load(Relaxed), "namespaces_refused": s.ns_refused.load(Relaxed), "learners_refused": s.learners_refused.load(Relaxed),
        "post_dropped": s.post_dropped.load(Relaxed), "response_too_large": s.response_too_large.load(Relaxed),
        "unauthorized": s.unauthorized.load(Relaxed), "local_unverified": s.local_unverified.load(Relaxed),
        "policy_forwarded": s.policy_forwarded.load(Relaxed), "snapshot_errors": s.snapshot_errors.load(Relaxed),
        "question_policy": sh.cfg.question_policy.as_ref().map(|f| json!({
            "file": f.display().to_string(), "rules": policy.as_ref().map(|p| p.rules()), "require_approval": sh.cfg.require_approval,
            "reload_error": sh.policy_error.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        })),
        "namespaces": nss,
    })
}

/// `GET /metrics`: the counters of `GET /status`, latency histograms, and each namespace's learners and questions, in the
/// Prometheus text format. It reads atomics and the namespaces' cached views, never a namespace's learner lock.
fn metrics_text(sh: &Arc<Shared>) -> String {
    use crate::metrics::{Exposition, NsSnapshot};
    let s = &sh.stats;
    let mut e = Exposition::default();
    e.family("understudy_info", "gauge", "1, labeled with the version and the mode.");
    e.sample("understudy_info", &[("version", env!("CARGO_PKG_VERSION")), ("mode", sh.cfg.mode.name())], 1.0);
    let counters: [(&str, &AtomicU64, &str); 24] = [
        ("understudy_requests_total", &s.requests, "Requests to POST /v1/systemone and POST /v1/decisions that passed the listener key."),
        ("understudy_local_total", &s.local, "Requests answered locally."),
        ("understudy_lead_total", &s.lead, "Requests answered with the lead's response (any status)."),
        ("understudy_upstream_errors_total", &s.upstream_errors, "Forwarded requests that got no upstream response (answered 502 or 504)."),
        ("understudy_rejected_total", &s.rejected, "Requests refused before forwarding: an unknown path, an invalid body, or an unknown model."),
        ("understudy_learn_queued_total", &s.queued, "Learning jobs queued."),
        ("understudy_learn_dropped_total", &s.dropped, "Learning jobs dropped because a namespace's queue was full."),
        ("understudy_learned_total", &s.learned, "Lead answers learned from."),
        ("understudy_learn_errors_total", &s.learn_errors, "Learning jobs that failed."),
        ("understudy_audits_total", &s.audits, "Background audits of local answers started."),
        ("understudy_audits_skipped_total", &s.audits_skipped, "Background audits skipped over --max-audits."),
        ("understudy_race_local_total", &s.race_local, "race: requests answered locally before the lead."),
        ("understudy_race_lead_total", &s.race_lead, "race: requests answered with the lead's response."),
        ("understudy_race_capped_total", &s.race_capped, "race: requests past --race-max-inflight, handled as in serve."),
        ("understudy_local_busy_total", &s.local_busy, "Requests forwarded because the namespace was held past --local-wait-ms."),
        ("understudy_namespaces_refused_total", &s.ns_refused, "Requests kept forward-only by --max-namespaces."),
        ("understudy_learners_refused_total", &s.learners_refused, "Question specs not learned because of --max-learners."),
        ("understudy_post_dropped_total", &s.post_dropped, "Post-response work (capture lines, learning jobs, audits) dropped because its queue was full."),
        ("understudy_response_too_large_total", &s.response_too_large, "Upstream responses over --max-response-mib (answered 502)."),
        ("understudy_unauthorized_total", &s.unauthorized, "Requests without the listener key (answered 401)."),
        ("understudy_local_unverified_total", &s.local_unverified, "Requests that could have been answered locally but were forwarded: the lead had not accepted the caller recently."),
        ("understudy_policy_forwarded_total", &s.policy_forwarded, "Requests forwarded because --question-policy does not let one of their questions be answered locally."),
        ("understudy_snapshot_errors_total", &s.snapshot_errors, "Snapshot saves that failed (each is retried at the next save point and at shutdown)."),
        ("understudy_demotions_total", &s.demotions, "Learners that entered the demoted state."),
    ];
    for (name, c, help) in counters {
        e.family(name, "counter", help);
        e.sample(name, &[], c.load(Relaxed) as f64);
    }
    let nss: Vec<Arc<Namespace>> = {
        let mut v: Vec<Arc<Namespace>> = sh.nss.lock().unwrap_or_else(|e| e.into_inner()).values().cloned().collect();
        v.sort_by(|a, b| a.core.key.cmp(&b.core.key));
        v
    };
    for (name, v, help) in [
        ("understudy_race_inflight", sh.race_inflight.load(Relaxed), "race: lead calls in flight."),
        ("understudy_audits_inflight", sh.audits_inflight.load(Relaxed), "Background audit calls in flight."),
        ("understudy_namespaces", nss.len(), "Namespaces (route, model, upstream, and tenant) with learners."),
    ] {
        e.family(name, "gauge", help);
        e.sample(name, &[], v as f64);
    }
    e.family("understudy_request_duration_seconds", "histogram", "Time to the response, by who answered (lead includes upstream errors).");
    for r in [Routed::Local, Routed::Lead] {
        e.histogram("understudy_request_duration_seconds", &[("routed", r.name())], sh.latency.get(r));
    }
    let snaps: Vec<NsSnapshot> = nss
        .iter()
        .map(|ns| NsSnapshot {
            route: &ns.core.route,
            model: &ns.core.model,
            tenant: ns.core.identity["tenant"].as_str().unwrap_or(""),
            error: ns.core.error.lock().unwrap_or_else(|e| e.into_inner()).is_some(),
            pending: ns.core.pending.load(Relaxed) as u64,
            fit_version: ns.core.fit_version.load(Relaxed),
            metrics: &ns.core.metrics,
        })
        .collect();
    crate::metrics::render_namespaces(&mut e, &snaps);
    e.finish()
}

// ---- the learning worker -------------------------------------------------------------------------------------

/// A saved snapshot is only for the upstream it learned from: refuse one whose recorded identity differs (or has none).
fn check_recorded_upstream(core: &NsCore) -> Result<()> {
    let Some(dir) = core.dir.as_deref().filter(|d| crate::snapshot::exists(d)) else { return Ok(()) };
    let meta = crate::snapshot::read_meta(dir)?;
    let rec = meta.get("lead").and_then(|l| l.get("namespace")).filter(|n| n.is_object());
    let Some(rec) = rec else {
        bail!("the snapshot in {} records no upstream, so it can't be shown to belong to {}; move it away to start fresh", dir.display(), core.identity["upstream"]);
    };
    if identity_key(rec) != core.key {
        bail!(
            "the snapshot in {} was learned from upstream {} (route {}, config {}), but this namespace is {} (route {}, config {}); refusing to reuse its learners: use a different --snapshot-dir or move it away",
            dir.display(), rec["upstream"], rec["route"], rec["config_hash"], core.identity["upstream"], core.identity["route"], core.identity["config_hash"]
        );
    }
    Ok(())
}

fn worker(sh: Arc<Shared>, core: Arc<NsCore>, rx: Receiver<Job>) {
    let built = check_recorded_upstream(&core).and_then(|()| (sh.cfg.factory)(core.dir.as_deref(), Box::new(Stash(core.stash.clone(), core.identity.clone()))));
    let user_audit = match built {
        Ok(mut p) => {
            // Every lead answer is free here (the caller already paid for it), so every one is audited and learned from.
            // The configured rate is kept for the saved snapshot and for serve's own background audits.
            let u = p.settings.audit_rate;
            p.settings.audit_rate = 1.0;
            // refits run off the lock (see `refit_off_lock`), so local answers keep coming from the current fits
            p.defer_refits = true;
            refresh_view(&sh, &core, &p);
            *core.proxy.lock().unwrap_or_else(|e| e.into_inner()) = Some(p);
            u
        }
        Err(e) => {
            eprintln!("understudy: namespace {}: {e:#}", core.key);
            *core.error.lock().unwrap_or_else(|e| e.into_inner()) = Some(format!("{e:#}"));
            for mut job in rx {
                job.entry.insert("learning".into(), json!(format!("namespace unavailable: {e:#}")));
                job.entry.insert("questions".into(), json!(basic_questions(&job.infos)));
                sh.log(job.entry);
                sh.stats.learn_errors.fetch_add(1, Relaxed);
                core.pending.fetch_sub(1, Relaxed);
            }
            return;
        }
    };
    let (mut dirty, mut since_save) = (false, 0usize);
    // a failed save leaves the namespace dirty, so it is retried at the next save point (`--save-every`, the idle tick,
    // shutdown); the error is printed when saving starts to fail and again at shutdown, not at every retry
    let failing = std::cell::Cell::new(false);
    let save = |dirty: &mut bool, since: &mut usize| {
        *since = 0;
        let Some(dir) = &core.dir else { return };
        if !std::mem::take(dirty) {
            return;
        }
        // copied under the lock (fits and encodings are shared, not copied), written without it
        let captured = {
            let mut g = core.proxy.lock().unwrap_or_else(|e| e.into_inner());
            let Some(p) = g.as_mut() else { return };
            p.settings.audit_rate = user_audit;
            let c = crate::snapshot::capture(p);
            p.settings.audit_rate = 1.0;
            c
        };
        match captured.write(dir) {
            Ok(()) => {
                if failing.replace(false) {
                    eprintln!("understudy: saved {} again", dir.display());
                }
            }
            Err(e) => {
                *dirty = true;
                sh.stats.snapshot_errors.fetch_add(1, Relaxed);
                if !failing.replace(true) {
                    eprintln!("understudy: saving {}: {e:#} (retried at the next save point)", dir.display());
                }
            }
        }
    };
    loop {
        match rx.recv_timeout(Duration::from_secs(2)) {
            Ok(job) => {
                let out = {
                    let mut g = core.proxy.lock().unwrap_or_else(|e| e.into_inner());
                    let p = g.as_mut().expect("proxy built");
                    upgrade(&sh, &core, p, &mut dirty);
                    // a panic in a fit must cost one job, not the namespace
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let e = process(&sh, &core, p, job);
                        (e, p.take_refits())
                    }));
                    p.no_audit = false;
                    refresh_view(&sh, &core, p);
                    r
                };
                match out {
                    Ok((mut e, refits)) => {
                        if !refits.is_empty() {
                            refit_off_lock(&sh, &core, refits, &mut e);
                        }
                        sh.log(e);
                        dirty = true;
                        since_save += 1;
                    }
                    Err(_) => {
                        sh.stats.learn_errors.fetch_add(1, Relaxed);
                        eprintln!("understudy: a learning job panicked");
                    }
                }
                core.pending.fetch_sub(1, Relaxed);
                if since_save >= sh.cfg.save_every {
                    save(&mut dirty, &mut since_save);
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                {
                    let mut g = core.proxy.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(p) = g.as_mut() {
                        upgrade(&sh, &core, p, &mut dirty);
                        refresh_view(&sh, &core, p);
                    }
                }
                save(&mut dirty, &mut since_save)
            }
            Err(RecvTimeoutError::Disconnected) => {
                save(&mut dirty, &mut since_save);
                if dirty {
                    eprintln!("understudy: namespace {}: the snapshot could not be saved at shutdown; what was learned since the last save is lost", core.key);
                }
                return;
            }
        }
    }
}

/// Compute refits that came due while learning without holding the namespace, then install them under it briefly.
/// Until then the current fits keep answering, which is what audits and demotion assume: an audit compares the
/// prediction that was served, at the fit version that served it.
fn refit_off_lock(sh: &Shared, core: &NsCore, jobs: Vec<crate::proxy::RefitJob>, entry: &mut Map<String, Value>) {
    let mut done = vec![];
    for j in jobs {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| j.run())) {
            Ok(d) => done.push(d),
            Err(_) => {
                sh.stats.learn_errors.fetch_add(1, Relaxed);
                eprintln!("understudy: a refit panicked");
            }
        }
    }
    let mut g = core.proxy.lock().unwrap_or_else(|e| e.into_inner());
    let Some(p) = g.as_mut() else { return };
    let refits: Vec<(String, f64, Value)> = done
        .into_iter()
        .map(|d| {
            let si = d.understudent();
            let (secs, rep) = p.refit_apply(d);
            (p.understudents[si].name.clone(), secs, rep)
        })
        .collect();
    note_refits(core, p, &refits, entry);
    refresh_view(sh, core, p);
}

/// A question's type as the wire names it (`noul`, `choice`, `score`).
fn qtype_name(q: &Question) -> String {
    json!(q.qtype).as_str().unwrap_or("?").to_string()
}

/// Cache the namespace's learners (spec hash, state, examples, type) for `GET /status` and `GET /metrics`, and count
/// the learners that entered the demoted state since the last refresh. Called with the namespace held, after each job,
/// refit, and upgrade.
fn refresh_view(sh: &Shared, core: &NsCore, p: &Proxy) {
    let view = p.understudents.iter().map(|u| crate::metrics::LearnerView { spec_hash: u.key.clone(), state: u.state(), examples: u.examples.len(), qtype: qtype_name(&u.question), labels: u.labels.clone() }).collect();
    let demoted = core.metrics.set_view(view, sh.cfg.max_learners);
    sh.stats.demotions.fetch_add(demoted, Relaxed);
}

/// Count a request under each question it carried (once per spec, however many names it used) in its namespace: who
/// answered it and how long it took. Opaque questions are not counted; a namespace tracks at most `--max-learners`.
fn count_questions(sh: &Shared, core: &NsCore, infos: &[QInfo], routed: Routed, took: Duration) {
    let mut seen: HashSet<&str> = HashSet::new();
    for i in infos.iter().filter(|i| i.question.is_some()) {
        if !seen.insert(&i.spec_hash) {
            continue;
        }
        let Some(q) = core.metrics.question(&i.spec_hash, &i.name, &i.qtype, sh.cfg.max_learners) else { continue };
        match routed {
            Routed::Local => q.local.fetch_add(1, Relaxed),
            Routed::Lead => q.lead.fetch_add(1, Relaxed),
        };
        q.latency.get(routed).observe(took);
    }
}

/// Record installed refits: bump the fit versions (so audits of answers from the old fits are stale), and report them in
/// the capture entry and on stderr.
fn note_refits(core: &NsCore, p: &Proxy, refits: &[(String, f64, Value)], entry: &mut Map<String, Value>) {
    if refits.is_empty() {
        return;
    }
    core.fit_version.fetch_add(1, Relaxed);
    let mut rf = core.refits.lock().unwrap_or_else(|e| e.into_inner());
    for (n, _, _) in refits {
        if let Some(s) = p.understudents.iter().find(|s| &s.name == n) {
            *rf.entry(s.key.clone()).or_insert(0) += 1;
        }
    }
    drop(rf);
    entry.insert("refits".into(), json!(refits.iter().map(|(n, secs, r)| json!({"question": n, "secs": secs, "n": r["n"], "mode": r["mode"], "cv_agreement": r["cv_agreement"], "cv_coverage": r["cv_coverage"]})).collect::<Vec<_>>()));
    for (n, secs, rep) in refits {
        eprintln!("understudy: refit {n} in {secs:.2}s: n={} readout={} mode={} cv_coverage={}", rep["n"], rep["readout"], rep["mode"], rep["cv_coverage"]);
    }
}

/// Let the proxy grow (`ServeConfig::upgrade`), e.g. an `auto` race gaining the encoder designs once the model is ready.
fn upgrade(sh: &Shared, core: &NsCore, p: &mut Proxy, dirty: &mut bool) {
    let Some(up) = &sh.cfg.upgrade else { return };
    match up(p) {
        Ok(true) => {
            *dirty = true;
            core.fit_version.fetch_add(1, Relaxed);
            core.upgrades.fetch_add(1, Relaxed);
            eprintln!("understudy: namespace {}: the encoder designs joined the race", core.key);
        }
        Ok(false) => {}
        Err(e) => eprintln!("understudy: namespace {}: could not add the encoder designs: {e:#}", core.key),
    }
}

/// Learn from one answered request (or only predict, for a failed one) and finish its capture entry.
fn process(sh: &Shared, core: &NsCore, p: &mut Proxy, job: Job) -> Map<String, Value> {
    let Job { mut entry, req, infos, status, body, group, served } = job;
    let state = req.get("state").cloned().unwrap_or(Value::Null);
    entry.insert("state_sha".into(), json!(state_hash(&state)));
    let resp: Option<Value> = (200..300).contains(&status).then(|| serde_json::from_slice(&body).ok()).flatten();
    let answers = resp.as_ref().and_then(|v| v.get("answers")).and_then(Value::as_object);
    // the learner of every supported question, created the first time the lead answers it: a failed request, or a
    // question the lead left out or answered unreadably, takes none of `--max-learners`' slots
    // (past `--max-learners` a new spec is not learned: it was forwarded and is counted)
    let mut refused = false;
    let learner: Vec<Option<usize>> = infos
        .iter()
        .map(|i| {
            let q = i.question.as_ref()?;
            if let Some(si) = p.understudents.iter().position(|s| s.key == i.spec_hash) {
                return Some(si);
            }
            answers.and_then(|a| a.get(&i.name)).filter(|a| q.parse_answer(&normalize(a)).is_ok())?;
            if p.understudents.len() >= sh.cfg.max_learners {
                sh.stats.learners_refused.fetch_add(1, Relaxed);
                refused = true;
                return None;
            }
            Some(p.understudent(&i.spec_hash, q))
        })
        .collect();
    // the lead's class per learner: the first submitted name whose answer parses
    let mut lead_of: HashMap<usize, (usize, Value)> = HashMap::new();
    let mut lead_label: Vec<Option<usize>> = vec![None; infos.len()];
    for (qi, (i, si)) in infos.iter().zip(&learner).enumerate() {
        let (Some(si), Some(a)) = (*si, answers.and_then(|a| a.get(&i.name))) else { continue };
        let a = normalize(a);
        if let Ok((lab, _)) = p.understudents[si].question.parse_answer(&a) {
            lead_label[qi] = Some(lab);
            lead_of.entry(si).or_insert((lab, a));
        }
    }
    let mut learn: Vec<usize> = lead_of.keys().copied().collect();
    learn.sort_unstable();
    let mut said: HashMap<usize, QPred> = HashMap::new();
    let mut note = json!("none");
    // an audit of a local answer: the served prediction against the lead's answer, at the fit that served it
    let mut served_audit: HashMap<usize, (usize, u64, Value)> = HashMap::new();
    if let Some(sv) = &served {
        let target = p.settings.fit.target;
        for sq in &sv.per {
            let Some(si) = p.understudents.iter().position(|s| s.key == sq.spec_hash) else { continue };
            let Some(&(lab, _)) = lead_of.get(&si) else { continue };
            // stale only when this learner's own fits changed: a refit of another question in the namespace leaves it
            let counted = if sq.fit_version != core.version(&sq.spec_hash) {
                json!("stale: the fit was replaced after serving")
            } else if let Some(t) = sq.tier {
                json!(p.understudents[si].tiers[t].serving.audit(sq.label, lab, target))
            } else {
                json!(false)
            };
            if let Some(q) = core.metrics.question(&sq.spec_hash, "", &qtype_name(&p.understudents[si].question), sh.cfg.max_learners) {
                let c = match counted {
                    Value::Bool(true) if sq.label == lab => &q.audits_agree,
                    Value::Bool(true) => &q.audits_disagree,
                    _ => &q.audits_not_counted,
                };
                c.fetch_add(1, Relaxed);
            }
            served_audit.insert(si, (sq.label, sq.fit_version, counted));
        }
        // the audits above are the served ones; the proxy must not also audit the learner as it is now
        p.no_audit = true;
    }
    if !learn.is_empty() {
        {
            let mut st = core.stash.lock().unwrap_or_else(|e| e.into_inner());
            st.clear();
            for si in &learn {
                st.insert(p.understudents[*si].name.clone(), lead_of[si].1.clone());
            }
        }
        let res = p.answer(group.as_deref(), &state, Some(&learn));
        core.stash.lock().unwrap_or_else(|e| e.into_inner()).clear();
        match res {
            Ok(o) => {
                sh.stats.learned.fetch_add(1, Relaxed);
                note = json!("learned");
                for (si, (_, d)) in learn.iter().zip(&o.decisions) {
                    let local = d.eligible && !d.demoted;
                    said.insert(*si, QPred { probs: d.understudent_probs.clone(), eligible: d.eligible, novel: d.novel, demoted: d.demoted, local, mode: d.mode.clone(), readout: d.readout.clone(), tier: None });
                }
                // refits deferred off the lock are noted by the worker once installed; any that ran here are noted now
                note_refits(core, p, &o.refits, &mut entry);
            }
            Err(e) => {
                sh.stats.learn_errors.fetch_add(1, Relaxed);
                note = json!(format!("learn error: {e:#}"));
            }
        }
    }
    // the rest: predictions only
    let rest: Vec<usize> = {
        let mut r: Vec<usize> = learner.iter().flatten().copied().filter(|si| !said.contains_key(si)).collect::<HashSet<_>>().into_iter().collect();
        r.sort_unstable();
        r
    };
    if !rest.is_empty() {
        match predict(p, &state, &rest) {
            Ok(ps) => said.extend(rest.iter().copied().zip(ps)),
            Err(e) => note = json!(format!("predict error: {e:#}")),
        }
    }
    if !(200..300).contains(&status) {
        note = json!("not learned: the lead did not answer 2xx");
    } else if resp.is_none() {
        note = json!("not learned: the lead's response is not JSON");
    } else if refused && learn.is_empty() {
        note = json!("not learned: --max-learners reached");
    }
    entry.insert("learning".into(), note);
    let qs: Vec<Value> = infos
        .iter()
        .enumerate()
        .map(|(qi, i)| {
            let mut v = json!({"name": i.name, "spec_hash": i.spec_hash, "type": i.qtype, "opaque": i.question.is_none()});
            if let Some(si) = learner[qi] {
                let q = &p.understudents[si].question;
                if let Some(s) = said.get(&si) {
                    v["understudent"] = s.json(q);
                    if let (Some(l), Some(pr)) = (lead_label[qi], &s.probs) {
                        v["agree"] = json!(crate::stats::argmax(pr) == l);
                    }
                }
                if let (Some((label, version, counted)), Some(l)) = (served_audit.get(&si), lead_label[qi]) {
                    // an audit's agreement is the prediction that was served, not the learner's answer now
                    v["served"] = json!({"label": q.options[*label], "fit_version": version, "audit_counted": counted});
                    v["agree"] = json!(*label == l);
                }
                v["lead"] = json!(lead_label[qi].map(|l| &q.options[l]));
                v["learner_state"] = json!(p.understudents[si].state());
                v["examples"] = json!(p.understudents[si].examples.len());
            }
            v
        })
        .collect();
    entry.insert("questions".into(), json!(qs));
    entry
}

// ---- lifecycle -----------------------------------------------------------------------------------------------

pub struct Server {
    /// The address actually bound (useful with port 0).
    pub addr: SocketAddr,
    shared: Arc<Shared>,
    listener: Option<http::Listener>,
    helpers: Vec<std::thread::JoinHandle<()>>,
}

pub fn start(cfg: ServeConfig) -> Result<Server> {
    let log = match &cfg.capture {
        Some(p) => Some(crate::capture::CaptureLog::open(p, cfg.capture_max_bytes, cfg.capture_keep).with_context(|| p.display().to_string())?),
        None => None,
    };
    let agent = ureq::AgentBuilder::new()
        .timeout(cfg.timeout)
        .timeout_connect(Duration::from_secs(10))
        .redirects(0)
        .max_idle_connections(512)
        .max_idle_connections_per_host(256)
        .build();
    let (bind, max_conns) = (cfg.bind.clone(), cfg.max_conns);
    let limits = http::Limits { max_body: cfg.max_body, read_deadline: cfg.read_deadline, write_timeout: cfg.write_timeout };
    let (post_tx, post_rx) = sync_channel::<After>(cfg.post_queue);
    let shared = Arc::new(Shared {
        cfg,
        agent,
        nss: Mutex::new(HashMap::new()),
        workers: Mutex::new(vec![]),
        log,
        stats: Stats::default(),
        audits_inflight: AtomicUsize::new(0),
        race_inflight: AtomicUsize::new(0),
        seq: AtomicU64::new(0),
        rand: RandomState::new(),
        post: Mutex::new(Some(post_tx)),
        unlogged: AtomicU64::new(0),
        active: Arc::new(AtomicUsize::new(0)),
        callers: Mutex::new(HashMap::new()),
        policy: RwLock::new(None),
        policy_file: Mutex::new(None),
        policy_error: Mutex::new(None),
        latency: crate::metrics::Latency::default(),
    });
    if let Some(path) = shared.cfg.question_policy.clone() {
        let mut f = PolicyFile::new(&path, shared.cfg.require_approval);
        let p = f.load()?;
        eprintln!("understudy serve: question policy {}: {} rules{}", path.display(), p.rules(), if p.require_approval { ", approval required" } else { "" });
        *shared.policy.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(p));
        *shared.policy_file.lock().unwrap_or_else(|e| e.into_inner()) = Some(f);
        // reload when the file changes (an edit, or a new file renamed over it); the thread ends with the server
        let weak = Arc::downgrade(&shared);
        std::thread::Builder::new()
            .name("understudy-policy".into())
            .spawn(move || loop {
                std::thread::sleep(Duration::from_secs(1));
                let Some(sh) = weak.upgrade() else { return };
                let changed = sh.policy_file.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|f| f.mtime() != f.seen);
                if changed {
                    let _ = sh.reload_policy();
                }
            })
            .context("spawning the policy watcher")?;
    }
    let post_rx = Arc::new(Mutex::new(post_rx));
    let helpers = (0..2)
        .map(|i| {
            let rx = post_rx.clone();
            std::thread::Builder::new()
                .name(format!("understudy-post-{i}"))
                .spawn(move || {
                    // the lock is held only while waiting for the next piece of work
                    while let Ok(w) = { let g = rx.lock().unwrap_or_else(|e| e.into_inner()); g.recv() } {
                        w();
                    }
                })
                .expect("spawn post thread")
        })
        .collect();
    if shared.cfg.mode != ServeMode::Forward {
        restore_namespaces(&shared);
    }
    let sh = shared.clone();
    let handler: http::Handler = Arc::new(move |rq| handle(&sh, rq));
    let listener = http::listen(&bind, max_conns, limits, handler).map_err(|e| anyhow!("binding {bind}: {e}"))?;
    Ok(Server { addr: listener.addr, shared, listener: Some(listener), helpers })
}

impl Server {
    /// Reload what can change without a restart; `run` calls it on `SIGHUP`. Each action reports its own failure on
    /// stderr and keeps its previous state, so one failure neither stops the others nor the server. It reopens the
    /// capture log at its path (for an external tool that renamed it, such as logrotate) and re-reads `--question-policy`.
    pub fn reload(&self) {
        if let Some(log) = &self.shared.log {
            match log.reopen() {
                Ok(()) => eprintln!("understudy serve: reopened the capture log {}", log.path().display()),
                Err(e) => eprintln!("understudy serve: reopening the capture log {}: {e}; still writing to the open file", log.path().display()),
            }
        }
        // `--question-policy`: re-read now (an error is logged and keeps the rules in force)
        let _ = self.shared.reload_policy();
    }

    /// Counters and namespaces, as `GET /status` returns them.
    pub fn status(&self) -> Value {
        status_json(&self.shared)
    }

    /// The Prometheus text `GET /metrics` returns.
    pub fn metrics(&self) -> String {
        metrics_text(&self.shared)
    }

    /// Whether every queued learning job has been processed.
    pub fn idle(&self) -> bool {
        self.shared.nss.lock().unwrap_or_else(|e| e.into_inner()).values().all(|n| n.core.pending.load(Relaxed) == 0)
    }

    /// Wait until the learning queues drain (and every namespace's proxy is built); false on timeout.
    pub fn wait_idle(&self, timeout: Duration) -> bool {
        let end = Instant::now() + timeout;
        loop {
            let ready = self.shared.nss.lock().unwrap_or_else(|e| e.into_inner()).values().all(|n| n.core.proxy.try_lock().map(|g| g.is_some()).unwrap_or(true) || n.core.error.lock().unwrap_or_else(|e| e.into_inner()).is_some());
            if self.shared.active.load(Relaxed) == 0 && self.idle() && ready && self.shared.audits_inflight.load(Relaxed) == 0 && self.shared.race_inflight.load(Relaxed) == 0 {
                return true;
            }
            if Instant::now() >= end {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Re-read `--question-policy` now (it is also re-read within a second of the file changing). On an error the rules
    /// in force stay.
    pub fn reload_policy(&self) -> Result<()> {
        self.shared.reload_policy()
    }

    /// Run `f` with a namespace's proxy locked (as a refit holds it). None when the namespace doesn't exist or its
    /// proxy isn't built yet.
    pub fn with_proxy<R>(&self, upstream: &str, model: &str, f: impl FnOnce(&mut Proxy) -> R) -> Option<R> {
        let ns = self.shared.nss.lock().unwrap_or_else(|e| e.into_inner()).values().find(|n| n.core.route == upstream && n.core.model == model).cloned()?;
        let mut g = ns.core.proxy.lock().unwrap_or_else(|e| e.into_inner());
        g.as_mut().map(f)
    }

    /// Stop accepting, finish queued learning, save snapshots and wait for the threads.
    pub fn stop(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        if let Some(l) = self.listener.take() {
            l.stop();
        }
        // outstanding race lead calls and serve audits (a late lead answer is a demotion audit and a training example)
        // must land before the namespaces go; wait for them, bounded, and say what is abandoned
        let end = Instant::now() + self.shared.cfg.shutdown_drain;
        loop {
            let (race, active, audits) = (self.shared.race_inflight.load(Relaxed), self.shared.active.load(Relaxed), self.shared.audits_inflight.load(Relaxed));
            if race == 0 && active == 0 && audits == 0 {
                break;
            }
            if Instant::now() >= end {
                eprintln!("understudy serve: shutdown abandoned {race} race lead call(s), {audits} audit(s), and {active} unfinished learning task(s) after {:?}", self.shared.cfg.shutdown_drain);
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        // finish the post-response work, then let the workers drain their queues and save
        self.shared.post.lock().unwrap_or_else(|e| e.into_inner()).take();
        for t in self.helpers.drain(..) {
            let _ = t.join();
        }
        self.shared.log_dropped();
        self.shared.nss.lock().unwrap_or_else(|e| e.into_inner()).clear();
        for w in self.shared.workers.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
            let _ = w.join();
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Serve until SIGTERM or SIGINT, then shut down cleanly: stop accepting, drain race lead calls and audits, finish the
/// queued learning, and save every namespace's snapshot. A second SIGTERM or SIGINT during that shutdown exits at once
/// (130). SIGHUP runs [`Server::reload`] and keeps serving (during the shutdown it is ignored).
pub fn run(cfg: ServeConfig) -> Result<()> {
    use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
    // registered before the listener exists, so a signal that arrives during startup is not lost
    let mut signals = signal_hook::iterator::Signals::new([SIGTERM, SIGINT, SIGHUP]).context("installing the SIGTERM, SIGINT, and SIGHUP handlers")?;
    let (mode, keyed) = (cfg.mode, cfg.listener_key.is_some());
    let routes: Vec<String> = cfg.routes.iter().map(|r| format!("{} -> {}{}{}", r.pattern, r.url, if r.chat.is_some() { " (chat)" } else if r.clef.is_some() { " (clef)" } else { "" }, if r.bearer.is_some() { " (bearer)" } else { "" })).collect();
    let srv = start(cfg)?;
    eprintln!("understudy serve: {} mode on http://{} (POST /v1/systemone, POST /v1/decisions, GET /status, GET /metrics, GET /healthz)", mode.name(), srv.addr);
    for r in routes {
        eprintln!("understudy serve:   {r}");
    }
    if !srv.addr.ip().is_loopback() && !keyed {
        eprintln!("understudy serve: warning: listening on {} with no listener key: anything that can reach it can send requests through it; set --require-key-env", srv.addr);
    }
    let Some(sig) = signals.forever().find(|&s| {
        if s == SIGHUP {
            srv.reload();
        }
        s != SIGHUP
    }) else {
        bail!("the signal handler stopped")
    };
    eprintln!("understudy serve: {}: shutting down (saving snapshots); send it again to exit at once", if sig == SIGINT { "SIGINT" } else { "SIGTERM" });
    let handle = signals.handle();
    let again = std::thread::spawn(move || {
        if signals.forever().any(|s| s != SIGHUP) {
            eprintln!("understudy serve: second signal: exiting without finishing the shutdown");
            std::process::exit(130);
        }
    });
    srv.stop();
    handle.close();
    let _ = again.join();
    eprintln!("understudy serve: stopped");
    Ok(())
}

// ---- a small HTTP/1.1 server ---------------------------------------------------------------------------------

/// A thread-per-connection HTTP/1.1 server: keep-alive, `Content-Length` and chunked request bodies, `Expect:
/// 100-continue`. No pipelining, TLS or upgrades (the caller is a local client on loopback). Framing is strict: any
/// ambiguity (duplicate or conflicting lengths, `Transfer-Encoding` with `Content-Length`, a transfer coding other
/// than `chunked`, bare line feeds, a chunk not followed by CRLF) is an error and the connection is closed. A request
/// has a total time to arrive and a response a total time to be taken.
pub mod http {
    use std::io::{self, BufRead, BufReader, Read, Write};
    use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    /// Per-connection limits.
    #[derive(Clone, Copy, Debug)]
    pub struct Limits {
        /// Largest request body.
        pub max_body: usize,
        /// Total time for one request's headers and body to arrive (not per read).
        pub read_deadline: Duration,
        /// Total time for one response to be written.
        pub write_timeout: Duration,
    }

    impl Limits {
        pub fn new(max_body: usize) -> Self {
            Limits { max_body, read_deadline: Duration::from_secs(60), write_timeout: Duration::from_secs(30) }
        }
    }

    pub struct Request {
        pub method: String,
        pub target: String,
        pub headers: Vec<(String, String)>,
        pub body: Vec<u8>,
    }

    impl Request {
        pub fn header(&self, name: &str) -> Option<&str> {
            self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
        }
    }

    /// A body read from a source as it is written (pass-through): its length when known, else sent chunked.
    pub struct Stream {
        pub reader: Box<dyn Read + Send>,
        pub len: Option<u64>,
    }

    pub struct Response {
        pub status: u16,
        pub headers: Vec<(String, String)>,
        pub body: Vec<u8>,
        /// When set, the body is read from here and written as it arrives (and `body` is ignored).
        pub stream: Option<Stream>,
    }

    /// Work to run once the response has been written.
    pub type After = Box<dyn FnOnce() + Send>;
    pub type Handler = Arc<dyn Fn(Request) -> (Response, Option<After>) + Send + Sync>;

    pub struct Listener {
        pub addr: SocketAddr,
        stop: Arc<AtomicBool>,
        conns: Arc<AtomicUsize>,
        accept: Option<std::thread::JoinHandle<()>>,
    }

    impl Listener {
        /// Stop accepting, let open connections finish their request and wait (briefly) for them.
        pub fn stop(mut self) {
            self.shutdown();
        }

        fn shutdown(&mut self) {
            self.stop.store(true, Relaxed);
            let _ = TcpStream::connect(self.addr); // wakes the blocked accept
            if let Some(a) = self.accept.take() {
                let _ = a.join();
            }
            let end = Instant::now() + Duration::from_secs(5);
            while self.conns.load(Relaxed) > 0 && Instant::now() < end {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    impl Drop for Listener {
        fn drop(&mut self) {
            self.shutdown();
        }
    }

    pub fn listen(bind: &str, max_conns: usize, limits: Limits, handler: Handler) -> io::Result<Listener> {
        let l = TcpListener::bind(bind)?;
        let addr = l.local_addr()?;
        let (stop, conns) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
        let (st, cn) = (stop.clone(), conns.clone());
        let accept = std::thread::Builder::new().name("understudy-accept".into()).spawn(move || {
            for s in l.incoming() {
                if st.load(Relaxed) {
                    break;
                }
                let Ok(mut s) = s else { continue };
                if cn.fetch_add(1, Relaxed) >= max_conns {
                    cn.fetch_sub(1, Relaxed);
                    let mut r = Response { status: 503, headers: vec![("content-type".into(), "application/json".into()), ("retry-after".into(), "1".into())], body: br#"{"error":{"type":"too_many_connections","message":"understudy is at --max-conns"}}"#.to_vec(), stream: None };
                    let _ = write_response(&mut s, &mut r, true, false, Duration::from_secs(1));
                    continue;
                }
                let (st2, cn2, h) = (st.clone(), cn.clone(), handler.clone());
                let r = std::thread::Builder::new().name("understudy-conn".into()).stack_size(1 << 20).spawn(move || {
                    connection(s, &st2, limits, &h);
                    cn2.fetch_sub(1, Relaxed);
                });
                if r.is_err() {
                    cn.fetch_sub(1, Relaxed);
                }
            }
        })?;
        Ok(Listener { addr, stop, conns, accept: Some(accept) })
    }

    fn reason(code: u16) -> &'static str {
        match code {
            100 => "Continue",
            200 => "OK",
            201 => "Created",
            204 => "No Content",
            304 => "Not Modified",
            400 => "Bad Request",
            401 => "Unauthorized",
            402 => "Payment Required",
            403 => "Forbidden",
            404 => "Not Found",
            405 => "Method Not Allowed",
            408 => "Request Timeout",
            413 => "Payload Too Large",
            422 => "Unprocessable Entity",
            429 => "Too Many Requests",
            431 => "Request Header Fields Too Large",
            500 => "Internal Server Error",
            501 => "Not Implemented",
            502 => "Bad Gateway",
            503 => "Service Unavailable",
            504 => "Gateway Timeout",
            505 => "HTTP Version Not Supported",
            _ => "Status",
        }
    }

    /// Write every byte within `limit` in total (a peer that reads a trickle does not hold the connection forever).
    fn write_all_within(w: &mut TcpStream, mut buf: &[u8], limit: Duration) -> io::Result<()> {
        let end = Instant::now() + limit;
        while !buf.is_empty() {
            let now = Instant::now();
            if now >= end {
                return Err(io::ErrorKind::TimedOut.into());
            }
            w.set_write_timeout(Some(end - now))?;
            match w.write(buf) {
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(n) => buf = &buf[n..],
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Err(io::ErrorKind::TimedOut.into()),
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Statuses that carry no body at all (RFC 9110 6.4.1): 1xx, 204, 304.
    fn bodiless(status: u16) -> bool {
        matches!(status, 100..=199 | 204 | 304)
    }

    fn write_response(w: &mut TcpStream, r: &mut Response, close: bool, head: bool, timeout: Duration) -> io::Result<()> {
        if let Some(st) = r.stream.take() {
            return write_stream(w, r, st, close, head, timeout);
        }
        let mut out = Vec::with_capacity(256 + r.body.len());
        write!(out, "HTTP/1.1 {} {}\r\n", r.status, reason(r.status))?;
        let mut len: Option<String> = None;
        for (k, v) in &r.headers {
            if k.contains(['\r', '\n']) || v.contains(['\r', '\n']) || k.eq_ignore_ascii_case("connection") {
                continue;
            }
            if k.eq_ignore_ascii_case("content-length") {
                // a 304 keeps the length of the representation it stands for; no response is framed by a repeat
                if r.status == 304 && len.is_none() && !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()) {
                    len = Some(v.clone());
                }
                continue;
            }
            write!(out, "{k}: {v}\r\n")?;
        }
        // 204 (and 1xx) never carry Content-Length; 304 only the upstream's
        let len = match r.status {
            204 | 100..=199 => None,
            304 => len,
            _ => Some(r.body.len().to_string()),
        };
        if let Some(n) = len {
            write!(out, "content-length: {n}\r\n")?;
        }
        write!(out, "{}\r\n", if close { "connection: close\r\n" } else { "" })?;
        if !head && !bodiless(r.status) {
            out.extend_from_slice(&r.body);
        }
        write_all_within(w, &out, timeout)?;
        w.flush()
    }

    /// A response whose body is copied from its source as it arrives: with the source's length when it had one, else
    /// chunked. Every piece is flushed at once (an event stream's events reach the caller as they happen); the
    /// time limit applies to each write, not to the whole stream. A source that fails or ends early closes the
    /// connection without the terminating chunk, so the caller sees a broken stream, never a truncated "complete" one.
    fn write_stream(w: &mut TcpStream, r: &Response, mut st: Stream, close: bool, head: bool, timeout: Duration) -> io::Result<()> {
        let mut out = Vec::with_capacity(512);
        write!(out, "HTTP/1.1 {} {}\r\n", r.status, reason(r.status))?;
        for (k, v) in &r.headers {
            if k.contains(['\r', '\n']) || v.contains(['\r', '\n']) || k.eq_ignore_ascii_case("connection") || k.eq_ignore_ascii_case("content-length") || k.eq_ignore_ascii_case("transfer-encoding") {
                continue;
            }
            write!(out, "{k}: {v}\r\n")?;
        }
        let none = bodiless(r.status);
        let chunked = st.len.is_none() && !none && !head;
        match st.len {
            Some(n) if !none => write!(out, "content-length: {n}\r\n")?,
            _ if chunked => write!(out, "transfer-encoding: chunked\r\n")?,
            _ => {}
        }
        write!(out, "{}\r\n", if close { "connection: close\r\n" } else { "" })?;
        write_all_within(w, &out, timeout)?;
        w.flush()?;
        if head || none {
            return Ok(());
        }
        let mut left = st.len;
        let mut buf = vec![0u8; 16 * 1024];
        loop {
            let want = left.map_or(buf.len(), |l| l.min(buf.len() as u64) as usize);
            if want == 0 {
                break;
            }
            let n = match st.reader.read(&mut buf[..want]) {
                Ok(0) if left.is_some() => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            if let Some(l) = &mut left {
                *l -= n as u64;
            }
            if chunked {
                let mut piece = format!("{n:x}\r\n").into_bytes();
                piece.extend_from_slice(&buf[..n]);
                piece.extend_from_slice(b"\r\n");
                write_all_within(w, &piece, timeout)?;
            } else {
                write_all_within(w, &buf[..n], timeout)?;
            }
            w.flush()?;
        }
        if chunked {
            write_all_within(w, b"0\r\n\r\n", timeout)?;
        }
        w.flush()
    }

    enum Bad {
        /// The peer went away or sent nonsense: just close.
        Close,
        Reply(u16, &'static str),
    }

    /// A read that fails: a timeout is a 408, anything else a closed connection.
    fn io_bad(e: io::Error) -> Bad {
        if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) {
            Bad::Reply(408, "request timeout")
        } else {
            Bad::Close
        }
    }

    /// The socket, with an optional deadline on all the reads that remain before it.
    struct DeadlineRead {
        s: TcpStream,
        deadline: Option<Instant>,
    }

    impl Read for DeadlineRead {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if let Some(d) = self.deadline {
                let now = Instant::now();
                if now >= d {
                    return Err(io::ErrorKind::TimedOut.into());
                }
                self.s.set_read_timeout(Some(d - now))?;
            }
            self.s.read(buf)
        }
    }

    type Reader = BufReader<DeadlineRead>;

    /// One CRLF-terminated line, without its CRLF, within the `left` byte budget (which it spends).
    fn line(rd: &mut Reader, buf: &mut Vec<u8>, left: &mut usize) -> Result<(), Bad> {
        buf.clear();
        let n = rd.by_ref().take(*left as u64 + 1).read_until(b'\n', buf).map_err(io_bad)?;
        if n > *left {
            return Err(Bad::Reply(431, "headers too large"));
        }
        if n == 0 || buf.last() != Some(&b'\n') {
            return Err(Bad::Close);
        }
        *left -= n;
        if buf.len() < 2 || buf[buf.len() - 2] != b'\r' {
            return Err(Bad::Reply(400, "a line ends in a bare LF"));
        }
        buf.truncate(buf.len() - 2);
        if buf.iter().any(|&b| b == b'\r' || b == 0) {
            return Err(Bad::Reply(400, "a bare CR or NUL in a line"));
        }
        Ok(())
    }

    fn token(name: &str) -> bool {
        !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
    }

    fn read_request(rd: &mut Reader, wr: &mut TcpStream, max_body: usize) -> Result<(Request, bool), Bad> {
        let (mut buf, mut left) = (vec![], 128 * 1024usize);
        line(rd, &mut buf, &mut left)?;
        let l = String::from_utf8_lossy(&buf).into_owned();
        let parts: Vec<&str> = l.split(' ').collect();
        let [method, target, version] = parts[..] else { return Err(Bad::Reply(400, "bad request line")) };
        if method.is_empty() || target.is_empty() {
            return Err(Bad::Reply(400, "bad request line"));
        }
        // origin-form only: an absolute-form or authority-form target (or one like `@host/x`) could name another host
        if !matches!(version, "HTTP/1.0" | "HTTP/1.1") {
            return Err(Bad::Reply(505, "HTTP/1.0 and HTTP/1.1 only"));
        }
        let mut headers = vec![];
        loop {
            line(rd, &mut buf, &mut left)?;
            if buf.is_empty() {
                break;
            }
            if matches!(buf[0], b' ' | b'\t') {
                return Err(Bad::Reply(400, "obsolete header line folding"));
            }
            let h = String::from_utf8_lossy(&buf).into_owned();
            let (k, v) = h.split_once(':').ok_or(Bad::Reply(400, "bad header"))?;
            if !token(k) {
                return Err(Bad::Reply(400, "bad header name"));
            }
            headers.push((k.to_string(), v.trim_matches([' ', '\t']).to_string()));
        }
        let mut rq = Request { method: method.into(), target: target.into(), headers, body: vec![] };
        let conn = rq.headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case("connection")).map(|(_, v)| v.to_ascii_lowercase()).collect::<Vec<_>>().join(",");
        let tokens: Vec<&str> = conn.split(',').map(str::trim).collect();
        let keep = if version == "HTTP/1.0" { tokens.contains(&"keep-alive") } else { !tokens.contains(&"close") };
        // framing: exactly one unambiguous way to find the end of the body
        let cls: Vec<&str> = rq.headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case("content-length")).map(|(_, v)| v.as_str()).collect();
        let tes: Vec<&str> = rq.headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case("transfer-encoding")).map(|(_, v)| v.as_str()).collect();
        if !cls.is_empty() && !tes.is_empty() {
            return Err(Bad::Reply(400, "both Transfer-Encoding and Content-Length"));
        }
        if cls.len() > 1 {
            return Err(Bad::Reply(400, "more than one Content-Length"));
        }
        if tes.len() > 1 {
            return Err(Bad::Reply(400, "more than one Transfer-Encoding"));
        }
        let chunked = match tes.first() {
            None => false,
            Some(t) if t.eq_ignore_ascii_case("chunked") => true,
            Some(_) => return Err(Bad::Reply(501, "only the chunked transfer coding is supported")),
        };
        let clen: Option<usize> = match cls.first() {
            None => None,
            Some(n) if !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) => Some(n.parse().map_err(|_| Bad::Reply(413, "request body too large"))?),
            Some(_) => return Err(Bad::Reply(400, "bad content-length")),
        };
        if clen.is_some_and(|n| n > max_body) {
            return Err(Bad::Reply(413, "request body too large"));
        }
        if rq.header("expect").is_some_and(|e| e.eq_ignore_ascii_case("100-continue")) {
            wr.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").map_err(|_| Bad::Close)?;
        }
        if chunked {
            let mut body = vec![];
            loop {
                let mut left = 4096usize;
                line(rd, &mut buf, &mut left)?;
                let size_s = String::from_utf8_lossy(&buf).into_owned();
                let hex = size_s.split(';').next().unwrap_or("");
                if hex.is_empty() || hex.len() > 16 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(Bad::Reply(400, "bad chunk size"));
                }
                let size = usize::from_str_radix(hex, 16).map_err(|_| Bad::Reply(400, "bad chunk size"))?;
                if size == 0 {
                    // trailers: a few, in a small budget
                    let (mut left, mut count) = (8192usize, 0usize);
                    loop {
                        line(rd, &mut buf, &mut left)?;
                        if buf.is_empty() {
                            break;
                        }
                        count += 1;
                        if count > 32 {
                            return Err(Bad::Reply(431, "too many trailers"));
                        }
                    }
                    break;
                }
                if size > max_body - body.len() {
                    return Err(Bad::Reply(413, "request body too large"));
                }
                let got = rd.by_ref().take(size as u64).read_to_end(&mut body).map_err(io_bad)?;
                if got != size {
                    return Err(Bad::Close);
                }
                let mut crlf = [0u8; 2];
                rd.read_exact(&mut crlf).map_err(io_bad)?;
                if &crlf != b"\r\n" {
                    return Err(Bad::Reply(400, "a chunk is not followed by CRLF"));
                }
            }
            rq.body = body;
        } else if let Some(n) = clen {
            let mut body = Vec::new();
            let got = rd.by_ref().take(n as u64).read_to_end(&mut body).map_err(io_bad)?;
            if got != n {
                return Err(Bad::Close);
            }
            rq.body = body;
        }
        Ok((rq, keep))
    }

    fn connection(stream: TcpStream, stop: &AtomicBool, limits: Limits, handler: &Handler) {
        let _ = stream.set_nodelay(true);
        let Ok(rs) = stream.try_clone() else { return };
        let mut wr = stream;
        let _ = wr.set_write_timeout(Some(limits.write_timeout));
        let mut rd: Reader = BufReader::with_capacity(16 * 1024, DeadlineRead { s: rs, deadline: None });
        let mut idle = Instant::now();
        loop {
            // wait for the first byte of the next request, polling for shutdown and giving up on idle connections
            rd.get_mut().deadline = None;
            let _ = rd.get_ref().s.set_read_timeout(Some(Duration::from_millis(500)));
            match rd.fill_buf() {
                Ok([]) => return,
                Ok(_) => {}
                Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                    if stop.load(Relaxed) || idle.elapsed() > Duration::from_secs(300) {
                        return;
                    }
                    continue;
                }
                Err(_) => return,
            }
            // from the first byte, headers and body together have `read_deadline` to arrive
            rd.get_mut().deadline = Some(Instant::now() + limits.read_deadline);
            let (rq, keep) = match read_request(&mut rd, &mut wr, limits.max_body) {
                Ok(x) => x,
                Err(Bad::Close) => return,
                Err(Bad::Reply(code, msg)) => {
                    let body = format!("{{\"error\":{{\"type\":\"bad_request\",\"message\":\"{msg}\"}}}}").into_bytes();
                    let _ = write_response(&mut wr, &mut Response { status: code, headers: vec![("content-type".into(), "application/json".into())], body, stream: None }, true, false, limits.write_timeout);
                    let _ = wr.shutdown(Shutdown::Both);
                    return;
                }
            };
            rd.get_mut().deadline = None;
            let head = rq.method == "HEAD";
            let (mut resp, after) = handler(rq);
            let close = !keep || stop.load(Relaxed);
            let wrote = write_response(&mut wr, &mut resp, close, head, limits.write_timeout);
            if let Some(a) = after {
                a();
            }
            if wrote.is_err() || close {
                let _ = wr.shutdown(Shutdown::Both);
                return;
            }
            idle = Instant::now();
        }
    }
}
