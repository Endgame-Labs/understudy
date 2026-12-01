# Security and privacy

What Understudy sees, what it writes to disk, where it listens, and how it handles keys. Read this before pointing real
traffic at it. For the modes referred to here see [how it works](how-it-works.md) and the [API](api.md).

- [What it sees](#what-it-sees)
- [What it writes to disk](#what-it-writes-to-disk)
- [What it sends to the lead](#what-it-sends-to-the-lead)
- [The listener](#listener)
- [Local answers and caller credentials](#local-answers-and-caller-credentials)
- [Tenants](#tenants)
- [Keys](#keys)
- [Recommended setup](#recommended-setup)

## What it sees

`understudy serve` is a proxy, so it sees every prompt and state in full, and every answer the lead returns. It parses them to
learn the question, featurize the state, and compare answers. Treat the process, its memory, and its files with the same care
as the traffic itself. Understudy makes no attempt to redact states.

## What it writes to disk

`serve` writes the capture log and snapshots **by default**, in its working directory:

| file | what it holds | when it is written |
|---|---|---|
| the **capture log** (`understudy-capture.jsonl`; `--capture FILE`) | one JSON line per request: sizes, timings, a hash of the state, the lead's and the understudent's answers per question. With `--capture-bodies` it also holds the full request and response bodies, states included | **by default**; `--no-capture` turns it off. It grows with traffic: `--capture-max-mib` and `--capture-keep` bound it, or an external rotation followed by `SIGHUP` ([rotation](api.md#rotation)) |
| a **snapshot** per namespace (`understudy-snapshots/`; `--snapshot-dir DIR`) | per question, up to 2,000 recent examples, the lead's answers, the fitted models, and the audit window, so a restart does not forget what was learned. What each example keeps of its state depends on the designs (below) | **by default**; `--no-snapshots` turns it off |
| the **rules cache** (`rules_llm.jsonl` in the snapshot, or `--rules-cache`) | every request and response of the `rules` design's chat model, which include labeled example states | only when `rules` is in use |
| the **embedding model** (EmbeddingGemma 2, about 1.5 GB, in the Hugging Face cache: `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`) | the public checkpoint, no request data | when `auto` (the `serve` default) has a successful lead answer to learn from and the model is not on disk; `--no-model-download` turns it off. A failed download removes the directories it created |

A snapshot does not store the request bodies. Each example keeps a SHA-256 hash of its state, the lead's label and
probabilities, and the features the question's designs read:

| design | what a snapshot keeps per example |
|---|---|
| `keywords`, `checklist`, `blend` | a hashed n-gram vector (bucket ids and weights; the text is not stored, but common words can be guessed from their buckets) |
| `shape`, `blend`, `net`, `checklist` | structural numbers: lengths, shares, marker counts, JSON types |
| `memo` | a hash of the whole text and a MinHash signature of its character 5-grams |
| `lite`, `probe`, `deep`, `neighbors`, `net`, `blend` | EmbeddingGemma 2 vectors, and for `deep` per-token states, from which much of the text can be approximately recovered |
| `rules` | **the state's text and top-level fields, verbatim** |

The fitted models can also carry fragments of text: `rules` regexes and `checklist` rule names quote words from the
states. The capture log with `--capture-bodies` is the only file that holds every request whole. For an in-memory trial
that writes nothing to disk:

```bash
understudy serve --mode shadow --no-capture --no-snapshots --no-model-download --lead-url <your lead's /v1/systemone URL>
```

`--no-capture` and `--no-snapshots` turn off only the capture log and the snapshots. Without `--no-model-download`, the
default `auto` understudent fetches the embedding model into the Hugging Face cache on its first learned request when the
model is not there. With all three flags (and no rules LLM, whose cache lives in the snapshot or `--rules-cache`), `serve`
creates no file or directory and makes no request to the model hub. A model already on disk is still loaded and used.

Understudy creates these files readable by the service user only, whatever the umask: directories `0700` (the snapshot
directory, each namespace's directory, and its `states` and `fits` directories) and files `0600` (the capture log,
`snapshot.json`, the fit and encoding files, the rules cache, and the `--encode-cache` entries). An existing capture log or
snapshot directory is tightened to the same modes when it is opened or saved. Rotated capture segments
(`--capture-max-mib`) keep `0600`, and a capture log reopened on `SIGHUP` after an external rotation is created `0600`
([rotation](api.md#rotation)). A directory above the snapshot directory
that already exists keeps its mode. Delete a snapshot when you retire a question, and do not commit capture logs or
snapshots: a snapshot is a copy of your traffic.

## What it sends to the lead

- Every forwarded request goes to the lead exactly as the caller sent it, because that is what the caller asked for.
- **Audits** send a sample of locally answered states to the lead (about one in ten, `--audit-rate`) so it can check the
  understudent. Those states leave your boundary even though the caller got a local answer. If the lead is not allowed to see
  some states, a graduated question is not the place to economize: keep that route in `forward` mode or do not route it
  through Understudy.
- The `rules` design sends up to 40 labeled example states to its chat model to write regexes. Point `--rules-llm-url` at a
  model you trust with that text, or do not use `rules`.
- With the default `--understudent auto`, `serve` downloads the EmbeddingGemma 2 checkpoint (about 1.5 GB) from Hugging Face in
  the background at the first start where it is missing. The request carries no traffic data, but it is an outbound
  connection to a third party. `--no-model-download` turns it off (the model-free designs still race), `understudy model
  fetch` downloads it ahead of time, and `HF_ENDPOINT` points it at a mirror.
- Nothing else is sent anywhere: no telemetry, no update check.

## Listener

- `serve` binds `127.0.0.1:8787` by default (`--bind`). Without a listener key it has **no authentication**: anyone who can
  reach the port can send requests through it, with the route's lead key when the route has one, and can read `/status`
  and `/metrics`.
  `serve` prints a warning when it listens on a non-loopback address without a key.
- `--require-key-env VAR` requires a listener key on every request except `GET /healthz`: the value of the environment
  variable `VAR`, sent as `X-Understudy-Key: KEY` or `Authorization: Bearer KEY`. A request without it gets a 401 and reaches
  neither the lead nor a learner. The key is compared in constant time, and is never forwarded to the lead: a caller that
  sends it in `Authorization` gives up that header for the lead, so the route then needs its own key. An unset or empty
  variable stops `serve` at startup.
- The container image listens on `0.0.0.0:8787` only when `--require-key-env` is given. Otherwise it binds
  `127.0.0.1:8787`, which a published port cannot reach, and says so; `--bind 0.0.0.0:8787` overrides that explicitly.
- Do not bind a public or shared interface without a listener key. If another machine must reach it, also keep it behind a
  network boundary or an authenticating reverse proxy that you control.

## Local answers and caller credentials

A local answer never reaches the lead, so the lead never checks the caller's credentials for it. On a route where the caller's
`Authorization` is what the lead checks (a route without its own key), `serve` and `race` answer a caller locally only when the
lead accepted the same `Authorization` value (or the same absence of one) for the same route, model, and tenant within the
last `--caller-check-secs` (default 600). Any other caller is forwarded, and gets the lead's own answer or refusal; the
request is counted in `local_unverified` in `/status` and marked `caller_unverified` in the capture log. Every lead answer
to a caller's request counts: a forwarded request, a background audit of a local answer, and the lead call `race` makes for
every request. A 2xx accepts the caller again, and a 401 or 403 revokes it at once, so the caller's next request is
forwarded. Only a hash of the route name, model, tenant, and header value is kept, in memory, for at most 100,000 callers.

The check approximates the lead's own decision, and the approximation has limits:

- It is a window, not a per-request check. A key the lead revokes keeps getting local answers until the lead next answers
  one of its requests with a 401 or 403, or until `--caller-check-secs` passes, whichever comes first. In `serve` mode the
  lead sees an audited request (about one in ten local answers, `--audit-rate`) or a forwarded one; in `race` mode it sees
  every request, so the request in flight when the key is revoked still gets its local answer and the next one is
  forwarded. Lower `--caller-check-secs` to shorten the window, at the cost of more forwarded requests.
- It knows only what the lead decides per route, model, tenant, and `Authorization`. A lead that grants access by anything
  else in the request (a resource named in the state, a header other than `Authorization`) is not modeled: an accepted
  caller is answered locally for any state. Keep such a route in `shadow` or `forward` mode, or give it its own key and
  decide who reaches the listener with a listener key.

- A route with its own key (`--route-key-env`, `key_env`, `--lead-key-env`, or a Clef token) answers every caller locally: the
  lead never checks callers there, and anyone who can reach the listener can already use the route's key. Use a listener key
  to decide who that is.
- After a restart no caller has been accepted yet, so during a lead outage a route without its own key forwards (and fails)
  until the lead accepts the caller again; a route with its own key answers its graduated questions from the snapshot.
- Learners are shared by every caller of a route and model: one tenant's traffic trains the answers another tenant gets
  locally, and a snapshot holds every tenant's examples. If tenants may get different answers from the lead, or must not
  share data at rest, run `serve` with `--tenant-header NAME` (one namespace and snapshot per tenant), or give each tenant its
  own route or instance. See [Tenants](#tenants) for what the header does and does not guarantee.
- `--no-caller-check` turns the check off and answers every caller locally on every route. Use it only when every caller
  that can reach the listener is trusted.
- Requests are limited in size, header count, connections, and time (see [limits](api.md#limits)), but those limits are
  protections against accidents, not a defence against a hostile network.

## Tenants

`--tenant-header NAME` partitions learning by the value of a request header. It does not establish who the tenant is:
`serve` takes the value as the request sends it. Any caller that reaches the listener can send another tenant's value and
be answered from that tenant's learners, or leave the header out and use the shared namespace.

- A request with the header more than once is refused with a 400 `invalid_request` and is not forwarded, so the namespace
  that learns an answer is always the tenant the lead saw.
- `--require-tenant` refuses a request without the header (or with an empty value) with a 400, instead of giving it the
  shared namespace. At startup, a snapshot without a tenant is then not restored. Without `--tenant-header`, no tenant
  snapshot is restored.
- On a route without its own key, the caller check includes the tenant: a caller the lead accepted as one tenant is not
  answered locally as another until the lead accepts it as that tenant.

For tenants that must not read each other's answers, put `serve` behind a gateway that you control and that:

1. removes any copy of the tenant header the caller sent,
2. authenticates the caller, and
3. sets the tenant header from the authenticated identity.

Then run `serve` with `--tenant-header NAME --require-tenant` and a listener key (`--require-key-env`) that only the gateway
holds, so no request reaches `serve` without passing the gateway. Binding a tenant to a listener key inside `serve` is not
supported.

## Keys

Whose credentials reach the lead depends on the route:

| route | what the lead receives |
|---|---|
| with its own key (`--route-key-env ROUTE=ENV_VAR`, a lead's `key_env` in the config file, or `$CLOUDFLARE_API_TOKEN` for Clef) | `Authorization: Bearer <the route's key>`, in place of any caller header. Callers hold no lead credentials. |
| without one | the caller's own `Authorization` header, unchanged, on every forwarded request **and on every background audit** of a local answer, which the caller did not ask for |

- For a setup where callers hold no lead credentials, give every route its own key with `--route-key-env` or `key_env`, and
  control who reaches the listener with `--require-key-env`.
- An unset key variable (`--route-key-env` or `key_env`) stops `serve` at startup with an error that names it, so a deploy that
  drops the variable cannot silently start forwarding callers' tokens. An empty value or `implicit` means the route sends no
  key on purpose.
- Keys are read from the environment only. The config file names the variable, never the key. Keys are not written to the
  capture log, the snapshot, or the status page.
- `judge` and `train` read their lead's key from `--lead-key-env` or a preset's `key_env`, with the same rules.

## Recommended setup

1. Run `serve` on loopback, as a user that owns nothing else. If anything else must reach it, set `--require-key-env`.
   Give each route its own lead key so callers hold no lead credentials.
2. Start in `--mode shadow` in a private working directory (the capture log and snapshots are written there by default), and read the capture log before letting a question answer locally (the default `serve` mode answers a question once it graduates). For a trial that writes nothing, add `--no-capture --no-snapshots --no-model-download`.
3. Leave `--capture-bodies` off unless you are debugging, and delete the log afterwards.
4. Keep snapshot directories private and out of version control.
5. Report a vulnerability to the maintainer privately rather than in a public issue.
