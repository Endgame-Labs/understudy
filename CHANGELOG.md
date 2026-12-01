# Changelog

All notable changes to Understudy are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).
The release steps are in [RELEASING.md](RELEASING.md).

## [Unreleased]

## [0.5.0] - 2026-12-01

An opt-in graduation policy that bounds false graduations across repeated refits at far less cost than `sequential`.

### Added

- `--graduation paced`: alpha-spending over the examples a question has learned rather than its refits. A look is counted when
  the examples double (or grow by half the window), each spends `0.05 * (spent(n) - spent(prev))` with
  `spent(n) = 1 - sqrt(n0 / n)`, and a graduated question's re-tests spend nothing. As safe as `sequential` in the simulation
  (at most 0.1% of below-target questions ever graduate, against up to 20% for `pointwise`) with more coverage; on the
  600-item replays it keeps 18% of `pointwise`'s local answers (`sequential` 10%), so `pointwise` stays the default. The
  production pilot recipe now uses `paced` ([graduation](docs/graduation.md#spending-over-evidence---graduation-paced)). (#58)

## [0.4.1] - 2026-12-01

The capture log accounts for every request, failed lead answers no longer use up learner slots, and a failed snapshot
save is retried.

### Fixed

- Requests refused before any lead call (no listener key, an unknown path or model, a bad body, a tenant header problem)
  now get a `kind: "rejected"` capture line, and requests whose post-response work was dropped are counted in a
  `kind: "dropped"` record, so the capture log accounts for every request. (#55)
- A failed or partial lead answer (a 429 or 5xx, a 2xx without the question, an unreadable answer) no longer creates a
  learner, so it cannot use up `--max-learners` and keep answered questions from being learned. (#56)
- A failed snapshot save no longer marks the namespace saved: it is retried at the next save point, the idle tick, and
  shutdown, instead of never (even when the disk had recovered). `snapshot_errors` in `/status` and
  `understudy_snapshot_errors_total` in `/metrics` count the failures. (#57)

## [0.4.0] - 2026-12-01

Operability: refits and snapshot saves no longer hold up local answers, Prometheus metrics, capture log rotation,
per-question serving rules that change without a restart, an optional labeled evaluation that vetoes `auto` designs
less accurate than the lead, and a tested wire contract for the OpenAI Decisions adapter.

### Added

- `--question-policy FILE`: per-question serving rules by spec hash, optionally per model. `forward` keeps a question off
  local answers while the others stay local, `approve` allows one, and with `--require-approval` only approved questions
  answer locally. A request with a refused question is forwarded whole and still learned from. The file is re-read within
  a second of changing, with no restart; a file that does not parse keeps the previous rules and shows the error in
  `/status`. `/status` shows each learner's `policy` and counts `policy_forwarded`. (#41)
- A wire contract for the OpenAI Decisions adapter in [docs/api.md](docs/api.md#decisions-wire-contract): for each request
  and response field and header, what is passed through, what is read for learning, and what a local answer carries, and what
  happens on each error class. Fixture-based tests cover every class (400, 401, 403, 404, 422, 429 with `Retry-After`, 5xx,
  refusals, partial, malformed, and cut-off answers): each is relayed unchanged and teaches nothing. (#54)
- Provider verification notes for the Decisions adapter. Fireworks' `/inference/v1/decisions` (model
  `accounts/fireworks/models/rune`) was verified live on 2026-12-01: the same response shape as OpenAI's, for text input in
  user messages; it refuses `developer` messages and `input_json` parts with a 422. (#54)
- Capture log rotation: `--capture-max-mib N` rotates the log before a record would take it past N MiB (`FILE` becomes
  `FILE.1`, and so on), and `--capture-keep K` (default 5) bounds the rotated segments. `SIGHUP` reopens the capture log at
  its path, for logrotate's rename-then-HUP rotation. Records are never split or lost at a rollover, and every segment is
  `0600`. (#42)
- `GET /metrics`: the counters of `GET /status`, a demotion count, latency histograms of local and lead answers, and per
  question (spec hash) its requests by who answered, background audits by result, demotions, learner state, examples, and
  latency, in the Prometheus text format. It needs the listener key like `GET /status`, never takes a namespace's learner
  lock, and its per-question series are bounded by `--max-namespaces` and `--max-learners`. (#50)
- `--eval-labels FILE` (with `--eval-margin`, default 0.01, and `--eval-min-rows`, default 50) gives `auto` a labeled
  evaluation set in the production pilot's label format. At each refit a graduated candidate whose out-of-fold accuracy on
  the labeled examples of its window is below the lead's by more than the margin is vetoed and cannot serve; the race
  record, `understudy status`, the replay summary, and `serve`'s `/status` report the labeled rows, each candidate's
  accuracy against the lead's, and the vetoes, and say when no labels were supplied. Without the flag nothing changes. In
  replays of the synthetic sets with labels for the first 100 items, the three questions where `auto` is harmful
  (payment_flip, politer_reply, and retry_exception) lost 27 correct answers over six runs instead of 154 (politer_reply
  0 to 1 of 600 instead of 28 at 78.2% coverage instead of 80.0%; payment_flip 0 to 7 instead of 30 to 31 at 25% to 33%
  coverage instead of 69% to 70%; retry_exception 9 to 10 instead of 16 to 21), and the other four graduating questions
  lost 9 instead of 10, with less coverage on output_kind (Rune) and passage_answers. Labels for a random 15% of the items
  changed nothing on the harmful questions: too few were in the window when the serving design was chosen. (#53)

### Changed

- `GET /status` reports each namespace's learners from a view the worker caches after every job, refit, and upgrade, so it
  never waits for the worker and `learners` is never the string `"busy"`; the JSON shape is otherwise unchanged. (#50)
- `serve` computes a refit and writes a snapshot without holding the namespace: it copies the examples (or the state to
  save) under the lock, fits and cross-validates (or writes the files) without it, and takes the lock again only to swap
  the new fits in. Requests no longer wait out a refit and fall back to the lead. On the demo's traffic at 100 requests per
  second, `local_busy` fell from 80 to 119 of 600 requests (about 15%) to 0 to 2, and local answers rose from 249 to 274 to
  306 to 326 (`keywords` and `auto`). (#44)
- `understudy demo run` learns each answer (and installs any refit) before sending the next request and seeds its audit
  draws, so it prints the same result on every run: 325 of 600 requests answered locally, the first at request 102,
  97.2% agreement with the lead, and 96.2% accuracy against 95.8% for the lead alone. `understudy demo send` sends at most
  200 requests per second (`--rate`), and the docs quote its result as a range. (#44)

### Fixed

- A 2xx from a Decisions lead that is not a Decisions response (an `answers` object in place of the array, say) is no longer
  read as a System One response and learned, in a forward or an audit. A choice answer that names a value the question does
  not list, or a score outside the question's levels, now teaches nothing; before, such a score was learned as the nearest end
  level. (#54)

## [0.3.1] - 2026-12-01

Security and correctness fixes: a revoked key stops getting local answers at once, the caller check and tenant header
are tighter, a namespace that can never learn fails startup or `/healthz` instead of looking healthy, and the documented
no-write trial writes nothing.

### Added

- CI and `scripts/set-version` run `scripts/check-root`, which fails when the repository root holds a file or directory
  that is not on its allowlist, so a scratch file cannot reach a release commit again. (#46)
- `--require-tenant`: with `--tenant-header`, a request without the tenant header is refused with a 400 instead of sharing
  the namespace without a tenant. `docs/security.md` has a new Tenants section: the header partitions learning but is taken
  as sent, and a gateway that strips it, authenticates the caller, and sets it makes it an identity. (#51)

### Removed

- `h.txt`, a dump of live response headers from the Decisions adapter's verification, committed by mistake in the v0.3.0
  release commit. It held no credential. The v0.3.0 tag and its source archive still contain it. (#46)

### Fixed

- The production pilot's scorer (`docs/production-pilot.md`) counts every request that asks the question, applies
  `serve`'s whole-request rule in a shadow log (an opaque question or a question without a prediction forwards the
  request), and scores the lead's answer on forwarded requests. Before, it dropped those requests, which overstated
  coverage and left their labels out of both accuracies. A test runs the documented scorer on fixed and captured logs. (#40)
- `--tenant-header`: a request with the header more than once is refused with a 400 `invalid_request`. Before, its
  namespace came from the first value while the lead got every value, so the lead could answer for one tenant into
  another's learners. (#49)
- `--tenant-header`: at startup, a tenant's snapshot is restored only when `--tenant-header` is set, and one without a
  tenant only when `--require-tenant` is not. Before, restarting without the flag restored tenant snapshots that no request
  could match, and they held `--max-namespaces` slots. (#49)
- `serve --understudent auto` with only model-free `--candidates` (any of `keywords`, `shape`, `checklist`, `memo`, and
  `rules`) no longer loads or downloads EmbeddingGemma 2 on the first learned request, and its snapshots record no encoder,
  so they reload on a host without the checkpoint. (#48)
- The documented in-memory trial now writes nothing to disk: it is `serve --no-capture --no-snapshots --no-model-download` in
  the README, security, getting-started, and API docs. `--no-capture --no-snapshots` alone left the default `auto` free to
  download the embedding model into the Hugging Face cache. A failed model fetch now removes the directories it created
  instead of leaving an empty `models--google--embeddinggemma-2/snapshots/<rev>` behind. (#43)
- `serve` with the default `auto` understudent and `--layers`, `--attn-layer`, or `--readout` no longer fails every
  namespace while only the model-free designs race: the options are checked at startup against every candidate, including
  the deep and net tiers that join when the model loads, and held for those tiers. A combination no candidate can use
  (for example `--candidates keywords,shape --layers 4,8,12`, or an `--attn-layer` outside `--layers`) stops `serve` at
  startup with the error. (#45)

### Changed

- `GET /healthz` returns a 503 that names the route and model of each namespace that can never learn (its learners could
  not be built), instead of `200 ok`. The error text stays in `GET /status`. (#45)

### Security

- A 401 or 403 from the lead to a background audit (`serve`) or to `race`'s lead call now revokes the caller at once, as
  one to a forwarded request did. Before, a key revoked at the lead kept getting local answers for up to
  `--caller-check-secs` (600 s). `race` now also counts a local answer withheld from an unverified caller in
  `local_unverified` and marks it `caller_unverified` in the capture log, as `serve` does. (#47)
- The caller check is keyed by route, model, tenant, and `Authorization`, not route and `Authorization` only: the lead
  accepting a key for one model or tenant no longer lets it get local answers for another. `docs/security.md` documents the
  window and what the check does not model. (#52)

## [0.3.0] - 2026-12-01

An OpenAI Decisions API lead: callers send `POST /v1/decisions` to Understudy, which forwards it unchanged, learns from the
answers, and answers graduated questions locally in the Decisions shape.

### Added

- `serve` takes OpenAI Decisions requests on `POST /v1/decisions` for a Decisions route (`--decisions-route MODEL=URL`, a
  `kind = "decisions"` lead, or a route URL ending in `/decisions`). The request bytes go to the lead unchanged; learning
  reads `predicate`, `choice`, and `score` questions and the ordered answers as System One, refusals and image requests are
  never learned, and a request whose questions have all graduated is answered locally in the Decisions shape. (#25)

### Changed

- A System One request (`POST /v1/systemone`) whose model is routed to a Decisions lead, or a Decisions request routed to a
  System One lead, gets a 400 `invalid_request` that names the route, and is not forwarded. Before, a System One body sent to
  a lead URL ending in `/decisions` went upstream and failed there with `Missing required parameter: 'input'`. (#25)

## [0.2.0] - 2026-12-01

Try it in ten minutes: a built-in demo that needs no lead account, a getting-started page, and a production pilot recipe.
Also: tenants on a shared route can be kept apart, audits survive other questions' refits, and one bad question no longer
fails a whole chat request.

### Added

- `understudy demo`: try Understudy with no lead account. `demo run` starts a demo lead that answers from recorded answers
  bundled with the binary (the synthetic `output_kind` dataset), an in-memory `serve` in front of it, and 600 requests in
  order, and prints where the question graduated and a summary; in about a second, 291 of 600 requests are answered
  locally. `demo lead` and `demo send` run the two ends around a separately started `serve`. (#22)
- `docs/getting-started.md`: install, `understudy demo run` and the same demo in three processes around a real `serve`, the
  `x-understudy` header, and next steps. The README links it first. (#23)
- `docs/production-pilot.md`: a recipe for enabling local answers on production traffic. It covers shadow mode on
  representative, time-ordered traffic, evaluation against independent labels joined to the capture log by `state_sha`,
  per-class error rates, p50 and p99 latency from the capture log, rollback thresholds and a graduation policy chosen
  before enabling local answers, a canary, the rollback, and monitoring of `/status`, audits, and demotions. (#24)
- `--tenant-header NAME` keeps tenants on a shared route apart: each value of the header gets its own namespace,
  learners, and snapshot, so one tenant's traffic never trains the local answers another gets. Without it, all callers of
  a route and model share learners, which the docs now say. (#34)

### Fixed

- An audit of a local answer is discarded as stale only when its own question refit before the lead answered. The fit
  version was kept per namespace, so a refit of any other question in the same model discarded it, which slowed the
  demotion of a bad learner whose neighbors were busy. (#28)
- A chat route no longer turns a whole request into a 502 when one question's chat answer is unusable or its call
  fails. The other questions are answered and learned from, and the response is a 200 with a top-level
  `errors: {name: {type, status, message}}` for the failed questions. The request fails only when every question
  failed. The `chat` CLI lead retries only the questions that failed. (#29)

## [0.1.2] - 2026-12-01

Contributor experience: a faster test loop, CI that checks the declared minimum Rust version, macOS, and the documented
commands, benchmarks that leave the checkout clean, and fixes for two flaky tests, one of which was a real bug.

### Added

- CI checks the build at the declared minimum Rust version (`cargo check --locked --all-targets`), runs the Rust tests on
  macOS, fails on compiler warnings, and runs `scripts/smoke`: the documented version check, model-free replay, in-memory
  shadow trial with a clean `SIGTERM` exit, and container entrypoint, from a clean directory with no network or model.
  (#14, #27, #31)

### Changed

- The integration tests are one crate, `tests/it/`, with a module per former file. One test binary is linked instead of
  17, and a cold `cargo test --release` on 8 cores takes 205 s instead of 378 s. Run one area with
  `cargo test --release --test it serve::`. (#26)

### Fixed

- `serve` no longer loses a background audit that is in flight at shutdown, and `wait_idle` no longer returns before
  an audit's lead answer is queued for learning. The audit counter was released before the answer was queued, so
  shutdown could drop the audit and `an_audit_compares_the_prediction_that_was_served_at_the_fit_that_served_it` failed
  now and then. (#21)
- `race_forwarded_calls_add_no_latency_to_the_lead` and the shadow overhead test no longer fail on loaded machines: they
  accept 10 ms of added p50 latency, or 15% of the direct call's p50 when the runner is slow, and a new test checks the race
  invariant without timing noise (a forwarded race answer never waits for a local path held for seconds). (#21)
- A local benchmark leaves the checkout clean: `understudy-bench` writes runs to `bench-runs/` (gitignored) by default,
  not the tracked `runs/`. `--runs-dir DIR` chooses another directory; the committed runs use `--runs-dir runs`. (#30)
- The declared minimum Rust version is 1.89, in `Cargo.toml`, the vendored encoder, and `CONTRIBUTING.md`. 1.88 never
  built: the encoder's AVX-512 intrinsics were stabilized in 1.89. (#14)

## [0.1.1] - 2026-12-01

Documentation that matches the code: what `serve` writes to disk, which leads work, what graduation guarantees, and how
accurate the benchmark results are against the ground truth, not only against the lead.

### Fixed

- The build has no warnings: `package.homepage` (the same URL as `repository`, which the Homebrew formula and `.deb` use
  instead) is gone, and an unused variable in a test is removed. (#31)
- The release workflow retries the download of its build tool (`dist`). A transient download failure stopped the first
  v0.1.0 release run before it built anything.
- `docs/security.md` and the README say that `serve` writes the capture log and snapshots by default, show
  `--no-capture --no-snapshots` for an in-memory trial, and list what a snapshot keeps per design: a state hash and
  features, and the state text only for `rules`. The page said both files were opt-in. (#12)
- The shadow-to-serve example in `docs/examples.md` names its lead with `--lead-url` and stops the shadow process before
  starting `serve` on the same port. The first replay example uses only model-free designs, so it runs from a clean
  checkout with no credentials and no model; the encoder comparison follows a one-time `understudy model fetch`. (#13)
- `understudy-bench run` exits non-zero and names the failed systems when any system fails. It used to log `FAILED` and
  exit 0, so a partial benchmark looked like a success. (#13)
- The README no longer lists OpenAI's Decisions API as a working lead (its adapter is planned), and `docs/api.md` no
  longer describes the removed pass-through of unknown paths: any path but `/v1/systemone`, `/healthz`, and `/status` is a
  404 and is never forwarded. (#20)
- The README and `docs/benchmarks.md` report accuracy against the synthetic ground truth and the change against the lead
  alone next to coverage and agreement, and say when agreement is a poor proxy. The README table had called the `auto`
  results on payment_flip, politer_reply, and retry_exception helpful; they lose 16 to 31 correct answers of 600 against
  the lead, and the benchmark's own verdict is harmful. `docs/benchmarks.md` and `docs/understudents/auto.md` list as a
  limitation that `auto` does not avoid such designs, and what to do instead. (#35)
- `docs/graduation.md` and the README state what each graduation policy controls and what it does not (repeated looks,
  candidates, and the threshold scan within one attempt), that audits and demotion act only after wrong answers reach
  callers, and the expected number of wrong local answers before a bad learner is demoted, from the audit rate, window,
  and demotion rule. The claim that demotion catches a bad graduation within about 20 audits held only for a learner at
  about 70% agreement or worse. `cargo run --release --example demotion_sim` reproduces the numbers. The default policy
  stays `pointwise`. (#36)

## [0.1.0] - 2026-12-01

The first release that is not a preview. It fixes the ways `serve` could lose or corrupt what it learned, and closes two
ways around the lead's own access checks.

### Added

- A release process: `RELEASING.md` with the release steps, an `[Unreleased]` changelog section that each change adds to,
  and `scripts/set-version`, which sets the version in `Cargo.toml`, `Cargo.lock`, and the pinned install commands.

### Changed

- `serve` restores the namespaces in `--snapshot-dir` at startup when their recorded route, model, upstream, and
  configuration match the current routes. Graduated questions are answered locally from the first request after a
  restart, including during a lead outage; before, a namespace loaded only on its first successful lead answer. (#15)
- The snapshot format is `understudy-snapshot/2`: each save writes its fits to a new `fits.<gen>` directory named in
  `snapshot.json`. Version 1 snapshots still load and are rewritten in the new format at the next save. (#16)

### Fixed

- `docs/security.md` says whose credentials reach the lead: without a route key, the caller's `Authorization` is forwarded,
  background audits included. It also lists the default model download from Hugging Face. (#18)
- `understudy serve` handles `SIGTERM` and `SIGINT`: it stops accepting, drains race lead calls and audits, finishes the
  queued learning, saves every snapshot, and exits 0. Before, the process died without saving, and everything learned since
  the last periodic save was lost, including demotions. (#16)
- A snapshot save is crash-safe: `snapshot.json` is replaced last, by a rename, so a crash mid-save can no longer pair new
  fits with old metadata. (#16)
- A snapshot holding examples recorded while a question was lead-only reloads. Before, those examples were saved as empty
  encoding files, and the reload failed with `no parts`, which disabled the whole namespace. Snapshots saved that way now
  load too. (#17)
- Encodings completed after a lead-only spell, or after the encoder designs join an `auto` race, are written to the
  snapshot. Before, the file of the first, smaller encoding was kept, and a restart lost the encoder features. (#17)
- `serve` learns from compressed lead responses. A caller that sends `Accept-Encoding: gzip` (Python `requests`, `httpx`,
  Go, and Node all do by default) used to get a gzip answer from the lead that was relayed but never learned from. The
  caller still gets the encoded bytes; learning reads a decoded copy of `gzip`, `deflate`, and `zstd` responses. (#19)

### Security

- A caller whose credentials the lead had never accepted could get local answers once a question graduated, because a
  local answer never reaches the lead. On a route where the caller's `Authorization` goes to the lead, `serve` and `race`
  now answer a caller locally only when the lead accepted the same credentials on that route within `--caller-check-secs`
  (default 600); others are forwarded. A route with its own key is unchanged. `--no-caller-check` restores the old
  behavior. (#33)
- An unset key variable (`--route-key-env`, or a lead's `key_env` in the config file) stops `serve` at startup. Before, it
  printed a warning and the route forwarded callers' own `Authorization` headers to the lead instead. An empty value or
  `implicit` still means no key. (#18)
- `--require-key-env VAR` adds a listener key: every request but `GET /healthz` must carry it as `X-Understudy-Key` or
  `Authorization: Bearer`, or gets a 401. The key is never forwarded. (#33)
- The container image listens on `0.0.0.0:8787` only when `--require-key-env` is given, and on loopback otherwise (pass
  `--bind 0.0.0.0:8787` to override). Before, it listened on every interface with no authentication. `serve` warns when it
  listens on a non-loopback address without a key. (#33)
- Capture logs, snapshots, the rules cache, and the encode cache are created private to the service user: directories
  `0700` and files `0600`, whatever the umask. Before, they followed the umask and were usually world-readable, and
  snapshots hold state text. An existing capture log or snapshot is tightened when it is next opened or saved. (#37)

## [0.1.0-preview.2] - 2026-11-02

### Changed

- `understudy serve` defaults to `--mode serve`: questions are answered locally once they graduate, with no restart. Use `--mode shadow` to watch without answering.

### Fixed

- The shell installer command pins the release URL, because `releases/latest` returns 404 while only pre-releases exist.
- The `.deb` instructions use `curl` and the renamed asset (`understudy_0.1.0.preview.2_amd64.deb`) instead of `gh`.
- The Docker entrypoint passes `--version`, `--help`, and subcommands through to `understudy`, so `docker run IMAGE --version` works.
- The `understudy --help` about-text matches the package description.

## [0.1.0-preview.1] - 2026-11-02

First public preview release.

### Added

- `understudy serve`: an HTTP proxy that accepts System One requests (`POST /v1/systemone`), forwards them to a lead model,
  and learns from the lead's answers. Modes: `forward`, `shadow`, `serve`, and `race`. Local answers carry the
  `x-understudy: local` header. `GET /healthz` and `GET /status` report server health and per-question state.
- Question lifecycle: out-of-fold cross-validation, Wilson-bound graduation (with an opt-in sequential mode), novelty
  forwarding, sampled audits, and demotion back to the lead.
- 11 understudent designs: `lite`, `keywords`, `probe`, `deep`, `neighbors`, `shape`, `blend`, `memo`, `net`, `checklist`, and
  `rules`, plus the `ladder` and `auto` selectors that race or stack them per question.
- Lead adapters: System One (Jev and compatible endpoints), OpenAI-compatible chat endpoints (for example Fireworks Rune),
  and Cloudflare Clef, with lead presets read from a config file.
- Snapshots: per-question examples, fitted models, and audit windows saved to `--snapshot-dir`, so a restart keeps what was
  learned.
- Model fetch for the embedding model used by the encoder designs.
- A capture log (`--capture`) of requests, timings, and answers.
- The `understudy-bench` harness: replay and cold-start benchmarks over the synthetic datasets in `data/`, with committed
  results and cost-at-scale tables.
- Release pipeline: archives for x86_64 and aarch64 Linux and macOS with SHA-256 checksums, a shell installer, a Homebrew
  formula, `.deb` packages, and a container image.

[Unreleased]: https://github.com/endgame-labs/understudy/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/endgame-labs/understudy/releases/tag/v0.5.0
[0.4.1]: https://github.com/endgame-labs/understudy/releases/tag/v0.4.1
[0.4.0]: https://github.com/endgame-labs/understudy/releases/tag/v0.4.0
[0.3.1]: https://github.com/endgame-labs/understudy/releases/tag/v0.3.1
[0.3.0]: https://github.com/endgame-labs/understudy/releases/tag/v0.3.0
[0.2.0]: https://github.com/endgame-labs/understudy/releases/tag/v0.2.0
[0.1.2]: https://github.com/endgame-labs/understudy/releases/tag/v0.1.2
[0.1.1]: https://github.com/endgame-labs/understudy/releases/tag/v0.1.1
[0.1.0]: https://github.com/endgame-labs/understudy/releases/tag/v0.1.0
[0.1.0-preview.2]: https://github.com/endgame-labs/understudy/releases/tag/v0.1.0-preview.2
[0.1.0-preview.1]: https://github.com/endgame-labs/understudy/releases/tag/v0.1.0-preview.1
