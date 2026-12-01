<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/art/understudy.dark.png">
    <img width="654" alt="Understudy: a little theatre stage where a figure stands in a pool of light between tied-back curtains." src="docs/art/understudy.light.png">
  </picture>
</p>

# understudy

Understudy is a drop-in, CPU-only proxy for System One models such as Jev, Rune, and Clef (the "lead" models).

System One models are cheap and fast enough that they spread into infrastructure: data pipelines, ETL, MapReduce jobs, event reactors, and Kafka consumers. At that volume, the same narrow questions get asked millions of times, and the lead bill grows with them (Jevons paradox). Understudy is for that situation. If your System One volume is small, you don't need it.

Understudy forwards each request to the lead and trains small CPU models, *understudents*, on the lead's answers: an extremely narrow distillation of "What Would Jev Do?". Several understudent designs compete on each type of request. When one reaches near-parity with the lead, it graduates, and Understudy answers that question itself instead of calling the lead.

It never stops auditing graduated understudents against the lead. Requests drift, outliers appear, and cardinality grows, so any understudent that slips is demoted and the question goes back to the lead.

```mermaid
flowchart TD
    C["caller"] -->|"request"| U(("understudy"))
    U -->|"graduated"| S["Student answers"]
    U -->|"not graduated"| L["Lead answers<br/>(Jev/Rune/etc.)"]
    S --> R["response"]
    L --> R
    R -->|"same API, same shape"| C
    L -.->|"examples"| T["understudents<br/>(design race per question)"]
    T -.->|"graduation"| U
```

Most understudent designs are a linear model over one of three inputs: hashed word and character n-grams, structural
features of the text, or EmbeddingGemma 2 vectors. There are 11 designs ([docs/understudents](docs/understudents/README.md)).

## Production Loop

A request is answered by its understudent only when the question has graduated ([graduation statistics](docs/graduation.md)).
Otherwise, the lead answers, and the request becomes a training example. Sampled audits compare the understudent with the
lead, and bad audits demote it.

```mermaid
flowchart TD
    R["live request"] --> G{"graduated, confident,<br/>not novel?"}
    G -- "yes" --> S["understudent answers"]
    G -- "no" --> L["lead model answers<br/>(returned to the caller)"]
    L --> X["store the example"]
    S --> AU["sampled audit:<br/>student vs lead"]
    AU -- "agree" --> G
    AU -- "bad audits" --> D["demote: back to the lead"]
```

## Learning/Graduation Loop

In `auto` mode, every candidate design is refit on each question's examples, and only one that clears the bar may serve.

```mermaid
flowchart TD
    E["examples accumulate<br/>per question"] --> F["each refit: fit every candidate<br/>(keywords, shape, checklist, memo,<br/>deep, probe, ...)<br/>with grouped out-of-fold CV"]
    F --> B{"clears the bar?<br/>Wilson lower bound<br/>+ minority-class agreement"}
    B -- "none" --> E
    B -- "one or more" --> P["auto picks the best<br/>(the cheaper one when close)"]
    P --> SV["it serves"]
    SV -- "audits demote it" --> E
```

## Scope

Understudy targets narrow, repetitive decisions: yes/no gates, classification, routing, triage, moderation, relevance,
and judging. In questions such as "Is this support ticket urgent?", "Does this passage mention a refund?", and "Is this
tool output an error?", the question is fixed and only the content varies. A small model can learn these from a few
hundred lead answers.

Understudy does not help with broad single-question decisions over large state spaces, such as choosing a move in a game.
Those questions stay on the lead and never graduate; they cost only the forwarding overhead (about 0.3 ms per call, with
no extra lead spend). Decisions that compare two changing texts (a fresh query against a fresh passage, as in search
relevance or reranking) are also lead-only for these small models. Because nothing is answered locally until it
graduates, a question that cannot be learned stays on the lead.

## Setup

New to Understudy? [Getting started](docs/getting-started.md) goes from install to a locally answered question in about
ten minutes with `understudy demo run`, which needs no lead account.

1. **Install**

   Pick one channel. [docs/install.md](docs/install.md) has the details and checksum verification.

   - Homebrew: `brew install endgame-labs/oss/understudy`
   - Shell installer: `curl -fsSL https://github.com/endgame-labs/understudy/releases/latest/download/understudy-installer.sh | sh`
   - Debian and Ubuntu: `curl -fsSLO https://github.com/endgame-labs/understudy/releases/download/v0.1.2/understudy_0.1.2_amd64.deb && sudo apt install ./understudy_0.1.2_amd64.deb`
   - Docker: `docker run -p 127.0.0.1:8787:8787 -e UNDERSTUDY_KEY -v understudy-data:/data ghcr.io/endgame-labs/understudy:latest --require-key-env UNDERSTUDY_KEY --lead-url <URL>` (callers send `X-Understudy-Key`)
   - From source: `cargo install --git https://github.com/endgame-labs/understudy`

2. **Run**

   ```bash
   understudy serve --lead-url <your lead's /v1/systemone URL>
   ```

   It forwards every request to the lead until a question graduates, then answers that question itself; add `--mode shadow` to watch without answering. By default it writes a capture log (`understudy-capture.jsonl`) and snapshots (`understudy-snapshots/`) in the working directory; add `--no-capture --no-snapshots` to keep everything in memory. See [security](docs/security.md#what-it-writes-to-disk) for what they hold. Before answering production traffic locally, follow the [production pilot](docs/production-pilot.md): shadow mode, independent labels, per-class errors, p99 latency, and rollback thresholds.

3. **Point your app at it**

   Point your app at it. If you use the TypeSafe SDK, that's one environment variable, no code change (it only affects the TypeSafe SDK):

   ```bash
   export TYPESAFE_BASE_URL=http://127.0.0.1:8787
   ```

   The same works with [TypeSafe Jev](docs/leads/typesafe-jev.md), [Fireworks Rune](docs/leads/fireworks-rune.md), [Cloudflare Clef](docs/leads/cloudflare-clef.md), and OpenAI-compatible chat endpoints (the `chat` adapter). An adapter for [OpenAI's Decisions API](docs/leads/openai-decisions.md) is planned.

   Any HTTP client can send the same request with curl:

   ```bash
   curl -s http://127.0.0.1:8787/v1/systemone \
     -H 'content-type: application/json' \
     -d '{
       "model": "jev-latest",
       "questions": {
         "urgent": {
           "type": "noul",
           "instructions": "Is this support ticket urgent?",
           "criteria": {
             "true": "the customer cannot work, loses money, or reports a security problem",
             "false": "a question, a request, or a complaint that can wait"
           }
         }
       },
       "state": {
         "subject": "Cannot log in since this morning",
         "body": "Our whole team is locked out and we have a launch today."
       }
     }'
   ```

### Modes

| `--mode` | Behavior |
|---|---|
| `forward` | Forwards every request to the lead and logs it. Does not train. |
| `shadow` | Watch only: forwards every request to the lead, trains on its answers in the background, and logs the candidate local answer. Never answers locally. |
| `serve` (default) | Forwards every request to the lead until a question graduates, then answers that question locally when it is confident. Demotes it on bad audits. No restart is needed. |
| `race` | Calls the lead and the local model concurrently and returns whichever valid answer finishes first. |

See [docs/benchmarks.md](docs/benchmarks.md) for offline replay benchmarking and [docs/examples.md](docs/examples.md) for end-to-end examples.

## API

Request body: `{"model", "questions": {name: {"type", "instructions", "criteria"}}, "state": any JSON}`. Supported question types are `noul` (yes/no), `choice` (one of several options), and `score` (ordered levels).

Response body: `{"model", "answers": {name: answer}, "usage": {...}}`.

- Forwarded responses return the lead's exact bytes with `x-understudy: lead`. Upstream errors (400, 402, 413, 422, 429, and 503 with `Retry-After`) pass through unchanged.
- Local responses return `x-understudy: local` and all-zero `usage` fields. In `serve` mode, a request is answered locally only if every question in the request qualifies.
- `GET /healthz` and `GET /status` report server health and each question's state (`learning`, `graduated`, `demoted`, `lead_only`).

See [docs/api.md](docs/api.md) for the full contract and `curl` examples.

## Graduation

Each question retains its 2,000 most recent lead answers. Every 100 examples, Understudy refits the model and computes 5-fold out-of-fold predictions. A question graduates at the lowest confidence threshold where the out-of-fold predictions at or above that threshold satisfy both conditions:

- The Wilson lower bound of agreement with the lead is at least 0.90 across at least 30 rows.
- The minority class agrees at a Wilson lower bound of at least 0.80.

One-sided variants allow a yes/no question to graduate on "no" only or "yes" only. After graduation, roughly 1 in 10 local answers is audited against the lead. A Wilson bound over the last 100 audits demotes the question if it has drifted. Input states outside the observed training distribution are forwarded as novel. Passing `--graduation sequential` (opt-in) allocates the error budget across refits so repeated evaluations do not graduate a below-target question by chance. See [docs/graduation.md](docs/graduation.md#guarantees).

| | `pointwise` (default) | `--graduation sequential` |
|---|---|---|
| each refit's test (agreement with the lead, out of fold, 95% Wilson) | controlled | controlled, at a stricter z |
| repeated looks across refits | not controlled | controlled (alpha spent over attempts, at most 0.05 in total) |
| several candidates in one attempt (`auto`, `ladder`) | not controlled | controlled (Bonferroni) |
| the 50-threshold scan within one attempt | not controlled | not controlled (`--abstain calibrated` removes it) |
| accuracy against a ground truth | not tested | not tested |

Both policies rely on audits and demotion after graduation, and those act only after wrong local answers have reached callers. With one local answer in ten audited and demotion judged from 20 audits, a bad learner answers about 200 times before it can be demoted. The expected number of wrong local answers before demotion is about 100 at 50% agreement with the lead, 68 at 70%, 84 at 80%, 150 at 85%, and 300 at 88% ([the arithmetic](docs/graduation.md#wrong-answers-before-demotion)). The default stays `pointwise`; `--graduation sequential` is recommended for new routes where a wrong local answer is costly.

## Benchmarks

Every call answered locally avoids a paid lead call. Savings grow linearly with call volume while the understudent uses only CPU time. At the measured lead rate, 80% coverage (72% net of audits) saves about $45,000 per billion calls against about $2 of CPU time with a lightweight design (about $830 with an encoder design), and 5 to 70 times that amount at larger-model prices ([Cost at scale](docs/benchmarks.md#cost-at-scale)). Local inference also lowers latency (about 0.1 ms versus ~80 ms for the lead) and continues serving graduated questions when the lead is slow or unreachable. Coverage is not free of errors: the table below reports the accuracy each result cost or gained against calling the lead every time.

The benchmark suite covers 11 synthetic question types (the datasets in [data/](data/README.md)) across both leads with all model designs competing (replay, cold start, target 0.90). Coverage is the share of calls answered locally. Agreement is the share of those local answers that equal the lead's. Accuracy is against each item's ground-truth label over all 600 calls (local and forwarded), next to the lead's own accuracy on the same calls; the change in parentheses is the difference in correct answers out of 600. The rows are `auto`, the default design:

| question type | Jev: coverage @ agreement | Jev: accuracy vs lead-only | Rune: coverage @ agreement | Rune: accuracy vs lead-only | `auto` served (local latency) |
|---|---:|---:|---:|---:|---|
| pairwise preference | **80%** @ 94.2% | 95.2% vs 99.8% (−28) | **80%** @ 94.2% | 95.2% vs 99.8% (−28) | keywords (**~0.2 ms**) |
| yes/no gate | **69%** @ 91.5% | 94.5% vs 99.7% (−31) | **70%** @ 92.3% | 94.7% vs 99.7% (−30) | deep (~65-90 ms) |
| classify tool output | **55%** @ 98.5% | 95.5% vs 96.3% (−5) | **64%** @ 97.9% | 95.5% vs 95.8% (−2) | keywords, then deep |
| yes/no gate (retry?) | **53%** @ 93.4% | 96.5% vs 100.0% (−21) | **51%** @ 94.8% | 97.3% vs 100.0% (−16) | probe, then deep |
| error detection | **25%** @ 98.0% | 95.0% vs 94.5% (+3) | **39%** @ 97.4% | 92.7% vs 92.3% (+2) | deep / `probe` |
| passage relevance, triage score | 11-14% | −2 to −3 | 0-16% | 0 to −3 | deep, partial |
| lookups, graded sentiment, needles in long text | 0% | lead-only | 0% | lead-only | **lead-only** |

High agreement does not mean no accuracy loss. Where the lead is close to the ground truth (the first, second, and fourth rows), every disagreement is a wrong answer, so a design that clears the 0.90 agreement target loses 2.7 to 5.2 points of accuracy at that coverage; the benchmark marks those three `auto` results harmful. A design picked on labeled data stays within 3 correct answers of the lead at lower coverage: `probe` at 78% on pairwise preference, a cheap design at 25-27% on the two yes/no gates. `auto` has no ground truth and does not avoid the harmful design, so evaluate a question on labeled data before serving it where accuracy matters, and pin the design or raise `--target` ([Agreement and accuracy](docs/benchmarks.md#agreement-and-accuracy), [Limitations](docs/benchmarks.md#limitations)).

Lead latency is ~80-90 ms. The lightweight designs answer in about 0.1 ms and the deep encoder design in about 65-90 ms.

See [docs/benchmarks.md](docs/benchmarks.md) for the methodology and [docs/benchmarks.md#results](docs/benchmarks.md#results) for the full results table, per-design latency, per-design coverage and accuracy, limitations, and caveats.

## Documentation

| page | contents |
|---|---|
| [docs/getting-started.md](docs/getting-started.md) | install, the built-in demo, reading the answers, and what to try next |
| [docs/how-it-works.md](docs/how-it-works.md) | request flow, shadow vs. serve, question lifecycle, novelty forwarding, learning queue, namespaces |
| [docs/diagrams.md](docs/diagrams.md) | further diagrams: request lifecycles, cost at scale, coverage by question, design race, ladder, question fit |
| [docs/graduation.md](docs/graduation.md) | out-of-fold CV, Wilson bounds, graduation modes, refits, audits, demotion, worked calculations |
| [docs/understudents/README.md](docs/understudents/README.md) | model design comparison table and selection criteria |
| [docs/understudents/lite.md](docs/understudents/lite.md) | input-embedding mean and max pooling, microsecond latency, topic and keyword signals |
| [docs/understudents/keywords.md](docs/understudents/keywords.md) | hashed character and word n-grams, no neural network |
| [docs/understudents/probe.md](docs/understudents/probe.md) | layer-8 token mean from the encoder, linear probe |
| [docs/understudents/deep.md](docs/understudents/deep.md) | per-token states, mean/max or learned attention pooling (default) |
| [docs/understudents/neighbors.md](docs/understudents/neighbors.md) | cosine nearest-neighbor vote over past lead answers |
| [docs/understudents/shape.md](docs/understudents/shape.md) | structural features: lengths, shares, markers, JSON types |
| [docs/understudents/blend.md](docs/understudents/blend.md) | n-grams, structural features, and input embeddings in one model |
| [docs/understudents/net.md](docs/understudents/net.md) | small neural network over encoder and structural features |
| [docs/understudents/checklist.md](docs/understudents/checklist.md) | greedily learned decision list of one-feature rules, abstains when none fires |
| [docs/understudents/memo.md](docs/understudents/memo.md) | exact and near-duplicate retrieval of past answers |
| [docs/understudents/rules.md](docs/understudents/rules.md) | LLM-generated regex rules validated on held-out examples |
| [docs/understudents/ladder.md](docs/understudents/ladder.md) | tiered evaluation ordered from cheapest to most expensive; the cheapest eligible tier answers |
| [docs/understudents/auto.md](docs/understudents/auto.md) | per-question candidate racing and lead-only fallback |
| [docs/leads/README.md](docs/leads/README.md) | per-lead setup pages: TypeSafe Jev, Fireworks Rune, Cloudflare Clef, and the planned OpenAI Decisions API adapter |
| [docs/security.md](docs/security.md) | data Understudy sees and writes to disk, listener address, key handling |
| [docs/install.md](docs/install.md) | install channels, checksum verification, container port and volume |
| [docs/api.md](docs/api.md) | request and response schema, error passthrough, modes, flags, status endpoints, capture log, limits |
| [docs/examples.md](docs/examples.md) | graduating a gate, lead-only fallback on broad questions, replay benchmarking, train ladder |
| [docs/benchmarks.md](docs/benchmarks.md) | benchmark method, metrics, agreement versus ground-truth accuracy, cost at scale, per-question results, limitations |
| [docs/production-pilot.md](docs/production-pilot.md) | shadow mode on time-ordered traffic, evaluation against independent labels, per-class errors, p99 latency, rollback thresholds, canary, monitoring |
| [SPEC.md](SPEC.md) | wire types, statistical formulas, file formats, CLI flags, snapshot format |
| [AGENTS.md](AGENTS.md) | repository conventions for coding agents |
| [CONTRIBUTING.md](CONTRIBUTING.md) | building, testing, and sending a pull request |
| [SECURITY.md](SECURITY.md) | reporting a vulnerability privately |
| [CHANGELOG.md](CHANGELOG.md) | changes in each release |
| [RELEASING.md](RELEASING.md) | versioning and the release steps |
| [TODO.md](TODO.md) | pending benchmarks, planned model designs, preview-release checklist, post-release work |
| [bench/](bench/) | `understudy-bench`, the Go harness for dataset synthesis, lead collection, replay, and reporting |

## License

Understudy is released under the MIT license (see [LICENSE](LICENSE)). `vendor/eg2cpu` is MIT OR Apache-2.0 (see its license files and `PATCHED.md`).
