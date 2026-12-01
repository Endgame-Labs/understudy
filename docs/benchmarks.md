# Benchmarks

How Understudy is measured, what the numbers mean, and where to find them. Every number here comes from the committed
replays in `runs/`, over the eleven synthetic datasets in [`data/`](../data/README.md).

- [Method](#method)
- [Metrics](#metrics)
- [Cost at scale](#cost-at-scale)
- [Results](#results)
- [Known limits](#limitations)
- [Reproducing](#reproducing)

## Method

**Replay.** `understudy-bench` records each dataset's lead answers once (`teach`), then replays the items through an understudent
**deterministically and offline**. Items are processed one at a time in stream order. For each one the understudent predicts
with its current fit. If it may answer (graduated, confident, not novel, not demoted) it answers, and with probability
`audit_rate` (seeded, seed 0) the lead's recorded answer is also used as an audit and as a new example. Otherwise the item is
forwarded: the caller gets the lead's recorded answer, the example is stored, and every understudent that *would* have
answered records an audit. A refit runs synchronously every 100 new examples, so a run repeats exactly.

**Cold start.** The understudent starts empty and learns from the stream itself, exactly as it would in front of live
traffic. That is the realistic number: coverage includes the time spent learning. A **warm start** (`--mode split`) seeds it with
the first N lead answers via `train` and judges the rest.

**Fixed-test ladder.** To ask whether more labeled data helps, `--train-ladder` trains on the first N items of a disjoint pool
and scores a *frozen* judge on the same held-out items at every rung. See [examples](examples.md#train-ladder).

**Question types.** The eleven datasets cover narrow gates and classifiers of different decision kinds (surface property, topic or
kind, graded tone, a needle in long text, a minimal pair, a pair comparison, relational match, binding and lookup, a conditional
rule, world knowledge, a compound judgment). The expected outcome differs by kind: some should take over, some should
correctly abstain. Each dataset's items are generated with the label known by construction, and the lead's recorded answers
are what the understudent learns from.

## Metrics

Reported per dataset and system in the **Usefulness** section of `<runs-dir>/<run>/REPORT.md` and `results.json` (`bench-runs/`
by default; the committed runs in `runs/` are written with `--runs-dir runs`).

| metric | definition |
|---|---|
| **coverage** | share of requests answered locally |
| **agreement** | on the answered share, how often the local answer equals the lead's |
| **Wilson low** | the 95% Wilson lower bound of that agreement, with `n` = the answered count. The number to trust: a high agreement over a handful of answers has a low bound |
| **accuracy** (`acc_system`) | over every request, local and forwarded, how often the answer the caller got equals the item's ground-truth label (`truth` in `items.jsonl`) |
| **lead-only accuracy** (`acc_lead`) | the same, had every request gone to the lead |
| **accuracy change** | the difference in correct answers out of 600 between the two: −28 means callers got 28 more wrong answers than from the lead alone, +3 means 3 fewer |
| **latency p50 / p99** | the understudent's own time (`understudent_us`) on the items it answered, and separately on the items it forwarded (its overhead in front of the lead) |
| **lead latency p50 / p99** | `latency_ms` of the lead's recorded answers |
| **$ saved per 1M calls** | coverage × lead cost per call × 1,000,000 (savings scale linearly with volume; see [Cost at scale](#cost-at-scale)) |

Where a verdict is needed, **takes over** means 2nd-half coverage of at least 50% with accuracy within 1 point of the lead, **harmful**
means graduated with accuracy more than 2 points below the lead, and **correctly abstains** means never graduated. The verdicts
use accuracy against the ground truth, not agreement. `acc_lead`, `acc_system`, and `verdict` are in each system's `metrics` in
`results.json` and in the "acc lead", "acc system", and "verdict" columns of `REPORT.md`.

**Lead cost per call** is `(state bytes / 3.4 + 600)` input tokens × **$0.042 per million uncached input tokens**, output free,
for both Jev and Rune (the rates live in one place, `report.LeadRates`; measured from the provider's billing for one and
list price for the other). The estimate is averaged over the stream's states. A lead without a measured rate shows no
dollars.

### Agreement and accuracy

Graduation, audits, and demotion measure agreement with the lead, because a deployment has no ground truth. Agreement is
a good proxy for accuracy only under conditions that the benchmark sets do not always meet. The accuracy change is

```
accuracy − lead-only accuracy = coverage × (local accuracy − lead accuracy on the same items)
```

When the lead is right on every item answered locally, every disagreement is a wrong answer, and the change is
`−coverage × (1 − agreement)`. A graduation target of 0.90 bounds agreement, not accuracy, so it admits up to about one local
answer in ten disagreeing; at 80% coverage that is up to 8 points of accuracy. Two committed examples:

| replay | coverage | agreement | disagreements | lead-only accuracy | accuracy | change |
|---|---:|---:|---:|---:|---:|---:|
| politer_reply, `keywords` (`auto`), both leads | 80.0% (480) | 94.2% | 28 | 99.8% (599) | 95.2% (571) | −28 |
| payment_flip, `deep` (`auto`), Rune | 69.7% (418) | 92.3% | 32 | 99.7% (598) | 94.7% (568) | −30 |

Agreement is a poor proxy for accuracy when:

- **the lead is close to the ground truth** on the question (payment_flip, politer_reply, and retry_exception: 99.7% to
  100%). Each disagreement is then an error: with `auto` on those three questions, 5.2% to 8.5% disagreement at 51% to 80%
  coverage became a 2.7 to 5.2 point accuracy loss (16 to 31 items of 600).
- **coverage is high.** The loss scales with coverage, so the design with the most coverage can also be the one with the
  most extra errors (politer_reply: `keywords` at 80.0% coverage, −28; `probe` at 78.2%, 0 on Jev).
- **the lead is wrong where the understudent is right.** On tool_failed the lead is 92.3% (Rune) to 94.5% (Jev) accurate,
  some disagreements are corrections, and accuracy rises by 2 to 3 items. Agreement then understates accuracy.

A stricter target narrows the gap: at `--target 0.97` (Rune, an earlier code revision) every graduated design stayed within
9 items of lead-only accuracy
([A stricter target](#a-stricter-target)). A labeled evaluation set lets `auto` veto the designs that lose accuracy where
labels exist ([A labeled evaluation set](#a-labeled-evaluation-set)).

## Cost at scale

Every call answered locally is a lead call you never pay for. Savings grow linearly with call volume, and the understudent's
own cost is CPU time, which costs far less than per-token lead calls. A data pipeline that makes millions to billions of
lead calls saves real money; latency and availability are co-equal wins on top.

A call whose state is 3,000 bytes is about `3,000 / 3.4 + 600 = 1,482` input tokens (the per-call model above). **Net local
share** is coverage minus the audits (by default one local answer in ten also goes to the lead), so 80% coverage is about
72% net. Output tokens, which larger models charge for, would only raise these numbers.

Lead dollars saved:

| lead input price per million tokens | net local share | 1M calls | 100M calls | 1B calls |
|---|---:|---:|---:|---:|
| $0.042 (measured Jev / Rune rate) | 25% | $16 | $1,556 | $15,565 |
| $0.042 (measured Jev / Rune rate) | 50% | $31 | $3,113 | $31,129 |
| $0.042 (measured Jev / Rune rate) | 75% | $47 | $4,669 | $46,694 |
| $0.20 (typical small hosted model) | 25% | $74 | $7,412 | $74,118 |
| $0.20 (typical small hosted model) | 50% | $148 | $14,824 | $148,235 |
| $0.20 (typical small hosted model) | 75% | $222 | $22,235 | $222,353 |
| $1.00 (typical mid-size model) | 25% | $371 | $37,059 | $370,588 |
| $1.00 (typical mid-size model) | 50% | $741 | $74,118 | $741,176 |
| $1.00 (typical mid-size model) | 75% | $1,112 | $111,176 | $1,111,765 |
| $3.00 (typical large model) | 25% | $1,112 | $111,176 | $1,111,765 |
| $3.00 (typical large model) | 50% | $2,224 | $222,353 | $2,223,529 |
| $3.00 (typical large model) | 75% | $3,335 | $333,529 | $3,335,294 |

CPU cost of the same work, charged on **every** call (the understudent computes features for each call it sees, answered or
forwarded), at an assumed $0.04 per vCPU-hour:

| design | CPU time per call | 1M calls | 100M calls | 1B calls |
|---|---:|---:|---:|---:|
| cheap designs (`keywords`, `shape`, `checklist`, `lite`) | ~0.2 ms | $0.002 | $0.22 | $2.22 |
| encoder designs (`probe`, `deep`, `net`) | ~75 ms | $0.83 | $83 | $833 |

At the measured rate and 50% net, a billion calls save about $31,000 for about $2 of CPU with a cheap design (or about $830
with an encoder design). At larger-model rates the same billion calls save from about $150,000 to over $2 million.

Latency and availability matter as much:

| | per call |
|---|---|
| a lead call | hundreds of milliseconds to seconds (queueing, network, a model) |
| a local answer from `keywords` or `shape` | well under a millisecond |
| a local answer from `probe` or `deep` | tens of milliseconds (`deep` 66 to 89 ms at p50) |
| a cheap design's own time on a call it forwards | 0.06 to 0.23 ms at p50 (see [Latency](#latency)) |

A graduated question keeps answering when the lead is slow, rate-limited, or down (only its audits wait). The tables below
report coverage, agreement, latency, and dollars side by side.

## Results

Replay benchmark, October and November 2026: the 11 synthetic questions in `data/`, each with **both leads** (Jev and Rune),
10 designs racing, cold start, graduation target 0.90 (`runs/narrow-v1-jev`, `runs/narrow-v1-rune`; `runs/latencyd-jev` for
clean latency, `runs/pf-*-data-jev` for the `auto` speed preference). Earlier revisions of the same sets are `runs/v0` (Rune,
including warm starts) and `runs/v1-target97` (Rune, target 0.97). Runs are committed text-free.

**Coverage** is the share of calls answered locally over the whole cold-start stream (learning included). **Agreement** is
agreement with the lead on that answered share. **Accuracy** is against the ground-truth labels over all 600 calls, local
answers and forwarded lead answers together; **lead-only** is the lead's own accuracy on the same 600 items. The change in
parentheses is the difference in correct answers out of 600 (−28: callers got 28 more wrong answers than from the lead
alone). The verdict is the bench's ([Metrics](#metrics)).

The first table is `auto` with its default candidates (`keywords`, `lite`, `probe`, `deep`), the design an operator gets
without choosing one:

| question | type | Jev: coverage @ agreement | Jev: accuracy vs lead-only (change) | Rune: coverage @ agreement | Rune: accuracy vs lead-only (change) | `auto` served | verdict (Jev / Rune) |
|---|---|---:|---:|---:|---:|---|---|
| politer_reply | pairwise preference | **80%** @ 94.2% | 95.2% vs 99.8% (−28) | **80%** @ 94.2% | 95.2% vs 99.8% (−28) | keywords | harmful / harmful |
| payment_flip | yes/no gate | **69%** @ 91.5% | 94.5% vs 99.7% (−31) | **70%** @ 92.3% | 94.7% vs 99.7% (−30) | deep | harmful / harmful |
| output_kind | classify tool output | **55%** @ 98.5% | 95.5% vs 96.3% (−5) | **64%** @ 97.9% | 95.5% vs 95.8% (−2) | keywords, then deep | takes over / takes over |
| retry_exception | conditional yes/no gate | **53%** @ 93.4% | 96.5% vs 100.0% (−21) | **51%** @ 94.8% | 97.3% vs 100.0% (−16) | probe, then deep | harmful / harmful |
| tool_failed | error detection (yes/no) | **25%** @ 98.0% | 95.0% vs 94.5% (+3) | **39%** @ 97.4% | 92.7% vs 92.3% (+2) | deep (Jev), probe (Rune) | takes over / takes over |
| passage_answers | relevance (yes/no) | **14%** @ 97.7% | 93.5% vs 93.8% (−2) | **16%** @ 94.7% | 93.2% vs 93.7% (−3) | deep | partial / partial |
| incident_severity | triage (score) | **11%** @ 91.2% | 67.7% vs 68.2% (−3) | 0% | 67.2% (0) | deep (Jev), none (Rune) | partial / correctly abstains |
| capital_city | lookup (yes/no) | 0% | 98.3% (0) | 0% | 99.2% (0) | none | correctly abstains |
| code_lookup | lookup (choice) | 0% | 100.0% (0) | 0% | 99.5% (0) | none | correctly abstains |
| customer_frustration | sentiment (score) | 0% | 69.2% (0) | 0% | 65.5% (0) | none | correctly abstains |
| secret_needle | needle detection | 0% | 99.7% (0) | 0% | 99.7% (0) | none | correctly abstains |

`auto` is harmful on three of the seven questions where something graduated, with both leads: it serves the candidate
with the most out-of-fold coverage at the agreement bar, and on payment_flip, politer_reply, and retry_exception that
candidate's 5% to 9% disagreement with a near-perfect lead is lost accuracy ([Agreement and accuracy](#agreement-and-accuracy)).
Without labels `auto` has no ground truth and does not avoid these designs ([Limitations](#limitations)); with the first
100 items labeled (`--eval-labels`) it loses 27 items over the six harmful runs instead of 154, at lower coverage on
payment_flip ([A labeled evaluation set](#a-labeled-evaluation-set)).

The second table is the design with the most coverage whose accuracy stayed within 1 point (6 items) of lead-only. It is
chosen with the ground-truth labels, which a deployment does not have; it shows what a design picked on labeled data
achieves, not what `auto` picks:

| question | Jev: design, coverage @ agreement (change) | Rune: design, coverage @ agreement (change) | design latency (p50, CPU) |
|---|---|---|---|
| politer_reply | probe, **78%** @ 99.6% (0) | probe, **78%** @ 99.8% (−1) | tens of ms |
| payment_flip | keywords, **26%** @ 99.4% (−1) | lite, **25%** @ 100.0% (0) | ~0.1-0.2 ms |
| output_kind | deep, **58%** @ 97.7% (0) | deep (`auto`), **64%** @ 97.9% (−2) | ~65-90 ms |
| retry_exception | keywords, **27%** @ 98.1% (−3) | keywords, **27%** @ 98.8% (−2) | ~0.1-0.2 ms |
| tool_failed | deep (`auto`), **25%** @ 98.0% (+3) | probe (`auto`), **39%** @ 97.4% (+2) | tens of ms |
| passage_answers | deep (`auto`), **14%** @ 97.7% (−2) | deep (`auto`), **16%** @ 94.7% (−3) | ~65-90 ms |
| incident_severity | deep (`auto`), **11%** @ 91.2% (−3) | none | ~65-90 ms |
| capital_city, code_lookup, customer_frustration, secret_needle | none (lead-only) | none (lead-only) | n/a |

On the three questions where `auto` is harmful, the accuracy-preserving design keeps most of the coverage on politer_reply
(78% against 80%), about half on retry_exception (27% against 51% to 53%), and over a third on payment_flip (25% to 26%
against 69% to 70%).

Lead-only questions are harmless: nothing graduated, so every call was forwarded. The mean time `auto` spent per call on the
four lead-only sets, learning included, was 0.07 ms (capital_city), 0.26 ms (code_lookup), 0.50 ms (customer_frustration), and
2.9 ms (secret_needle, whose long logs are the costliest to featurize).

### Every design, Jev as the lead

Coverage @ realized agreement per design (0% means it never graduated):

| dataset | keywords | lite | probe | deep | neighbors | shape | blend | memo | auto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| capital_city | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| code_lookup | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| customer_frustration | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| incident_severity | 3% @ 100.0% | 0% | 0% | 11% @ 91.2% | 0% | 0% | 0% | 0% | 11% @ 91.2% |
| output_kind | 52% @ 98.1% | 51% @ 97.7% | 54% @ 96.9% | 58% @ 97.7% | 24% @ 98.6% | 0% | 55% @ 97.6% | 0% | 55% @ 98.5% |
| passage_answers | 0% | 0% | 0% | 14% @ 97.7% | 0% | 0% | 0% | 0% | 14% @ 97.7% |
| payment_flip | 26% @ 99.4% | 23% @ 100.0% | 50% @ 89.6% | 69% @ 91.5% | 0% | 0% | 18% @ 100.0% | 0% | 69% @ 91.5% |
| politer_reply | 80% @ 94.2% | 73% @ 97.5% | 78% @ 99.6% | 78% @ 98.7% | 64% @ 95.8% | 58% @ 88.9% | 76% @ 96.3% | 0% | 80% @ 94.2% |
| retry_exception | 27% @ 98.1% | 12% @ 94.5% | 53% @ 93.4% | 51% @ 97.0% | 0% | 0% | 16% @ 95.7% | 0% | 53% @ 93.4% |
| secret_needle | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| tool_failed | 12% @ 98.6% | 0% | 22% @ 96.9% | 25% @ 98.0% | 0% | 0% | 0% | 0% | 25% @ 98.0% |

### Every design, Rune as the lead

| dataset | keywords | lite | probe | deep | neighbors | shape | blend | memo | auto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| capital_city | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| code_lookup | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| customer_frustration | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| incident_severity | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| output_kind | 51% @ 98.0% | 52% @ 95.2% | 57% @ 98.0% | 64% @ 97.9% | 44% @ 97.7% | 0% | 51% @ 98.7% | 0% | 64% @ 97.9% |
| passage_answers | 0% | 0% | 0% | 16% @ 94.7% | 0% | 0% | 0% | 0% | 16% @ 94.7% |
| payment_flip | 14% @ 98.8% | 25% @ 100.0% | 47% @ 89.4% | 70% @ 92.3% | 0% | 0% | 20% @ 100.0% | 0% | 70% @ 92.3% |
| politer_reply | 80% @ 94.2% | 73% @ 97.3% | 78% @ 99.8% | 78% @ 98.3% | 64% @ 95.8% | 58% @ 90.3% | 76% @ 96.3% | 0% | 80% @ 94.2% |
| retry_exception | 27% @ 98.8% | 13% @ 94.7% | 51% @ 94.4% | 52% @ 97.1% | 0% | 0% | 15% @ 95.6% | 0% | 51% @ 94.8% |
| secret_needle | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| tool_failed | 32% @ 98.5% | 0% | 39% @ 97.4% | 28% @ 97.6% | 0% | 0% | 0% | 0% | 39% @ 97.4% |

Both leads agree within a few points on every question where something graduates: the cheap-versus-encoder ordering is the
same, and the questions that stay lead-only are the same ones (except incident_severity, where Rune's answers were noisier and
nothing cleared the bar).

### Accuracy change per design

Correct answers against the ground truth, minus the lead's alone, out of 600 (– means the design never graduated; the four
questions where nothing graduated are left out):

| lead | dataset | keywords | lite | probe | deep | neighbors | shape | blend | memo | auto |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Jev | incident_severity | 0 | – | – | −3 | – | – | – | – | −3 |
| Jev | output_kind | −6 | −7 | −10 | 0 | −2 | – | −8 | – | −5 |
| Jev | passage_answers | – | – | – | −2 | – | – | – | – | −2 |
| Jev | payment_flip | −1 | 0 | −27 | −31 | – | – | 0 | – | −31 |
| Jev | politer_reply | −28 | −11 | 0 | −6 | −16 | −39 | −17 | – | −28 |
| Jev | retry_exception | −3 | −4 | −21 | −9 | – | – | −4 | – | −21 |
| Jev | tool_failed | +1 | – | +2 | +3 | – | – | – | – | +3 |
| Rune | output_kind | +1 | −5 | −5 | −2 | −6 | – | +2 | – | −2 |
| Rune | passage_answers | – | – | – | −3 | – | – | – | – | −3 |
| Rune | payment_flip | −1 | 0 | −28 | −30 | – | – | 0 | – | −30 |
| Rune | politer_reply | −28 | −12 | −1 | −8 | −16 | −34 | −17 | – | −28 |
| Rune | retry_exception | −2 | −4 | −17 | −9 | – | – | −4 | – | −16 |
| Rune | tool_failed | +3 | – | +2 | +2 | – | – | – | – | +2 |

The largest losses are on the questions where the lead is 99.7% to 100% accurate (payment_flip, politer_reply, and
retry_exception) and the design graduated with 89% to 95% agreement. The gains are on tool_failed, where the lead is the
least accurate of the graduating yes/no questions.

### A stricter target

With `--target 0.97` (`runs/v1-target97`, Rune, an earlier code revision), coverage drops where the margin was thin, and every
graduated design realized at least 95.4% agreement:

| dataset | keywords | lite | probe | deep | neighbors | ladder |
|---|---:|---:|---:|---:|---:|---:|
| capital_city | 0% | 0% | 0% | 0% | 0% | 0% |
| code_lookup | 0% | 0% | 0% | 0% | 0% | 0% |
| customer_frustration | 0% | 0% | 0% | 0% | 0% | 0% |
| incident_severity | 0% | 0% | 0% | 0% | 0% | 0% |
| output_kind | 20% @ 98.3% | 22% @ 98.5% | 22% @ 100.0% | 27% @ 98.8% | 10% @ 100.0% | 29% @ 97.7% |
| passage_answers | 0% | 0% | 0% | 0% | 0% | 0% |
| payment_flip | 0% | 0% | 21% @ 98.4% | 34% @ 100.0% | 0% | 34% @ 100.0% |
| politer_reply | 29% @ 100.0% | 45% @ 100.0% | 64% @ 100.0% | 64% @ 100.0% | 44% @ 99.6% | 64% @ 100.0% |
| retry_exception | 16% @ 99.0% | 0% | 33% @ 95.4% | 26% @ 98.1% | 0% | 27% @ 98.1% |
| secret_needle | 0% | 0% | 0% | 0% | 0% | 0% |
| tool_failed | 32% @ 98.5% | 0% | 39% @ 97.4% | 0% | 0% | 32% @ 98.5% |

The `ladder` column is the default tiers answering cheapest first. A stricter target costs coverage on the questions that
barely cleared 0.90 (payment_flip and politer_reply for `keywords`, the whole of passage_answers) and little on the clean
ones (tool_failed `keywords` is unchanged at 32%). Against the ground truth (`acc_system` against `acc_lead` in the same
run), every graduated design at 0.97 stayed within 9 items of 600 of lead-only accuracy (the worst is retry_exception `probe`,
−9), and the `ladder` within 3 on every question, against losses of up to 31 items at 0.90.

### A labeled evaluation set

`auto --eval-labels FILE` vetoes a candidate whose out-of-fold accuracy on the labeled examples of its window is below the
lead's by more than `--eval-margin` (default 0.01), once it has `--eval-min-rows` (default 50) of them
([auto](understudents/auto.md#labeled-evaluation-set)). The replays below use the committed sets and recorded lead answers,
`auto` with the default candidates, and label files built from part of each set's ground truth (scratch runs, not committed):

- **first 100:** the first 100 items of the stream, as a pilot that labels its early traffic.
- **random 15%:** 90 items drawn at random from the whole stream (seed 53).

Coverage, and in parentheses the change in correct answers out of 600 against lead-only (`acc_system` against `acc_lead`).
"No labels" reproduces the committed `auto` runs (`runs/narrow-v1-jev`, `runs/narrow-v1-rune`) decision for decision:

| question | lead | lead accuracy | no labels | first 100, margin 0.01 (default) | first 100, margin 0.02 | random 15%, margin 0.01 | serving with first 100, margin 0.01 |
|---|---|---:|---:|---:|---:|---:|---|
| politer_reply | Jev | 99.8% | 80.0% (−28) | 78.2% (0) | 78.2% (0) | 80.0% (−28) | probe from item 100 |
| politer_reply | Rune | 99.8% | 80.0% (−28) | 78.2% (−1) | 78.2% (−1) | 80.0% (−28) | probe from item 100 |
| payment_flip | Jev | 99.7% | 68.8% (−31) | 33.0% (−7) | 65.2% (−33) | 68.8% (−31) | none, lite from 300, deep from 442 |
| payment_flip | Rune | 99.7% | 69.7% (−30) | 24.8% (0) | 64.8% (−32) | 69.7% (−30) | none, lite from 300 |
| retry_exception | Jev | 100.0% | 53.2% (−21) | 50.8% (−9) | 50.8% (−9) | 53.2% (−21) | deep from 200 |
| retry_exception | Rune | 100.0% | 51.3% (−16) | 49.0% (−10) | 51.3% (−16) | 51.3% (−16) | deep from 200, probe from 496 |
| output_kind | Jev | 96.3% | 55.2% (−5) | 55.2% (−5) | 55.2% (−5) | 55.2% (−5) | keywords, deep from 285 |
| output_kind | Rune | 95.8% | 63.7% (−2) | 54.0% (−4) | 63.7% (−2) | 63.7% (−2) | lite, keywords from 318, deep from 562 |
| tool_failed | Jev | 94.5% | 25.3% (+3) | 25.3% (+3) | 25.3% (+3) | 21.8% (+2) | deep from 400 |
| tool_failed | Rune | 92.3% | 39.2% (+2) | 39.2% (+2) | 39.2% (+2) | 39.2% (+2) | probe from 300 |
| passage_answers | Jev | 93.8% | 14.5% (−2) | 11.0% (−2) | 11.0% (−2) | 0.0% (0) | deep from 400, none from 563 |
| passage_answers | Rune | 93.7% | 15.7% (−3) | 0.0% (0) | 15.7% (−3) | 14.2% (−4) | none |
| incident_severity | Jev | 68.2% | 11.3% (−3) | 11.3% (−3) | 11.3% (−3) | 6.0% (−3) | deep from 400 |
| incident_severity | Rune | 67.2% | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | none |

With the first 100 items labeled and the default margin, the three questions where `auto` is harmful lose 27 correct answers
in total over the six runs instead of 154: politer_reply keeps its coverage (78.2% against 80.0%) at lead accuracy,
retry_exception loses 9 to 10 items instead of 16 to 21 at 2 to 3 points less coverage, and payment_flip loses 0 to 7 items
instead of 30 to 31 at a third of the coverage or less (25% to 33% against 69% to 70%): the encoder designs are vetoed,
nothing serves until `lite` graduates at item 300, and with Jev `deep` passes the veto again at item 442 and loses 7 items. On the four other questions the change is −9 items in total against −10: output_kind with
Rune loses 2 more items at 9.7 points less coverage (its `deep` was vetoed at item 100 on 2 net losses, then served again
from item 562), and passage_answers loses coverage (Jev 14.5% to 11.0%, Rune all of it) at equal or better accuracy (−2 to
−2, −3 to 0).

The veto works only where the labels are in the window when the serving candidate is chosen:

- **Random 15% changes nothing on the harmful questions.** At the first refit (item 100) the window holds about 15 labeled
  examples, under the 50 a veto needs, and the harmful candidate starts serving. A serving candidate keeps 70% to 80% of
  the traffic local, so the next refit, which needs 100 new lead answers, comes 300 or more items later, or not at all in a
  600-item stream. The vetoes it does make come late, on passage_answers, tool_failed, and incident_severity, and change 0
  to 2 items each.
- **The estimate is optimistic.** On the first 100 items the harmful serving candidates lose 2 to 3 labeled rows out of fold
  (−2 to −3 points), and then lose about 4 to 6 points on the items they serve (payment_flip `deep`: −3 points out of fold,
  −6.2 points on the next 500 items). At margin 0.02 a loss of exactly 2 rows is not vetoed, which keeps payment_flip's
  `probe` and Rune's retry_exception `probe`; on payment_flip the veto of `deep` then serves `probe`, which is as harmful
  (−32 to −33 items against −30 to −31). The default margin of 0.01 is one point under the production pilot's 2-point
  rollback threshold for this reason. It was chosen on these replays, so it is fitted to them.
- **A confidence bound vetoes less.** Requiring the upper end of a one-sided interval on the change (z = 1) to be below the
  margin needs 3 net losses in 100 rows at margin 0.01 and 4 at 0.02. At margin 0.02 it vetoed none of the serving
  harmful candidates (every result equal to "no labels"). `--eval-labels` uses the point estimate: a false veto costs
  coverage, and the lead answers in its place.

### Latency

Idle machine, no encode cache, Jev answers (`runs/latencyd-jev`, ranges over politer_reply and output_kind):

| design | answers locally, p50 / p99 | its own time on a forwarded call, p50 / p99 |
|---|---|---|
| shape | 0.07 / 0.15 ms (politer_reply only) | 0.06-0.07 / 0.22-0.25 ms |
| keywords | 0.10-0.21 / 0.5-4.8 ms | 0.07-0.15 / 0.4-0.5 ms |
| checklist | 0.15-0.24 / 0.6-0.7 ms | 0.10-0.19 / 0.5-0.6 ms |
| lite | 0.19-0.22 / 0.5-1.6 ms | 0.20-0.23 / 0.5-4.3 ms |
| deep | 66-89 / 172-476 ms | 60-72 / 126-534 ms |
| `auto` (default candidates) | 0.23 / 0.6 ms on politer_reply (keywords), 44 / 537 ms on output_kind (a `deep` candidate) | 75-88 / 174-714 ms |
| **lead** (Jev, measured) | **78-82 / 152-204 ms** | n/a |

The cheap designs answer in about a tenth of a millisecond. `deep` runs a transformer per request on CPU and costs about as
much time as the lead itself; worse, an `auto` race that includes an encoder candidate spends that time on every forwarded call,
because each forwarded item becomes a training example for every candidate. Two consequences: prefer a cheap design when its
coverage is close (`auto --prefer-fast`, below), and use `--mode race` (send to the lead immediately, answer locally if
eligible) when an encoder design serves.

### Preferring the cheaper design

`auto --prefer-fast EPS` lets a cheaper candidate serve when its coverage is within EPS of the best
([auto](understudents/auto.md)). On these three questions at 0.05 the serving choice is unchanged and the latency
differences are run-to-run noise; at 0.12 tool_failed serves `probe` (answered p50 52 ms against 70 ms, 21.8% coverage
against 25.3%, agreement 96.9% against 98.0%). The numbers are in the [auto](understudents/auto.md) page
(`runs/pf-off-data-jev`, `runs/pf-on-data-jev`, `runs/pf12-data-jev`).

### Dollars

Coverage turns straight into lead calls not made. At the measured lead rate (about $0.00006 for a 3,000-byte call), 80%
coverage (about 72% net of audits) saves about **$45 per million calls, $4,500 per 100 million, and $45,000 per billion**,
for about $2 of CPU with the cheap designs (about $830 with the encoder designs). At larger-model prices multiply by 5 to 70. See
[Cost at scale](#cost-at-scale).

### Scope

| helps | does not help |
|---|---|
| **Narrow classification and judging with a visible signal**: classifying tool output (55-64% of calls at 98% agreement, within 5 items of lead-only accuracy), error detection (25-39%, slightly above lead-only accuracy), pairwise preference (78% with `probe` at lead-only accuracy; 80% with `keywords` in 0.2 ms, 4.7 points below it), yes/no gates (25-27% at lead-only accuracy with a cheap design; up to 70% at a 5-point loss) | **Broad single-question decisions over huge state spaces** stay lead-only: every state makes a new question, nothing ever graduates. They cost only the forwarding overhead |
| Questions asked thousands of times about similar-looking states | **Decisions that compare two changing texts** (a fresh query against a fresh passage: search relevance, reranking): passage_answers reaches only 14-16%. These are lead-only for these small models |
| Both leads alike: the results agree within a few points | **Skewed questions** (the lead gives one answer ~99% of the time): Understudy refuses to certify the rare answer, which is the one that matters |
| | **Lookups, graded sentiment, and needles in long text** (capital_city, code_lookup, customer_frustration, secret_needle): nothing graduates, correctly |
| | **Small streams** (under ~100 labeled calls) and **fuzzy questions** where no design beats the majority class |

## Limitations

- **Synthetic data only.** Every dataset here was generated with the label known by construction, 600 items each. The numbers
  show which kinds of question a design can learn, not what your traffic will do; run `understudy serve --mode shadow` first
  and read the capture log.
- **Two leads.** Only Jev and Rune were benchmarked as leads. Another lead's answers may be easier or harder to learn.
- **Cold start.** Coverage includes the time spent learning, so it grows with stream length; a 600-item stream understates a
  long-running one (the second-half coverage in the run reports is typically 15 to 25 points higher).
- **Agreement is not accuracy.** Graduation and demotion measure agreement with the lead. On questions where the lead is
  close to the ground truth, a design that clears a 0.90 agreement target can lose 3 to 5 points of accuracy against calling
  the lead every time ([Agreement and accuracy](#agreement-and-accuracy)). Only labeled data shows this; a deployment without
  labels sees agreement alone.
- **Without labels, `auto` does not avoid designs the replay marks harmful.** It chooses by out-of-fold coverage at the
  agreement bar and has no ground truth, so on payment_flip, politer_reply, and retry_exception it serves the harmful design
  with both leads (−16 to −31 items of 600), where a design picked on labeled data keeps lead-only accuracy at lower
  coverage. `--eval-labels` reduces the loss only when enough labeled examples (50 by default) are in the window at the
  refit that chooses the serving design: labels for the first 100 items cut it from 154 to 27 items over the six runs,
  labels for a random 15% of the items changed nothing ([A labeled evaluation set](#a-labeled-evaluation-set)). Before serving
  a question where accuracy matters, evaluate it on labeled data: put a labeled sample in the `data/` format (`items.jsonl`
  with `truth`, kept out of git under `data-private/` if it is private), record the lead's answers with
  `understudy-bench teach`, replay with `understudy-bench run --data-dir DIR`, and compare `acc_system` with `acc_lead` per
  design. Then pin the design that keeps accuracy (`--understudent NAME`, or `auto --candidates` without the harmful one), or
  raise `--target`. The [production pilot](production-pilot.md) gives the full recipe for live traffic: shadow mode,
  independent labels, per-class errors, p99 latency, and rollback thresholds.
- **Realized agreement can dip under the target.** A few designs graduated and then realized agreement just under 0.90 on the
  rest of the stream: Jev payment_flip `probe` 89.6%, and politer_reply `shape` 88.9% (2 demotions). A pointwise certificate
  re-tested at every refit is optimistic. Audits and demotion are the backstop, and `--graduation paced` (or `sequential`) removes the effect
  at some cost in coverage ([graduation](graduation.md)).
- **Encoder designs cost real time.** `deep` and `probe` take tens of milliseconds on CPU, close to a lead call; use `--mode
  race` when one serves, or let `auto --prefer-fast` choose the cheaper design.
- **Rare classes.** A rare answer is certified only with a minority-class agreement bar, so a heavily skewed question usually
  stays lead-only.
- **Platforms.** Unix only. SIMD is runtime-dispatched on x86_64 and aarch64.
- **Studies not reported here.** Broader single-question decisions over huge state spaces, best-of-N response judging, and
  other fuzzy or skewed real-world gates were also tried and stayed lead-only; the datasets are not part of this repo, so no
  numbers are reported.

## Reproducing

```bash
cargo build --release
(cd bench && go build -o ../target/understudy-bench .)

target/understudy-bench run --run mybench --lead jev --systems understudent:keywords,understudent:deep,understudent:auto
target/understudy-bench report --run mybench          # runs/mybench/REPORT.md, results.json
```

`--data-dir DIR` points at another dataset directory (the default is `data/`). A run over datasets whose text must not be
committed deletes its text artifacts after the replay and verifies that nothing left carries state text, so committed `runs/`
stay text-free. Keep `cargo test --release` and `(cd bench && go vet ./... && go test ./...)` green.
