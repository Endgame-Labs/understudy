# auto

**Race the candidates, then serve exactly one.** `auto` fits every candidate design on the same examples at every refit,
runs the standard graduation test on each, and picks the single best one to answer. It also notices questions that no
cheap design can learn and marks them lead-only.

## Pipeline

```mermaid
flowchart TD
    EX["shared example window"] --> FIT["fit every candidate with the same folds<br/>(default keywords, lite, probe, deep)"]
    FIT --> GRAD["standard graduation test on each candidate's OOF predictions"]
    GRAD --> VETO["--eval-labels: veto a graduated candidate less accurate<br/>than the lead on its labeled rows"]
    VETO --> ANY{"any candidate graduated and not vetoed?"}
    ANY -- "yes" --> BEST["highest cv_coverage"]
    BEST --> TIE["candidates within one standard error are tied:<br/>lower cost class wins, then list order<br/>(--prefer-fast EPS: within EPS of the best coverage,<br/>cheapest by modelled cost wins)"]
    TIE --> SERVE["serve ONE candidate"]
    ANY -- "no" --> GU{"600+ examples and none within 0.05<br/>of the target agreement?"}
    GU -- "yes" --> LO["lead_only: forward, compute no features,<br/>re-check every 1000 examples"]
    GU -- "no" --> LRN["keep learning"]
    SERVE --> REQ["request: only the serving candidate predicts"]
    REQ --> ELIG{"eligible?"}
    ELIG -- "yes" --> A["answer locally"]
    ELIG -- "no" --> F["forward"]
```

## Race

- **Candidates:** `--candidates`, default `keywords,lite,probe,deep`. Any of `rules` (first only), `keywords`, `lite`, `probe`,
  `deep`, `shape`, `blend`, `memo`. In `serve`, a race of model-free candidates only (`rules`, `keywords`, `shape`,
  `checklist`, `memo`) never loads or fetches the embedding model. `--layers`, `--attn-layer`, and `--readout` need a `deep`
  or `net` candidate; `serve` holds them for those tiers until the model loads, and refuses to start when no candidate
  reads them.
- **Serving candidate:** among the graduating ones, the highest `cv_coverage`. Candidates within **one standard error**
  of that coverage (`sqrt(c(1−c)/n)`, `n` = rows fitted) are tied, and the one with the lower *cost class* wins, then
  the earlier in the list (cheapest first). Cost is the candidate's measured encode time plus prediction time, compared by
  decade of microseconds so timing noise cannot flip a choice and a replay repeats.
- **`--prefer-fast`:** see [below](#prefer-fast).
- **Rules in the race:** the evaluation rows for `rules` are its held-out rows, so the tie band uses the smallest evaluation
  set among the graduated candidates.
- **Labeled evaluation set:** `--eval-labels FILE` (off by default); see [below](#labeled-evaluation-set).
- **Only the server answers and is audited.** Switching serving candidate (including to none) clears the audit windows
  involved. Each refit records the race (per candidate: `cv_agreement`, `cv_coverage`, `mode`, `why_not`, `cost_us`) in
  the snapshot, in `understudy status`, and in the replay summary (`candidates`, `serving`, `serving_history`, `lead_only`).

## Prefer fast

`--prefer-fast EPS` (default off, and then nothing above changes) trades a little coverage for latency. Among the candidates
that graduated, those whose `cv_coverage` is within EPS (absolute, for example `0.05`) of the best form a band, and the
cheapest one by **modelled** cost serves (then the earlier in the list). Every candidate in the band has met the agreement
and minority bars on its own out-of-fold predictions, so only coverage is traded, never the agreement bar. A design whose
coverage is further than EPS below the best is never chosen, however cheap.

```mermaid
flowchart LR
    G["graduated candidates"] --> B["best cv_coverage"]
    B --> BAND["band: coverage ≥ best − EPS"]
    BAND --> COST["modelled cost per item:<br/>fixed per design<br/>+ 50 µs × tokens × deepest encoder layer"]
    COST --> PICK["cheapest serves"]
```

The cost is **not measured**. It is a recorded model of the design, the deepest encoder layer it runs, and the mean token
count of recent examples, so a replay repeats and a timing glitch cannot flip a choice. The cheap designs cost a fixed
80 to 350 µs, `probe` about 200 µs plus 50 µs per token per layer over 8 layers, `deep` about 400 µs plus the same over 12
layers (see [SPEC.md](../../SPEC.md) for every constant). A race record's `cost_us` holds the modelled cost while the flag
is on.

Results (cold-start replay, Jev, `runs/pf-off-*` against `runs/pf-on-*`, `--prefer-fast 0.05`):

| dataset | `--prefer-fast` | serving (from item) | coverage | agreement (Wilson low) | answered p50 | answered p95 |
|---|---|---|---|---|---|---|
| politer_reply | off | keywords@100 | 80.0% | 94.2% (91.7) | 0.23 ms | 0.39 ms |
| politer_reply | 0.05 | keywords@100 | 80.0% | 94.2% (91.7) | 0.23 ms | 0.41 ms |
| output_kind | off | keywords@100 > deep@285 | 55.2% | 98.5% (96.5) | 39.8 ms | 267.6 ms |
| output_kind | 0.05 | keywords@100 > deep@285 | 55.2% | 98.5% (96.5) | 38.3 ms | 238.1 ms |
| tool_failed | off | deep@400 | 25.3% | 98.0% (94.4) | 70.0 ms | 255.7 ms |
| tool_failed | 0.05 | deep@400 | 25.3% | 98.0% (94.4) | 81.0 ms | 276.5 ms |
| output_kind | 0.12 | keywords@100 > deep@285 > keywords@579 | 54.8% | 98.5% (96.5) | 32.1 ms | 232.0 ms |
| tool_failed | 0.12 | `probe`@400 | 21.8% | 96.9% (92.4) | 52.2 ms | 197.6 ms |

At **0.05 the serving choice is identical on all three datasets**: the decisions, coverage, and agreement are the same, and
the latency differences in the rows (for example tool_failed 70 against 81 ms with the same deep serving) are run-to-run
timing noise, about 15% on this machine. The margin is too tight to matter here: the coverage gaps between the cheap and the
expensive designs are 0.108 on output_kind (keywords 0.663 against deep 0.770) and on tool_failed (`probe` 0.718 against deep 0.825),
just outside 0.05, and politer_reply is already served by keywords. A wider margin shows the mechanism: at 0.12, tool_failed serves `probe` (answered p50 52 against 70 ms, 3.5 points less
coverage, agreement 96.9% against 98.0%, Wilson low 92.4 against 94.4, both over the 0.90 bar) and output_kind ends on keywords
(which only happens at its last refit, item 579, so the run barely changes). Choose EPS from the coverage you can give up; the
agreement bars are met either way. The cold-start replay takes a refit cadence of 100 examples, so most of a run is spent
learning and a switch comes late.

## Labeled evaluation set

`--eval-labels FILE` gives `auto` independent labels, in the production pilot's label format
([Joining labels to the capture log](../production-pilot.md#joining-labels-to-the-capture-log)), one JSON line per labeled
state and question:

```json
{"state_sha": "d7a9dad6642eaeeb", "question": "urgent", "truth": "true"}
```

`question` is the question's name or its spec hash. `serve` knows a question only by its spec hash (the `spec_hash` in
`/status` and the capture log), so label files for `serve` use the spec hash. The file is read at startup and never saved.

At each refit, every graduated candidate is scored on the labeled examples in the training window. The score uses only
out-of-sample predictions: out-of-fold predictions at the mode and threshold the candidate graduated with, the certify part
for `--abstain calibrated`, and for `rules` the rows its LLM never saw. On those `m` rows the question would serve the
candidate's answer where it answers and the lead's answer elsewhere; that accuracy is compared with the lead's accuracy on
the same rows.

```mermaid
flowchart LR
    W["labeled rows in the window (m)"] --> S["served answer: the candidate's where it answers,<br/>else the lead's"]
    S --> D["change = (right where the lead is wrong − wrong where the lead is right) / m"]
    D --> Q{"m at least --eval-min-rows<br/>and change below −margin?"}
    Q -- "yes" --> V["vetoed: cannot serve"]
    Q -- "no" --> K["races as usual"]
```

- **Margin:** `--eval-margin` (default 0.01, 1 point of accuracy on the labeled rows). The out-of-fold estimate on the
  window's labeled rows understated the loss realized afterwards by 2 to 3 points in the benchmark replays, so the default
  is one point under the production pilot's 2-point rollback threshold.
- **Minimum rows:** `--eval-min-rows` (default 50). Below it nothing is vetoed and the race is the unlabeled one. At 50 rows
  one net loss is 2 points.
- **Point estimate:** the veto compares the measured change with the margin, without a confidence bound. A false veto
  costs coverage only (another candidate or the lead answers), while a missed veto costs accuracy; a bound that requires
  confidence of harm (z = 1, at a 2-point margin) vetoed none of the serving harmful candidates on 100 labeled rows of the
  benchmark sets
  ([A labeled evaluation set](../benchmarks.md#a-labeled-evaluation-set)).
- **All vetoed:** nothing serves, every request is forwarded, and the question keeps learning and refitting every 100 lead
  answers. A veto is not a lead-only verdict.
- **Reporting:** each race entry of a graduated candidate gains `labels` (`rows`, `answered`, `accuracy`, `lead_accuracy`,
  `change`, the rows each side got right alone, `vetoed`, and `why`). The question's `labels`, in `understudy status`, the
  replay summary, and the `/status` learners of `serve`, holds the file, margin, minimum rows, usable labels, labeled
  examples in the window, and vetoed candidates; without a file it is `{"supplied": false, "note": ...}`.
- **Snapshots:** the per-candidate scores are part of the fit reports a snapshot keeps; the labels and the veto are not
  saved. A restart without `--eval-labels` ignores the saved scores and races without a veto from its next refit.

A veto takes effect at a refit, so labels help only when they are in the window when the serving candidate is chosen. In
the benchmark replays, labels for the first 100 items cut the loss on the three harmful questions from 154 to 27 correct
answers over six runs (politer_reply serves `probe` at lead accuracy; payment_flip keeps a quarter to a third of the
traffic local instead of 70%), while labels for a random 15% of the items changed nothing on them: at item 100 the window
held about 15 labels, and the harmful candidate, once serving, kept most traffic local, so the next refit came late or
never.

## Lead-only verdict

After `--give-up-after` examples (default 600) with **no** candidate graduated and **none within 0.05** of `--target` in
`cv_agreement`, the question is `lead_only`. It forwards at once, computes no features (the states are kept and encoded at
the re-check), and refits only every 1,000 new examples, which can lift the verdict. This is how a broad question over a
huge state space ends up costing only the forwarding overhead. See
[examples](../examples.md#b-a-broad-question-stays-lead-only).

## Lazy features

A local prediction computes only the serving candidate's features, so a serving `keywords` never runs the encoder. A forwarded
item and an audited local item compute every candidate's features, since each becomes a training example for all of them.
So an `auto` question pays for all candidates while learning and only for the serving one afterwards. Examples made while
lead-only (or loaded from an old snapshot) sit out a refit until they are encoded.

## Strengths and weaknesses

- Good: when you do not know which design suits a question, or the answer changes over time. It avoids the ladder's
  error compounding by serving one design, and it gives up cheaply on questions that cannot be learned.
- Bad: the learning phase pays for every candidate, and it only ever serves one design, so a ladder's "easy ones by
  keywords, hard ones by deep" mix is not available.
- Bad: it picks by coverage among candidates that clear the agreement bar, and without `--eval-labels` it has no ground
  truth, so it does not avoid a design that costs accuracy. In the committed replays (target 0.90) it served the design the benchmark marks harmful on
  three questions with both leads: politer_reply `keywords` (80% coverage, 94.2% agreement, 28 more wrong answers of 600
  than the lead alone, where `probe` had 78% coverage and none), payment_flip `deep` (30 to 31 more), and
  retry_exception `probe` then `deep` (16 to 21 more). See
  [Agreement and accuracy](../benchmarks.md#agreement-and-accuracy).

### Harmful candidates

Without `--eval-labels`, `auto` does not exclude a candidate that loses accuracy against the ground truth. With it, `auto`
vetoes such a candidate once enough labeled examples are in its window ([Labeled evaluation set](#labeled-evaluation-set)).
Where accuracy matters, evaluate the question on labeled data before serving it (the replay recipe is in
[Limitations](../benchmarks.md#limitations); the recipe for live traffic is the [production pilot](../production-pilot.md)), then pin the design that keeps accuracy with
`--understudent NAME`, drop the harmful one from `--candidates`, or raise `--target` (at 0.97 every graduated design in
the committed replays stayed within 9 items of 600 of the lead's accuracy).

## Cost and latency

Learning: the sum of the candidates' feature costs per example. Serving: the serving candidate's alone. Lead-only: nothing
beyond forwarding (about 0.3 ms).

## Snapshot contents

One fit per candidate (`fits/<key>.<candidate>.safetensors`), the race record, `serving_idx`, the lead-only reason, and the
raw states kept while lead-only. Labels from `--eval-labels` are not saved.

## Worked example (illustrative numbers)

Question: "Does this passage mention a refund?" At the refit with `n = 300` examples the race shows: keywords not
graduated, lite `cv_coverage` 0.31, `probe` 0.53, deep 0.55.

- Best coverage is deep's 0.55. The standard error is `sqrt(0.55 × 0.45 / 300) = 0.029`, so candidates at or above
  0.521 are tied: `probe` (0.53) and deep. lite (0.31) is out.
- Cost class decides the tie. `probe` costs about 30 ms per item (`floor(log10(30,000 µs)) = 4`), deep about 100 ms
  (`floor(log10(100,000 µs)) = 5`), so `probe` wins.
- `serving` is `probe`. If a later refit gives deep 0.70 and `probe` 0.55, `probe` falls below the band
  (0.70 − 0.026 = 0.674), so serving switches to deep and both audit windows are cleared.
