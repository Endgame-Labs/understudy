# Production pilot

A recipe for showing that local answers are safe on one route's traffic before turning them on, and for watching them
afterwards. Graduation and demotion test agreement with the lead, never accuracy against a ground truth
([Guarantees](graduation.md#guarantees), [Agreement and accuracy](benchmarks.md#agreement-and-accuracy)). The pilot adds
what they do not cover: independent labels, per-class error rates, latency percentiles, and a rollback rule written down
before any caller receives a local answer.

1. [Shadow mode](#shadow-mode) on representative traffic, read in time order.
2. [Evaluation set](#evaluation-set) with independent labels, joined to the capture log.
3. [Latency](#latency) of local and lead answers from the capture log.
4. [Thresholds and graduation policy](#thresholds-and-graduation-policy), fixed before enabling local answers.
5. [Enabling local answers](#enabling-local-answers) behind a listener key, as a canary, with a tested rollback.
6. [Monitoring](#monitoring) of `/status`, audits, and demotions.

The [checklist](#checklist) at the end repeats the steps. Compatibility testing of the proxy itself (error passthrough,
several questions per request, unknown fields) is in [how it works](how-it-works.md#before-pointing-a-caller-at-it).

```mermaid
flowchart LR
    S["shadow mode<br/>capture log"] --> E["evaluation set<br/>independent labels"]
    E --> T["thresholds and policy<br/>written down"]
    T -- "fails" --> S2["new shadow run<br/>new flags, new snapshot dir"]
    S2 --> E
    T -- "passes" --> C["canary<br/>serve or race, small share"]
    C -- "rule broken" --> R["rollback<br/>shadow or forward"]
    C -- "holds" --> F["full rollout"]
    F --> M["monitoring<br/>status, audits, spot labels"]
    M -- "rule broken" --> R
```

## Shadow mode

`--mode shadow` forwards every request to the lead, learns from the lead's answers, and logs the answer the understudent
would have given. Callers receive the lead's bytes. The measured overhead against a direct call is 0.27 to 0.48 ms at p50
and 1.4 to 2.1 ms at p99 ([SPEC.md](../SPEC.md)), and shadow mode adds no lead calls.

### Learning flags

Choose the learning flags before the shadow run starts. The snapshot records them, and a later start with a different
`--understudent`, `--tiers`, `--target`, `--minority`, `--graduation`, `--abstain`, `--prefer-fast`, `--min-examples`,
`--seed`, `--readout`, `--layers`, `--attn-layer`, or `--no-chunk` refuses that snapshot: the namespace shows an `error`
such as `--target differs from the snapshot's 0.9` in `/status`, every capture line of that model says
`"learning": "namespace unavailable: ..."`, and every request is forwarded. `--audit-rate` is not checked: a new value
replaces the snapshot's at any restart. [Thresholds and graduation policy](#thresholds-and-graduation-policy) explains how
to pick the flags; a change after the shadow run means a new run in a new snapshot directory.

### Running it

Run it as its own user, in a private working directory, with a listener key and a key of its own for the lead
([security](security.md#recommended-setup)):

```bash
install -d -m 700 /srv/understudy-pilot && cd /srv/understudy-pilot
# UNDERSTUDY_KEY (the listener key) and LEAD_API_KEY (the lead's key) come from your secret store
understudy serve --mode shadow \
  --lead-url https://your-lead.example.com/v1/systemone --route-key-env lead=LEAD_API_KEY \
  --require-key-env UNDERSTUDY_KEY \
  --graduation paced --target 0.97 \
  --snapshot-dir snapshots --capture capture.jsonl
```

Callers send `X-Understudy-Key` on every request, `GET /status` included. A request header `x-understudy-group: G` keeps
the examples of one conversation or document in one cross-validation fold ([graduation](graduation.md#cross-validation)).

### Request bodies in the log

| | without `--capture-bodies` (default) | with `--capture-bodies` |
|---|---|---|
| what the log holds per request | sizes, timings, `state_sha` (a hash of the state), the lead's and the understudent's answers | the same, plus the full `request` and `response` |
| labeling | labels come from your own records, joined by `state_sha` or by group | labelers can read states from the log |
| offline replay of the pilot traffic | needs the states from your own store | the log has them |
| exposure | the log holds no state text | the log is a full copy of the route's traffic |

Leave `--capture-bodies` off when the states can be retrieved from the caller's own store by hash or id. Turn it on only for
the pilot, only in the private directory, and delete the log when the evaluation set is built
([What it writes to disk](security.md#what-it-writes-to-disk)).

### Log size

The log grows by about 1 KiB per request without bodies, so a pilot of tens of millions of calls needs a bound. Size the
bound to hold the whole evaluation window: the scoring script reads every segment it is given. `--capture-max-mib 1024
--capture-keep 30` keeps up to 31 GiB in `capture.jsonl` and `capture.jsonl.1` to `capture.jsonl.30`, and drops the
oldest segment at each rotation. Alternatively, rotate with logrotate (rename, then `SIGHUP`) to compress and archive
segments ([rotation](api.md#rotation)). Either way, records are never split or lost at a rollover. The scoring script
below reads one file; give it every segment, in any order:

```bash
python3 pilot_eval.py <(cat capture.jsonl.* capture.jsonl) labels.jsonl urgent
```

### Representative traffic

Send the route's real traffic, from every caller of the route, not a curated subset. If only a share can go through the
pilot, choose it by a stable hash of a request or conversation id, never by caller, time of day, or request type, so the
share has the same mix as the whole. Questions are learned per spec (type, instructions, criteria), so a caller that
changes its instructions creates a new question with no history.

### Duration

Run shadow mode until all of these hold:

- each question to be served has graduated and kept its state through several refits (a refit runs every 100 examples;
  `refits[]` in the capture log and `learner_state` show both);
- at least one full weekly cycle has passed after graduation, and longer when the traffic has monthly or seasonal events;
- the post-graduation part of the log holds enough requests for the evaluation set in the next section.

A question that `auto` marks `lead_only` (no candidate within 0.05 of the target after 600 examples) has nothing to
evaluate: it stays on the lead.

### Time order

The understudent learns from past requests and answers future ones. Each shadow line's `understudent` answer was
predicted before that request's lead answer was learned, so the log read in arrival order is an out-of-sample test in
the same order production sees. Shuffling the requests, or scoring a random split of a pooled sample, puts later
traffic into the training of earlier predictions and hides drift: new products, new callers, seasonal topics, or a lead
model update behind the same model name. Read the log in `ts` order, report the results per week, and compare the last
week with the first.

The capture lines are written after each response goes out, so the file is not in request order. `ts` is the request's
arrival time on `kind: "request"` lines; sort by it. For an offline replay of labeled pilot traffic
(`understudy-bench`), write `items.jsonl` in arrival order: the replay follows the file's order.

## Evaluation set

### Independent labels

The lead's answers are what the understudent is trained and graded on, so they cannot show whether a local answer is
right. Labels for the evaluation set come from a source that sees neither the lead's nor the understudent's answer: blind
human review against the question's criteria, or a recorded outcome (the ticket was escalated, the refund was issued).

Draw a random sample of request lines from the post-graduation part of the shadow log, spread over the whole period. Size
it by the rarest class that matters: a class error rate of 9.5% measured on 400 items of that class has a 95% Wilson
interval of 7.0% to 12.8%. On items where the local answer equals the lead's, both are right or both are wrong, so the
change in correct answers comes only from the disagreements. Label every disagreement in the log
(`would_answer_local` true and `agree` false) as well, and use that set for the change in correct answers and the random
sample for accuracy and per-class rates.

### Joining labels to the capture log

Labels go in a JSONL file, one line per labeled item and question, with `truth` written as the capture log writes the
option in `lead` (`"true"` or `"false"` for a `noul` question, the option name for `choice`):

```json
{"state_sha": "d7a9dad6642eaeeb", "question": "urgent", "truth": "true"}
```

`state_sha` is the first 16 hex characters of the SHA-256 of the state's text. This function reproduces it from a state
as the caller sent it (string, object, or array; the tool-call form is the one in `state_text` in `src/encoder.rs`):

```python
import hashlib, json

def state_sha(state):
    text = json.dumps(state, sort_keys=True, ensure_ascii=False)
    if isinstance(state, str):
        text = state
    elif isinstance(state, dict):
        call = state.get("call") if "call" in state else state.get("tool_call")
        if call is not None and "output" in state:          # a tool call and its output
            py = lambda v: v if isinstance(v, str) else str(v)
            text = f"{py(call)}\n{py(state['output'])}"
            for k in sorted(k for k in state if k not in ("call", "tool_call", "output")):
                v = state[k]
                text += f"\n{k}: {v if isinstance(v, str) else json.dumps(v, sort_keys=True, ensure_ascii=False)}"
    return hashlib.sha256(text.encode()).hexdigest()[:16]
```

Identical states share one hash, which matches how Understudy keeps one example per state. When states repeat with
different correct answers (the same text from two contexts), join by request instead: send `x-understudy-group: <id>`,
which the capture line records as `group: "<id>#<n>"`, and strip the suffix after the last `#`. The group also sets the
cross-validation fold, so use an id that is unique per request or shared only by requests that belong together, and
without a `#`.

### Labels for `auto`

The same label file can go to `serve` (and `replay` or `judge`) as `--eval-labels FILE`. At each refit `auto` then scores
every graduated candidate on the labeled examples in its training window and vetoes one whose accuracy is below the lead's
by more than `--eval-margin` ([Labeled evaluation set](understudents/auto.md#labeled-evaluation-set)). `serve` names a
question by its spec hash, not by the name in the request, so for `serve` write `question` as the `spec_hash` the capture
log records next to `name`. Labels take effect only for states that are in the training window (the newest 2,000 lead
answers per question), so label recent traffic; the file is read at startup.

### Scoring

This script reads the capture log and the label file and prints, for one question: coverage, agreement with the lead,
accuracy of the served answers and of the lead on the same labeled items, and the confusion counts and error rate per
true class. Every request line with status 200 that asks the question counts, with or without an understudent prediction.

`serve` answers a request locally only when it has at least one question and every question in it is understood (not
`opaque`), has a learner, and would answer locally; otherwise it forwards the whole request. In a shadow log the script
applies that rule: a request counts as local when every question in it has `would_answer_local`, and one opaque question
or one question without a prediction makes it a forwarded request. The served answer on a forwarded request is the
lead's, so its labeled items count in both accuracies. A shadow line does not record caller verification or a refit
the worker holding the namespace, which also forward a request in `serve` (counted in `local_unverified` and `local_busy`), so
shadow coverage is an upper bound. In a `serve` or `race` log the script uses `routed`, so the same script scores a
canary.

```python
"""usage: python3 pilot_eval.py CAPTURE LABELS QUESTION [SINCE]"""
import json, sys
from collections import Counter

capture, labels_path, question = sys.argv[1:4]
since = sys.argv[4] if len(sys.argv) > 4 else ""          # skip request lines before this ISO timestamp
truth = {}
for line in open(labels_path):
    r = json.loads(line)
    if r["question"] == question:
        truth[r["state_sha"]] = r["truth"]

lines = (json.loads(l) for l in open(capture))
lines = sorted((l for l in lines if l["kind"] == "request" and l["status"] == 200 and l["ts"] >= since),
               key=lambda l: l["ts"])

n = local = agreed = compared = 0
lead_conf, served_conf = Counter(), Counter()             # (truth, answer) -> count
lead_ms, local_ms = [], []
for l in lines:
    qs = l.get("questions", [])
    q = next((q for q in qs if q["name"] == question), None)
    if q is None:
        continue
    if l["mode"] == "shadow":                             # serve's rule: every question understood and local, or forward
        is_local = all(not x["opaque"] and x.get("understudent", {}).get("would_answer_local") for x in qs)
    else:
        is_local = l["routed"] == "local"
    lead = q.get("lead")                                  # absent on a local line in serve and race mode
    served = q["understudent"]["label"] if is_local else lead
    n += 1
    local += is_local
    if is_local and lead is not None:
        compared += 1
        agreed += served == lead
    if is_local and l["mode"] != "shadow":
        local_ms.append(l["latency_ms"])
    elif l["upstream_ms"] is not None:
        lead_ms.append(l["upstream_ms"])
    t = truth.get(l.get("state_sha"))
    if t is not None and served is not None:
        served_conf[(t, served)] += 1
        if lead is not None:
            lead_conf[(t, lead)] += 1

def acc(conf):
    total = sum(conf.values())
    return f"{sum(v for (t, a), v in conf.items() if t == a) / total:.2%} of {total}" if total else "-"

def p(xs, q):
    return sorted(xs)[min(len(xs) - 1, int(q * len(xs)))] if xs else None

print(f"requests {n}, local {local} ({local / max(n, 1):.1%}), agreement with the lead {agreed}/{compared}")
print(f"accuracy: served {acc(served_conf)}, lead {acc(lead_conf)}")
for c in sorted({t for t, _ in served_conf}):
    row = {a: v for (t, a), v in served_conf.items() if t == c}
    wrong = sum(v for a, v in row.items() if a != c)
    lead_wrong = sum(v for (t, a), v in lead_conf.items() if t == c and a != c)
    print(f"truth {c}: served {row}, error rate served {wrong / sum(row.values()):.2%}, "
          f"lead {lead_wrong / max(1, sum(v for (t, _), v in lead_conf.items() if t == c)):.2%}")
print(f"lead upstream_ms p50 {p(lead_ms, .5)} p99 {p(lead_ms, .99)}; local latency_ms p50 {p(local_ms, .5)} p99 {p(local_ms, .99)}")
```

```bash
python3 pilot_eval.py capture.jsonl labels.jsonl urgent 2026-11-09T00:00:00Z
```

On a shadow log both accuracies are over the same labeled items, so their difference is the accuracy change local answers
would have caused. On a `serve` log the lead's accuracy covers only the forwarded items, so compare the served accuracy with
the shadow run's lead accuracy instead. Run it once per week of the log (the `SINCE` argument and a `ts` cut) to see drift.

For a quick look without labels, `jq` reads the same fields:

```bash
# per question: would-be local answers in shadow, and how many disagree with the lead
jq -r 'select(.kind == "request" and .mode == "shadow") | .questions[] | select(.understudent.would_answer_local) | [.name, .agree] | @tsv' \
  capture.jsonl | sort | uniq -c
```

## Latency

| field | lines | meaning |
|---|---|---|
| `latency_ms` | every request line | time to the response inside Understudy |
| `upstream_ms` | request and audit lines | the lead call's time; null on a local line |
| `local_ms` | `race` request lines | the local computation's time; null when the lead answered first |
| `lead_ms` | `race` lines | the lead call's time; null on a local request line, set on its audit line |

```bash
# p50 and p99 of latency_ms by who answered (serve or race log)
jq -s -c 'map(select(.kind == "request" and .status == 200)) | group_by(.routed)[]
  | (map(.latency_ms) | sort) as $l
  | {routed: .[0].routed, n: ($l | length), p50: $l[($l | length) * 0.5 | floor], p99: $l[($l | length) * 0.99 | floor]}' capture.jsonl

# the time Understudy adds to a forwarded call
jq -s -c 'map(select(.kind == "request" and .routed == "lead" and .status == 200) | .latency_ms - .upstream_ms)
  | sort | {n: length, p50: .[length * 0.5 | floor], p99: .[length * 0.99 | floor]}' capture.jsonl
```

- A shadow log measures the lead's latency (`upstream_ms`) and Understudy's overhead, not local latency, because no answer is
  served locally. Estimate local latency from the serving design (`understudent.readout`) and the
  [per-design latency table](benchmarks.md#latency): about 0.1 ms at p50 for the model-free designs, and 66 to 89 ms at
  p50 and 172 to 476 ms at p99 for `deep`. Measure it in the canary.
- In `serve` mode a request is scored by the understudent before it is forwarded, so a forwarded call also pays the serving
  design's prediction time, plus up to `--local-wait-ms` (5 ms) when the namespace's worker holds it (counted in `local_busy`).
  With an encoder design that is tens of milliseconds on every forwarded call. `--mode race` starts the lead call first and
  avoids it, at the price of calling the lead on every request.
- The route's p99 is a mixture. With coverage `c`, the slowest 1% of requests are lead calls whenever `1 − c` is well above
  0.01, and the route's p99 sits near the lead's own `1 − 0.01 / (1 − c)` quantile: at 60% coverage, the lead's p97.5.
  Local answers move the route's p50 far more than its p99.

## Thresholds and graduation policy

Write the rules down before the canary starts, with the number each one is measured on. A rule chosen after seeing the
results tends to fit them.

| rule | measured on | example |
|---|---|---|
| overall accuracy change against lead-only | the labeled sample of the shadow log, then of the canary log | no worse than −2.0 points |
| error rate of the class where a wrong answer costs most | the same, per true class | urgent tickets answered "not urgent": at most 1.5 points above lead-only |
| route latency | the canary log | route p99 no higher than lead-only p99; local p99 under 5 ms |
| audits after rollout | `kind: "audit"` lines | rollback when a question is demoted twice within 7 days |
| labeled spot checks after rollout | a weekly labeled sample | the first two rules, on each week |

### From an accuracy budget to a target

The accuracy change caused by local answers is

```
accuracy − lead-only accuracy = coverage × (local accuracy − lead accuracy on the same items)
```

When every disagreement with the lead is a local error (the worst case, and close to the truth when the lead is accurate),
the loss is at most `coverage × (1 − agreement)`. For a budget of 2.0 points and an expected coverage of at most 70%,
agreement must be at least `1 − 0.020 / 0.70 = 0.971`, so the target is `--target 0.97`. Graduation then requires a Wilson
lower bound of out-of-fold agreement of at least 0.97, and demotion acts when the Wilson upper bound of audit agreement
falls below 0.97: 17 of 20 or 93 of 100 agreeing audits demote; 18 of 20 and 94 of 100 do not
([Audits and demotion](graduation.md#audits-and-demotion)). Both bounds are on agreement with the lead, so the labeled
sample remains the only check of accuracy.

### Graduation policy

| choice | when | cost |
|---|---|---|
| `--graduation pointwise` (default) | wrong local answers are cheap and coverage matters | repeated looks, several candidates, and the threshold scan are not controlled: up to 20% of slightly below-target questions graduate in the [simulation](graduation.md#simulation-a-question-just-below-the-target) |
| `--graduation paced` | a wrong local answer is costly; a new route | a below-target question graduated in at most 0.1% of simulated cases; graduation comes later and coverage is lower, most of all on short streams ([Spending over evidence](graduation.md#spending-over-evidence---graduation-paced)) |
| `--graduation sequential` | as `paced`, stricter (it also charges a graduated question's re-tests) | a below-target question graduated in 0.0% of simulated cases; graduation comes later and coverage is lower ([Recommendation](graduation.md#recommendation)) |
| higher `--target` | the accuracy budget is small or the lead is close to the ground truth | coverage on questions with a thin margin ([A stricter target](benchmarks.md#a-stricter-target)) |
| `--understudent NAME`, or `--candidates` without a design | a labeled replay shows that `auto` serves a design that loses accuracy | the coverage of the other designs ([Harmful candidates](understudents/auto.md#harmful-candidates)) |
| `--eval-labels FILE` | an evaluation set exists for the question and `auto` serves it | coverage where a candidate is vetoed; no effect until a candidate has `--eval-min-rows` labeled rows in its window ([Labeled evaluation set](understudents/auto.md#labeled-evaluation-set)) |
| `--prefer-fast EPS` | a cheap design's coverage is within EPS of an encoder design's | up to EPS of coverage ([Prefer fast](understudents/auto.md#prefer-fast)) |
| `--abstain calibrated` | the threshold scan's multiplicity matters | coverage, since thresholds are chosen and certified on separate splits |

To compare designs or targets on the labeled sample without another shadow run, replay it offline as in
[Limitations](benchmarks.md#limitations): `items.jsonl` with `truth`, kept under `data-private/`, the lead's answers recorded
with `understudy-bench teach`, `understudy-bench run --data-dir DIR`, and `acc_system` against `acc_lead` per design.

### Worked example (illustrative numbers)

The question is "Is this support ticket urgent?" The rules are the first two of the table above; the latency rule is
checked in the canary. The first shadow run uses `--graduation paced --target 0.97` with the default `auto`. After
four weeks, 2,000 requests from weeks 2 to 4 are labeled blind: 400 urgent and 1,600 not urgent.

| quantity | value |
|---|---|
| would-be local requests | 1,160 of 2,000 (coverage 58%) |
| agreement with the lead on them | 1,141 of 1,160 (98.4%; Wilson 97.5% to 99.0%) |
| the 19 disagreements | local wrong 15, local right 4 |
| lead-only accuracy | 1,904 of 2,000 (95.2%) |
| accuracy with local answers | 1,904 − 15 + 4 = 1,893 (94.65%), a change of −0.55 points |
| losses alone, 95% Wilson upper bound | 15 of 2,000: 1.23 points, within the 2.0-point budget |
| urgent tickets answered "not urgent", lead-only | 30 of 400 (7.5%) |
| the same with local answers | 30 + 9 (new local misses) − 1 (corrected) = 38 of 400 (9.5%), 2.0 points above lead-only |

Overall accuracy passes and the per-class rule fails: 9 of the 15 local errors are urgent tickets answered "not urgent". Local
answers stay off. A labeled replay of the sample at `--target 0.98` keeps the urgent class within budget, so a second shadow
run starts with `--target 0.98` and a new snapshot directory. Its evaluation, three weeks later, on a new labeled sample of
2,000 (400 urgent):

| quantity | value |
|---|---|
| coverage | 880 of 2,000 (44%) |
| agreement with the lead | 871 of 880 (99.0%) |
| the 9 disagreements | local wrong 7, local right 2: a change of −5 answers (−0.25 points) |
| urgent tickets answered "not urgent" | 30 + 3 − 0 = 33 of 400 (8.25%), 0.75 points above lead-only |

Both accuracy rules pass, and the canary starts with these flags.

## Enabling local answers

### Access

Local answers change who checks a caller's credentials. Before enabling them:

- Keep `--require-key-env` so only known callers reach the listener, and give the route its own lead key
  (`--route-key-env`) so callers hold no lead credentials ([Listener](security.md#listener), [Keys](security.md#keys)).
- On a route without its own key, a caller is answered locally only if the lead accepted the same `Authorization` for the
  same model and tenant within `--caller-check-secs` (600), and a 401 or 403 from any lead call revokes it. Other callers are forwarded and counted in `local_unverified`, and their capture lines carry
  `caller_unverified: true`. After a restart, nothing is verified until the lead accepts each caller again
  ([Local answers and caller credentials](security.md#local-answers-and-caller-credentials)).
- Audits send about one locally answered state in ten (`--audit-rate`) to the lead in the background. If the lead must not
  see some states, keep that route in `forward` mode ([What it sends to the lead](security.md#what-it-sends-to-the-lead)).

### Canary

Understudy has no traffic-split setting; the caller or the load balancer in front of it routes a share. Run a second
instance for the canary on a copy of the shadow snapshots, so the two never write the same snapshot directory:

```bash
kill -TERM "$SHADOW_PID"; wait "$SHADOW_PID"        # SIGTERM drains audits and saves the snapshots
cp -a snapshots canary-snapshots

# the shadow instance keeps the rest of the traffic, with the same flags as before
understudy serve --mode shadow --bind 127.0.0.1:8787 \
  --lead-url https://your-lead.example.com/v1/systemone --route-key-env lead=LEAD_API_KEY \
  --require-key-env UNDERSTUDY_KEY --graduation paced --target 0.98 \
  --snapshot-dir snapshots --capture capture.jsonl &

# the canary answers locally; the learning flags must equal the snapshot's
understudy serve --mode serve --bind 127.0.0.1:8788 \
  --lead-url https://your-lead.example.com/v1/systemone --route-key-env lead=LEAD_API_KEY \
  --require-key-env UNDERSTUDY_KEY --graduation paced --target 0.98 \
  --audit-rate 0.2 \
  --snapshot-dir canary-snapshots --capture canary-capture.jsonl &
```

Send a small share (5%, chosen by a stable hash of a request or conversation id) to port 8788, and the rest to 8787.

- The share limits how many callers can see a wrong local answer. It does not change how many wrong answers occur before a
  bad question is demoted: that depends on the number of local answers and the audit rate
  ([Wrong answers before demotion](graduation.md#wrong-answers-before-demotion)). `--audit-rate 0.2` halves both the local
  answers and the wrong answers before demotion, at the price of a lead call per audit.
- `--mode race` in place of `serve` answers locally when the local answer is ready first and receives the lead's answer for
  every request (up to `--race-max-inflight` lead calls at once). Every local answer is then compared with the lead (a
  `kind: "audit"` line with the same `race_id`), so demotion needs a tenth of the local answers it needs at
  `--audit-rate 0.1`. Race saves no lead calls; it suits the first days of a canary, or a route served by an encoder
  design.
- The two instances learn separately from here on.

Widen the share in steps (5%, 25%, 100%). At each step, score a labeled sample of the canary log with the script above and
check the written rules. At 100%, restart one instance in `serve` mode on its own snapshot directory and retire the other.

### Rollback

A rollback restarts the instance in a mode that does not answer locally, with the same flags and snapshot directory:

```bash
kill -TERM "$PID"; wait "$PID"                      # saves the snapshots
understudy serve --mode shadow <the same flags>      # keeps learning and logging would-be answers
# or
understudy serve --mode forward <the same flags>     # pass-through and capture log only; nothing is learned
```

The snapshots stay on disk, so a later return to `serve` resumes with what was learned. Without a restart, the caller or
load balancer can send the share back to the shadow instance, or call the lead directly.

### Per-question rollback

`--question-policy FILE` controls local answers per question, by the `spec_hash` that `/status` and the capture log show,
and is re-read within a second of the file changing (or at once on `SIGHUP`), without a restart:

```text
# policy.txt: approve|forward [MODEL] SPEC_HASH
approve 3f2a9c0d1e7b4a56                 # passed its evaluation: may answer locally
forward 9b1c4d2e5f6a7b80                 # regressed: always the lead
approve jev-latest 5d0e1f2a3b4c6d78      # for one model only
```

- `forward` keeps a question off local answers while the others in the namespace stay local. A request that asks it
  (alone or with other questions) is forwarded whole, and the question keeps learning from the lead's answers.
- With `--require-approval`, only approved questions answer locally: a question that graduated statistically but has not
  passed the evaluation above is forwarded until its line is added. Without it, a question with no line answers once it
  graduates, as before.
- A file that does not parse is not applied: the previous rules stay in force, `serve` logs the error, and
  `question_policy.reload_error` in `/status` shows it. At startup it stops `serve`.
- `/status` shows each learner's `policy` (`approved`, `forward`, `auto`, or `unapproved`), and `policy_forwarded` counts the
  requests the rules forwarded (also `policy_forwarded: true` on their capture lines).

Rehearse the rollback during the canary, and time it.

## Monitoring

### Status counters and metrics

```bash
curl -s -H "X-Understudy-Key: $UNDERSTUDY_KEY" http://127.0.0.1:8787/status
curl -s -H "X-Understudy-Key: $UNDERSTUDY_KEY" http://127.0.0.1:8787/metrics
```

`GET /status` is JSON for a person; `GET /metrics` is the same counters in the Prometheus text format, with latency
histograms and series per question, for a scraper and alerts ([metrics](api.md#metrics)). Neither waits for a namespace's
worker. The counters count since the process started; a restart resets them, which `rate()` and `increase()` handle.

| signal | `/status` field | metric | what to watch |
|---|---|---|---|
| coverage | `requests`, `local`, `lead` | `understudy_requests_total`, `understudy_local_total`, `understudy_lead_total`; per question `understudy_question_requests_total{routed}` | `local / requests` is the coverage; a sudden fall means demotions, novel states, or a namespace error |
| latency | (capture log) | `understudy_request_duration_seconds{routed}`; per question `understudy_question_request_duration_seconds{routed}` | p50 and p99 of local and lead answers against the [latency](#latency) budget |
| audits | `audits`, `audits_skipped` | `understudy_audits_total`, `understudy_audits_skipped_total`; per question `understudy_question_audits_total{result}` | background audits of local answers; `result="disagree"` over `agree` plus `disagree` is the audited disagreement rate; skipped ones (over `--max-audits`) slow demotion down |
| demotions | `namespaces[].learners[].state` | `understudy_demotions_total`, `understudy_question_demotions_total` | each demotion; repeated demotions of one question send it to rollback |
| learner state | `namespaces[].learners[].state` | `understudy_learners{state}`, `understudy_question_state{state}` | `learning`, `graduated`, `demoted`, or `lead_only` per question (`spec_hash`, the `question` label) |
| labeled evaluation | `namespaces[].learners[].labels` | (none) | with `--eval-labels`: the labeled examples in the window (`in_window`) and the candidates vetoed for accuracy below the lead's (`vetoed`); `supplied: false` without labels |
| race | `race_local`, `race_lead`, `race_capped` | `understudy_race_local_total`, `understudy_race_lead_total`, `understudy_race_capped_total` | in `race`, who answered first; capped requests behaved as in `serve` |
| callers | `local_unverified`, `unauthorized` | `understudy_local_unverified_total`, `understudy_unauthorized_total` | callers forwarded because the lead has not accepted them recently; requests refused for a missing listener key |
| contention | `local_busy` | `understudy_local_busy_total` | requests forwarded because the namespace's worker held it past `--local-wait-ms` (rare: refits and saves do not hold it) |
| question policy | `policy_forwarded`, `question_policy.reload_error`, `namespaces[].learners[].policy` | `understudy_policy_forwarded_total` | requests forwarded by `--question-policy`, a policy file that failed to load, and each question's `approved`, `forward`, `auto`, or `unapproved` |
| lost work | `learn_dropped`, `post_dropped`, `learn_errors` | `understudy_learn_dropped_total`, `understudy_post_dropped_total`, `understudy_learn_errors_total` | lost training examples, capture lines, or audits; a growing count means the queues cannot keep up |
| lead and input errors | `upstream_errors`, `response_too_large`, `rejected` | `understudy_upstream_errors_total`, `understudy_response_too_large_total`, `understudy_rejected_total` | lead failures, passed through to callers, and requests Understudy refused (an unknown path, an invalid body, or an unknown model) |
| caps | `namespaces_refused`, `learners_refused` | `understudy_namespaces_refused_total`, `understudy_learners_refused_total` | traffic past `--max-namespaces` or `--max-learners`, forwarded and never learned |
| namespace errors | `namespaces[].error` | `understudy_namespace_error` | a snapshot that was refused (another upstream, or different learning flags); that namespace forwards everything |
| learning backlog | `namespaces[].pending` | `understudy_namespace_pending` | jobs queued in a namespace; one that stays near `--queue` is about to drop |

Example alert expressions:

```promql
# coverage of each question over the last hour
sum by (route, model, question) (rate(understudy_question_requests_total{routed="local"}[1h]))
  / sum by (route, model, question) (rate(understudy_question_requests_total[1h]))

# audited disagreement of each question over the last day
sum by (route, model, question) (increase(understudy_question_audits_total{result="disagree"}[1d]))
  / sum by (route, model, question) (increase(understudy_question_audits_total{result=~"agree|disagree"}[1d]))

# any demotion in the last 15 minutes
increase(understudy_demotions_total[15m]) > 0

# p99 latency of local and lead answers
histogram_quantile(0.99, sum by (le, routed) (rate(understudy_request_duration_seconds_bucket[5m])))
```

`understudy status --snapshot snapshots/<namespace>` prints each question's mode, threshold, cross-validated agreement and
coverage, and its audit window (`audits.n`, `audits.agreement`) from the saved snapshot.

### Audits and demotions in the capture log

In `serve` mode a local answer's line carries the understudent's `label` and no `lead`. Its audit, when one is drawn, is a
separate `kind: "audit"` line with, per question, `served` (the label that was served, its `fit_version`, and
`audit_counted`), `lead`, and `agree`. `audit_counted` is `true` when the audit entered the demotion window, and
`"stale: the fit was replaced after serving"` when a refit came between the answer and the audit. A forwarded request that
the understudent would have answered (`eligible` true, a demoted one included) also enters the audit window; its request
line carries `agree`.

```bash
# counted audits per question and whether they agreed with the lead
jq -r 'select(.kind == "audit") | .questions[] | select(.served.audit_counted == true) | [.name, .agree] | @tsv' \
  capture.jsonl | sort | uniq -c

# each change of a question's state over time (learning, graduated, demoted, lead_only)
jq -r '.ts as $ts | .questions[]? | select(.learner_state) | [$ts, .name, .learner_state] | @tsv' capture.jsonl \
  | sort | awk -F'\t' '$3 != s[$2] { print; s[$2] = $3 }'

# refits: spec hash, examples, mode, and cross-validated agreement and coverage
jq -c 'select(.refits | length > 0) | .refits[]' capture.jsonl
```

A demotion sends the question back to the lead with no restart; it returns to `graduated` when its audit window recovers or
a later refit graduates it again. Demotion acts only after wrong local answers have reached callers: at the default target
of 0.90 and audit rate of 0.10, a learner at 70% agreement with the lead gives about 68 wrong local answers before it is
demoted, and one at 88% about 300 ([Wrong answers before demotion](graduation.md#wrong-answers-before-demotion)). Those
numbers scale with `0.10 / --audit-rate`. A question that demotes and re-graduates repeatedly is near its target; that is
the case the audits rule in the table above sends to rollback.

### Labeled spot checks

Audits measure agreement with the lead, so a lead that drifts away from the ground truth, or a lead update behind the same
model name, can keep audits clean while accuracy falls. Label a small random sample every week, score it with the script,
and check the written accuracy and per-class rules on each week. A lead update keeps the same namespace and snapshot; treat
it as drift and consider a shadow run on the new lead.

## Checklist

- [ ] Learning flags chosen from the accuracy budget: `--target`, `--graduation`, and any pinned design.
- [ ] Shadow mode in a private directory, with a listener key, a route key, and `--capture-bodies` off or limited to the pilot.
- [ ] Representative traffic, chosen by a stable hash, for at least a full weekly cycle after graduation.
- [ ] The capture log read in `ts` order and reported per week.
- [ ] Independent, blind labels for a random sample plus every disagreement, joined by `state_sha` or group.
- [ ] Coverage, agreement, accuracy against lead-only on the same items, and per-class error rates computed.
- [ ] Lead p50 and p99, the forwarding overhead, and the serving design's expected local latency known.
- [ ] Rollback rules written down, with numbers, before the canary.
- [ ] Canary on its own snapshot copy and port, with a small share, `race` or a raised `--audit-rate`.
- [ ] Rollback to `shadow` or `forward` rehearsed and timed.
- [ ] `/status` counters, audit lines, demotions, and weekly labeled samples watched after rollout.
