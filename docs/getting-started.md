# Getting started

From install to a question answered locally, in about ten minutes, with no lead account, no credentials, and no model
download. The demo lead built into the binary stands in for a real lead: it answers from recorded answers bundled with
Understudy.

- [Install](#install)
- [The demo in one command](#the-demo-in-one-command)
- [The demo in three processes](#the-demo-in-three-processes)
- [Reading the answers](#reading-the-answers)
- [Next steps](#next-steps)

## Install

Pick one channel ([install](install.md) has checksums and details):

```bash
brew install endgame-labs/oss/understudy                                                              # Homebrew
curl -fsSL https://github.com/endgame-labs/understudy/releases/latest/download/understudy-installer.sh | sh   # shell installer
cargo install --git https://github.com/endgame-labs/understudy                                        # from source
understudy --version
```

The `.deb` packages and the container image work too; the container needs `demo` as its first argument
(`docker run --rm ghcr.io/endgame-labs/understudy:latest demo run`).

## The demo in one command

```bash
understudy demo run
```

It starts three things in one process:

| part | what it does |
|---|---|
| the demo lead | a System One endpoint on a free loopback port that answers with recorded answers: Rune's answers to "What kind of output did this coding-agent tool call return?" for the 600 states of the synthetic `output_kind` dataset in [data/](../data/README.md) |
| `understudy serve` | the proxy on `127.0.0.1:8787` (`--bind` changes it), in `serve` mode, in memory (no capture log, no snapshots), with the `keywords` understudent |
| the caller | sends the 600 states through the proxy in order, one request each, and counts who answered |

It takes about two seconds on a laptop. Progress goes to stderr, and the summary to stdout:

```text
understudy demo:  50 requests:  50 answered by the lead,   0 locally
understudy demo: 100 requests: 100 answered by the lead,   0 locally
understudy: refit d7d0867bfb946375 in 0.09s: n=100 readout="keywords" mode="symmetric" cv_coverage=0.39
understudy demo: request 102 was answered locally: the question graduated
understudy demo: 150 requests: 126 answered by the lead,  24 locally
...
understudy demo: 600 requests: 275 answered by the lead, 325 locally
```

```json
{
  "requests": 600,
  "answered_by_lead": 275,
  "answered_locally": 325,
  "errors": 0,
  "first_local_request": 102,
  "local_share_pct": 54.2,
  "local_agreement_with_lead_pct": 97.2,
  "accuracy_vs_ground_truth_pct": 96.2,
  "lead_only_accuracy_vs_ground_truth_pct": 95.8
}
```

What happened:

1. The first 100 requests went to the lead. Each answer became a training example for the question.
2. At 100 examples Understudy refit the understudent and ran its out-of-fold check. The check passed, so the question
   graduated ([graduation](graduation.md)).
3. From request 102 on, Understudy answered the requests it was confident about itself (`x-understudy: local`) and kept
   forwarding the rest, learning from each forwarded answer and refitting every 100 examples. About one local answer in
   ten was also sent to the lead in the background as an audit.
4. Local answers matched the lead's recorded answer 97.2% of the time. Against the dataset's ground truth, the mix of local
   and lead answers was 96.2% accurate, against 95.8% for calling the lead every time.

The demo waits for each answer to be learned (and any refit to be installed) before it sends the next request, and seeds
the draws that pick which local answers are audited, so it prints the same numbers on every run (measured on x86_64 Linux; another platform's floating point can differ slightly).

`understudy demo run --keep-running` leaves the proxy running afterwards and prints a `curl` command to try it by hand.

## The demo in three processes

The same demo, with each part in its own terminal, so the proxy is the real `understudy serve` you would run in front of
a real lead:

```bash
# terminal 1: the demo lead
understudy demo lead                      # POST http://127.0.0.1:8790/v1/systemone

# terminal 2: the proxy in front of it (in memory, model-free designs only)
understudy serve --lead-url http://127.0.0.1:8790/v1/systemone \
  --no-capture --no-snapshots --no-model-download

# terminal 3: the caller
understudy demo send                      # to http://127.0.0.1:8787
```

`serve` uses its default `auto` understudent here, which races the model-free designs (`keywords`, `shape`, `checklist`, and
`memo`) and serves the best one per question; `--no-model-download` keeps it from fetching the 1.5 GB encoder in the
background. With these three flags, `serve` writes nothing to disk. `demo send` sends at most 200 requests per second
(`--rate`), a pace at which the proxy learns from each answer before the next one arrives. Here the result is a range,
because the proxy learns at its own pace beside the caller: in five runs, 292 to 309 of 600 requests were answered
locally, the first at request 124 to 150, at 97.7 to 98.0% agreement with the lead and 96.0 to 96.2% accuracy. `--rate 0`
sends as fast as the proxy answers, which outruns the learner and graduates the question later in the stream. Watch
terminal 2 for the refits, and query the proxy while it runs:

```bash
curl -s http://127.0.0.1:8787/status | jq '{requests, local, lead, learners: [.namespaces[].learners[] | {state, examples}]}'
```

Stop `serve` with Ctrl-C: it finishes its learning queue and exits. Without `--no-snapshots`, it would also save what it
learned in `understudy-snapshots/` and load it at the next start.

## Reading the answers

Every response carries an `x-understudy` header:

| `x-understudy` | meaning |
|---|---|
| `lead` | forwarded: the lead's bytes, unchanged, including its errors and `usage` |
| `local` | answered by the understudent: the same JSON shape, with all-zero `usage` |
| `error` | Understudy's own error (an unreachable lead, an unknown model, a bad request) |

A request is answered locally only when every question in it has graduated and the understudent is confident on that state;
otherwise the whole request goes to the lead. [API](api.md) has the full contract.

## Next steps

1. **Point it at your lead.** `understudy serve --mode shadow --lead-url <your lead's /v1/systemone URL>` forwards every
   request, learns, and logs what it would have answered, without answering anything itself. [Leads](leads/README.md)
   covers Jev, Rune, Clef, and OpenAI-compatible chat endpoints, and [examples](examples.md) walks through shadow mode
   and a switch to `serve`.
2. **Read what it writes and who can reach it.** By default `serve` writes a capture log and snapshots in its working
   directory, and on a route without its own key it forwards the caller's `Authorization`. [Security](security.md) covers
   both, and the listener key.
3. **Prove it on your traffic before it answers.** [The production pilot](production-pilot.md) is the recipe: shadow mode on
   real traffic, evaluation against independent labels, per-class errors, p99 latency, and a rollback threshold.
4. **Benchmark the designs offline.** [Examples](examples.md#c-replay-benchmarking-with-understudy-bench) replays the bundled
   datasets with `understudy-bench`, with no network and no credentials.
