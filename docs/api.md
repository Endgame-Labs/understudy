# API

`understudy serve` is a `POST /v1/systemone` server (alias `POST /systemone`, plus `GET /healthz`, `GET /status`, and
`GET /metrics`). A
System One caller switches to it by changing only its base URL. In front of an OpenAI Decisions lead it also takes
`POST /v1/decisions` (alias `/decisions`) in the Decisions shape ([Decisions lead adapter](#decisions-lead-adapter)). It speaks HTTP/1.1 and is meant for a local client on loopback
(no TLS). Any other path gets a 404; nothing is forwarded.

- [Starting it](#running)
- [The embedding model](#embedding-model)
- [Leads](#leads)
- [Request and response](#request-and-response)
- [Question types](#question-types)
- [Several questions in one request](#multiple-questions-per-request)
- [Local versus lead responses](#local-versus-lead-responses)
- [Errors are passed through](#error-passthrough)
- [Modes and serve options](#modes-and-serve-options)
- [Health and status](#health-and-status)
- [Metrics](#metrics)
- [The capture log](#capture-log)
- [Limits](#limits)

How it decides is in [how it works](how-it-works.md); the statistics are in [graduation](graduation.md).

## Running

```bash
# 1. serve (the default): forward until a question graduates, then answer it locally; demote it on bad audits
understudy serve --lead-url https://your-lead.example.com/v1/systemone

# 2. shadow: watch only; forward, learn, and log what the understudent would have said
understudy serve --lead-url https://your-lead.example.com/v1/systemone --mode shadow

# 3. race: call the lead at once, answer locally if the local answer is ready (and eligible) first
understudy serve --lead-url https://your-lead.example.com/v1/systemone --mode race

# forward only, with a capture log (nothing is learned)
understudy serve --lead-url https://your-lead.example.com/v1/systemone --mode forward
```

`--lead-url URL` is a catch-all route: every request goes to that lead whatever its `model`, and no config file is needed.
Otherwise requests are routed by their `model`, to the leads of your [lead config file](#config-file) (a lead's `route` is the
model pattern it answers, else its `model`), which are tried before `--lead-url`. Add routes with `--route MODEL=URL` (a System One endpoint) or
`--chat-route MODEL=URL` (an OpenAI-compatible chat endpoint) or `--clef-route MODEL` (a [Cloudflare Clef](leads/cloudflare-clef.md) route; the URL is built from `$CLOUDFLARE_ACCOUNT_ID`) or `--decisions-route MODEL=URL` (an [OpenAI Decisions](leads/openai-decisions.md) endpoint); the model is exact, or a prefix ending in `*`. A `--route` or `--lead-url` whose URL path ends in `/decisions` is a Decisions route too. Ignore the config
with `--no-default-routes`, and send a bearer key for a route from the environment with `--route-key-env ROUTE=ENV_VAR` (the
`--lead-url` route is named `lead`). Without a configured key, the client's own `Authorization` header is forwarded to the lead,
on every forwarded request and on every background audit. An unset key variable (`--route-key-env` or a lead's `key_env`) stops
`serve` at startup; an empty value or `implicit` means the route deliberately sends no key.
With no config, no `--route`, and no `--lead-url`, `serve` does not start: no endpoint is built in.

Point callers at the proxy by base URL only:

```bash
# a client that appends /systemone to its base URL
export BASE_URL=http://127.0.0.1:8787/v1
# a client that takes a complete endpoint
export ENDPOINT=http://127.0.0.1:8787/v1/systemone
```

## Embedding model

`keywords`, `shape`, `memo`, and `checklist` start with no model. The others load EmbeddingGemma 2 on first use, and fail
with `no EmbeddingGemma 2 model found ... run `understudy model fetch`` if it is missing. `understudy serve` defaults to
`--understudent auto`, which never fails for a missing model: it races the model-free designs (keywords, shape, checklist, memo;
and rules when a rules LLM is configured) while it downloads the model in the background (checksum-verified, one log line when
it starts and one when it finishes, a warning and carry on if it fails), then adds the encoder designs to the race.
`--no-model-download` turns the download off. When every `--candidates` design is model-free, `auto` never loads or fetches
the model. To fetch it yourself ahead of time:

```bash
understudy model fetch                 # ~1.5 GB into the Hugging Face cache, SHA-256 verified, no token needed
understudy model fetch --dir /opt/eg2  # or into a directory of your choice ...
export EG2_MODEL_DIR=/opt/eg2          # ... and point the loader at it
understudy model status                # resolved directory, revision, and a hash check of each file (a few seconds)
```

The loader prefers the pinned revision's snapshot in the cache, then the newest other snapshot (with a warning that
names it). `EG2_MODEL_DIR` overrides both and is not hash-checked, so loading stays fast. Behind a mirror, set
`HF_ENDPOINT`. See [SPEC.md](../SPEC.md#model-lookup-and-fetch).

## Leads

A **lead** is the decision model Understudy sits in front of. Understudy itself speaks System One everywhere (`judge`, replay,
`serve`); a lead is whatever can answer that. The one exception is the `decisions` kind: its `serve` callers send OpenAI
Decisions requests, which Understudy reads as System One internally.

| kind | what it is | status |
|---|---|---|
| `systemone` (default) | An endpoint taking `{model, questions, state}` and returning `{answers}`, such as Jev or Rune. Native: the request and response are used as they are. | works today; every benchmark used it |
| `chat` | An OpenAI-compatible `POST /chat/completions` endpoint, driven by the adapter below. | works today; tested against a fake endpoint and a live one; not benchmarked |
| `clef` | Cloudflare Workers AI Clef and Clef Flash: a System One body in, the reply unwrapped from Cloudflare's envelope. See [Cloudflare Clef](leads/cloudflare-clef.md). | works today; tested live on 2026-11-02 |
| `decisions` | The OpenAI Decisions API, `POST /v1/decisions`, for callers that send Decisions requests; `serve` only. See [OpenAI Decisions](leads/openai-decisions.md). | works today; verified live against OpenAI and Fireworks on 2026-12-01 ([providers](#decisions-providers)) |
| replay | `--replay-lead stream.jsonl`: recorded answers by id, offline. | works today |

### Config file

Leads are named in a TOML file: `$UNDERSTUDY_LEADS`, else `~/.config/understudy/leads.toml` (`$XDG_CONFIG_HOME` is honored). No
endpoint is built into the binary or the bench. A missing default file means no leads; a missing `$UNDERSTUDY_LEADS` file is an
error. [`examples/leads.example.toml`](../examples/leads.example.toml):

```toml
[leads.rune]                              # --lead rune
kind = "systemone"                        # the default
url = "https://systemone.example.com/v1/systemone"
model = "example-router"
key_env = "SYSTEMONE_API_KEY"             # env var holding the bearer key; omit if none is needed
route = "example-*"                       # serve: the request models it answers (default: model, exact)

[leads.chat]
kind = "chat"
url = "https://api.fireworks.ai/inference/v1"     # a base URL, or the full .../chat/completions URL
model = "example-chat-model"
key_env = "FIREWORKS_API_KEY"
# also: reasoning_effort, json_schema (true), logprobs (true), confidence (0.9), max_tokens (2048)

[leads.clef]
kind = "clef"                                     # Cloudflare Workers AI: System One in, the envelope unwrapped
model = "clef-flash"
route = "clef*"                                   # serve: clef, clef-flash and @cf/cloudflare/<model>
# url = "https://api.cloudflare.com"              # the API base (default; or $CLOUDFLARE_API_BASE); optional for this kind
# account = "<account_id>"                        # default: $CLOUDFLARE_ACCOUNT_ID
# key_env = "CLOUDFLARE_API_TOKEN"                # the default for a clef lead

[leads.openai]
kind = "decisions"                                # serve only: callers send POST /v1/decisions
url = "https://api.openai.com/v1/decisions"
model = "gpt-6-luna"
key_env = "OPENAI_API_KEY"

[rules]                                   # the chat LLM of the `rules` design (default: Fireworks' public API)
model = "example-chat-model"
```

```bash
understudy judge --snapshot snapshots/q1 --question q1.json --lead rune < states.jsonl         # a preset
understudy judge --snapshot snapshots/q1 --question q1.json --lead-kind chat \
  --lead-url https://api.fireworks.ai/inference/v1 --lead-model example-chat-model \
  --lead-key-env FIREWORKS_API_KEY < states.jsonl                                          # no config needed
```

An unknown preset is an error that says where presets come from. `judge` and `train` (the commands that call a lead) take
`--lead`, `--lead-url`, `--lead-model`, `--lead-kind`, and `--lead-key-env`; `replay` answers from recorded probabilities and calls
no lead.

**Keys.** `--lead-key-env VAR` or a preset's `key_env` names an environment variable; its value is sent as
`Authorization: Bearer <value>`. The key is never taken from argv, never printed or logged, and never written to a snapshot (which
records the lead's `kind`, `url`, and `model`) or a capture log. An unset variable is an error (in `serve` too), so a missing key is not mistaken
for an open endpoint. An endpoint that injects credentials itself needs no `key_env`.

### Chat lead adapter

A decision request `{model, questions, state}` becomes **one chat call per question** (run concurrently), and each reply becomes
the System One answer for that question. One call per question, rather than one per request, because every call then has a single
small answer schema, a malformed answer costs one question and not the whole request, and the answer token's logprobs belong to
that question alone. The cost is that the state is sent once per question; a provider's prompt cache absorbs most of it.

The request, for a question and a state:

```json
{
  "model": "<the preset's model, else the request's model>",
  "messages": [
    {"role": "system", "content": "<SYSTEM>"},
    {"role": "user", "content": "<USER>"}
  ],
  "temperature": 0,
  "max_tokens": 2048,
  "reasoning_effort": "<only if configured>",
  "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "strict": true,
    "schema": {"type": "object", "properties": {"answer": "<ANSWER SCHEMA>"}, "required": ["answer"], "additionalProperties": false}}},
  "logprobs": true,
  "top_logprobs": 5
}
```

`SYSTEM` is, verbatim:

```text
You are a precise decision function. You are given a question with its criteria and a state. Judge the state only against the question and its criteria. Reply with one JSON object of the form {"answer": ...} and nothing else: no prose and no code fence.
```

`USER` is this template. `{instructions}` is the question's instructions. `{criteria}` is one `- key: description` line per
criterion: for `noul` the `true` line and the `false` line; for `choice` each option in order; for `score` each level as `- 0: ...`,
`- 1: ...`, lowest first, under the heading `Criteria (levels, lowest first):` instead of `Criteria:`. `{format}` is the line for the
question's type. `{state}` is the state as it is when a string, else indented JSON.

```text
Question: {instructions}

Criteria:
{criteria}

Answer format: {format}

State:
{state}
```

| type | `{format}` | `<ANSWER SCHEMA>` | answer read as |
|---|---|---|---|
| `noul` | `{"answer": true} or {"answer": false} (a JSON boolean).` | `{"type": "boolean"}` | class 1 for true, 0 for false (`"yes"`, `"no"`, `1`, `0` are also read) |
| `choice` | `{"answer": "<option>"} where <option> is exactly one of: a, b, c.` | `{"type": "string", "enum": [options]}` | the option (exact, else case-insensitive) |
| `score` | `{"answer": <level>} where <level> is an integer from 0 to k-1.` | `{"type": "integer", "enum": [0, ..., k-1]}` | the level (a numeric string is also read) |

**Schema first, text second.** `response_format` and `logprobs` go first. If the endpoint answers 400 or 422, the call is repeated
once without them (and later calls start without them), and the JSON is parsed out of the text: the whole reply, a fenced block,
or the first balanced `{...}`. A reply with no readable answer, or one naming something outside the question's options, is an
error. Understudy never guesses.

**Probabilities.** System One returns a probability per class; a chat API does not. So:

- **Logprobs, when returned.** At the answer token, the alternatives that identify exactly one option by prefix (case-insensitive)
  give that option's probability mass. The masses are renormalized (floor 1e-4). They are used only when they hold at least half
  the probability and their argmax is the option the text named.
- **Otherwise a fixed confidence.** The chosen option gets **0.9** (`confidence` in the preset changes it, clamped to [0.55, 1]: 0.5 would tie a two-class question);
  the others share the rest equally. This is a documented stand-in, not a calibrated probability, and the response marks it:
  `"understudy": {"adapter": "chat", "probabilities": {"<question>": "logprobs" | "fixed"}}`. Learners fit these soft labels like
  any lead's answers, so they are coarser than a native lead's.

The answers are then built like a System One lead's: `{"type":"noul","noul":p_yes}`, `{"type":"choice","choice",...}`,
`{"type":"score","score":expected,...}`, with `usage` summed over the answered calls.

**A failed question.** A question whose call fails (an unreadable answer, an error status, a transport failure, or a
response over the limit) gets no entry in `answers` and none in `understudy.probabilities`. It is listed in a top-level
`errors` object instead, and the other questions are answered as usual:

```json
{
  "model": "example-chat-model",
  "answers": {"urgent": {"type": "noul", "noul": 0.9}},
  "errors": {"queue": {"type": "bad_gateway", "status": 502, "message": "the chat lead's answer was unusable: no JSON in the reply: ..."}},
  "usage": {"input_tokens": 40, "cached_input_tokens": 0, "output_tokens": 6},
  "understudy": {"adapter": "chat", "probabilities": {"urgent": "fixed"}}
}
```

| failure | `type` | `status` | `message` |
|---|---|---|---|
| a 2xx with no readable answer, or one outside the options | `bad_gateway` | 502 | why the answer was unusable |
| a non-2xx status from the chat endpoint | `upstream_error` | the endpoint's status | the endpoint's error body |
| no response (connection, reset) | `upstream_unreachable` | 502 (504 on a timeout) | the transport error |
| a response over the limit | `upstream_response_too_large` | 502 | the limit |

`status` is the status the request would have had if that question were its only one. Messages are cut to 1,000
characters. `errors` is absent when every question was answered. When **every** question fails, there is no System One
response: the request fails with the first question's error (in request order), as described under **In `serve`** below.
A question that is not a valid System One question fails the whole request. The CLI leads (`judge`, `train`) retry only
the questions that failed (408, 429, 5xx, transport, and unreadable answers); any other failure, or a question still
failing after the last attempt, fails that lead call.

**In `serve`.** A route with `kind = "chat"` (or `--chat-route`) keeps the drop-in contract: callers still send System One and get
System One back, whether the request is forwarded, audited, or raced. A forward is not byte-exact there (the body is the adapter's)
and carries `understudy.adapter`. When some questions are answered and others fail, the response is a 200 with the answers and
an `errors` entry per failed question (above). Understudy learns from the answered questions only; a failed question gets no
example and no local answer is made up for it. When every question fails, the first question's failure is the response: a chat
endpoint's error status and body are relayed unchanged (a 429 stays a 429, with its `Retry-After`), and a reply with no readable
answer is a 502 `bad_gateway`. At most 8 questions of one request run at once, and a chat response over `--max-response-mib` is a 502 `upstream_response_too_large`, as for a System One route.

### Decisions lead adapter

A Decisions route (a `kind = "decisions"` lead, `--decisions-route`, or a route URL ending in `/decisions`) takes native
OpenAI Decisions requests on `POST /v1/decisions`. The request bytes go to the lead unchanged and the lead's response comes back
unchanged. For learning, the request is read as System One: `predicate` is `noul`, `choice` with `choices` is `choice`,
`score` with `levels` is `score`, and `input` becomes the state; the ordered answers are read back by question (`refusal`
answers teach nothing). A request whose questions have all graduated is answered locally in the Decisions shape: an ordered
`answers` array (`probability` for a predicate, `probabilities: [{value, probability}]` for a choice or score), zero `usage`, and
`x-understudy: local`. An `input_image` part makes a request (or, in a question's instructions, that question) opaque:
forwarded and never learned. A Decisions request to a System One route, or a System One request to a Decisions route, is a 400
`invalid_request`. The mapping, the state rules, and the limitations are in [OpenAI Decisions](leads/openai-decisions.md).

#### Decisions wire contract

Request fields. Every field goes to the lead as part of the original bytes; the columns say what else reads it.

| request field | read for learning | used by a local answer |
|---|---|---|
| `model` | routes the request; part of the namespace | echoed as `model` |
| `input` | the state ([rules](leads/openai-decisions.md#request-handling)); an `input_image` part or an unknown item or part type makes every question opaque | the state the learners predict from |
| `questions[].type` | `predicate`, `choice`, or `score`; any other type is opaque | the answer's `type` |
| `questions[].name` | the question's key; an unnamed question is `#<index>` | the answer's `name` (`null` when unnamed) |
| `questions[].instructions` | part of the question, so part of the learner's identity | not echoed |
| `questions[].choices[]` `value`, `description` | the criteria; a value must be a string or a boolean, and unique | `choice` and `probabilities[].value`, typed as sent |
| `questions[].levels[]` `label`, `description` | the criteria; classes `"0"` to `"k-1"` | `probabilities[].value` (the index) and `label` |
| `prompt_cache_key`, `prompt_cache_options`, `safety_identifier`, any other field | ignored | ignored |

Request headers.

| request header | what happens |
|---|---|
| `Authorization` | forwarded, unless the route has its own key, which replaces it; on a route without one it is the caller identity for the [caller check](security.md#local-answers-and-caller-credentials) |
| `X-Understudy-Key` | checked by `--require-key-env`; never forwarded (nor an `Authorization` that carried the listener key) |
| `Content-Encoding` | forwarded with the original bytes; a decoded copy is read |
| hop-by-hop headers (RFC 9110 7.6.1, and those `Connection` names), `Host`, `Content-Length`, and `Expect` | not forwarded |
| any other header | forwarded; `Content-Type: application/json` and `Accept-Encoding: identity` are added when absent |

Response fields. A lead response's status, end-to-end headers (every value, including `Retry-After`, `x-request-id`, and
`x-ratelimit-*`), and body bytes are relayed unchanged, with `x-understudy: lead` added; only a 2xx is read for learning.

| response field | read for learning (2xx only) | in a local answer |
|---|---|---|
| `model` | not read | the request's `model` |
| `answers[]` | matched to questions by position when there is one per question carrying that question's `name`, else by name; an unmatched question teaches nothing | one per question, in question order |
| `answers[].type` | must be the question's type; `refusal` or another type teaches nothing for that question | the question's type; never `refusal` |
| `answers[].probability` (predicate) | the `noul` probability; a number in [0, 1] | the probability, at four decimals |
| `answers[].choice` | must be one of the question's values | the predicted value, typed as in the request |
| `answers[].probabilities` (choice) | the distribution when it lists every value, each with a number in [0, 1] (a number outside it voids the answer); without a complete list only `choice` is read | one per value, in `choices` order, summing to 1 at four decimals |
| `answers[].probabilities` (score) | the distribution when it lists every level index, each with a number in [0, 1] (a number outside it voids the answer) | one per level, with `value` and `label`, summing to 1 at four decimals |
| `answers[].score` | read only without a complete list: the nearest level, when the score is in [0, k-1] | the expected level index, at four decimals |
| `answers[].confidence` | not read | the top probability (choice and score) |
| `usage.input_tokens`, `usage.input_tokens_details.cached_tokens`, `usage.output_tokens` | the capture log's `usage` | zeros, with `input_tokens_details`, `output_tokens_details`, and `total_tokens` |
| any other field | not read | absent |

A local answer's headers are `Content-Type: application/json` and `x-understudy: local`.

#### Decisions errors

The rules of [error passthrough](#error-passthrough) apply. Per error class, through `shadow`, `serve`, and `race`:

| lead response | the caller gets | learned |
|---|---|---|
| 400, 403, 404, 422 (for example a choice with one option) | the status, headers, and body unchanged, `x-understudy: lead`; never retried | nothing |
| 401, or 403, on a route without its own key | the same; the caller's credentials are revoked, so it gets no local answer until the lead accepts them again | nothing |
| 429 | unchanged, with `Retry-After` and any `x-ratelimit-*` headers; never retried | nothing |
| 5xx | unchanged | nothing |
| 2xx with `refusal` answers | unchanged | nothing for the refused questions; the others learn |
| 2xx answering some questions | unchanged | the answered questions only; a request with an unanswered question is not answered locally until that question graduates |
| 2xx that is not a Decisions response: not JSON, truncated JSON, no `answers` array (an `answers` object included), or an error body | unchanged | nothing |
| 2xx with an unusable answer: a value of the wrong type, a probability outside [0, 1], a choice the question does not list, a score outside its levels | unchanged | nothing for that question |
| a body that ends before its `Content-Length`, or a reset connection | 502 `upstream_unreachable`, `x-understudy: error` | nothing |
| no response within `--timeout-secs` | 504 `upstream_unreachable` | nothing |
| a body over `--max-response-mib` | 502 `upstream_response_too_large` | nothing |

An audit of a local answer (`serve`) reads the lead's answer by the same rules: an error or an unusable answer teaches and
audits nothing, and the caller already has the local answer. An audit's 401 or 403 revokes the caller at once, as one on a
forwarded request does ([security](security.md#local-answers-and-caller-credentials)). The tests are in `tests/it/decisions.rs`, with the recorded bodies in
`tests/it/fixtures/decisions/`.

#### Decisions providers

| provider | endpoint | verified | result |
|---|---|---|---|
| OpenAI | `https://api.openai.com/v1/decisions`, model `gpt-6-luna` | 2026-12-01, through `serve --mode shadow` (v0.3.0) | works: one predicate, choice, and score request was relayed and all three answers were learned |
| Fireworks | `https://api.fireworks.ai/inference/v1/decisions`, model `accounts/fireworks/models/rune` | 2026-12-01, directly and through `serve --mode shadow` | works for text input in user messages: the same response shape; validation errors are 422 with a different body; `developer` messages and `input_json` parts are refused |

The details, and what each provider refuses, are in [OpenAI Decisions](leads/openai-decisions.md#providers).

## Request and response

The request is exactly what the lead takes:

```json
{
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
}
```

```bash
curl -s -i http://127.0.0.1:8787/v1/systemone \
  -H 'content-type: application/json' \
  -d @request.json
```

The response, when the lead answers:

```http
HTTP/1.1 200 OK
content-type: application/json
x-understudy: lead

{"model":"jev-latest","answers":{"urgent":{"type":"noul","noul":0.97}},"usage":{"input_tokens":412,"cached_input_tokens":0,"output_tokens":9}}
```

The body is the lead's bytes, unchanged. The shapes below are as the leads return them.

A request body sent with `Content-Encoding: zstd` (the TypeSafe SDK does this for states of 1 KiB or more) is decoded to be read, and goes to the lead as it was sent.

## Question types

A question is `{"type", "instructions", "criteria"}`. There is no `bool` type: a yes/no decision is a `noul` question.

### noul (yes/no)

`criteria` is `{"true": "...", "false": "..."}`. The answer is `{"type":"noul","noul": p_yes}`, with `p_yes` in `[0, 1]`.

```json
{"type": "noul", "instructions": "Does this passage mention a refund?",
 "criteria": {"true": "the passage says a refund is offered or given", "false": "it does not"}}
```
```json
{"type": "noul", "noul": 0.9671}
```

### choice (one of several options)

`criteria` is an object `{option: description, ...}`. The answer names the chosen option, with probabilities and a
confidence (the highest probability).

```json
{"type": "choice", "instructions": "Which queue should this ticket go to?",
 "criteria": {"billing": "charges, refunds, invoices", "bug": "something is broken", "howto": "how do I do X"}}
```
```json
{"type": "choice", "choice": "billing", "confidence": 0.8123,
 "probabilities": {"billing": 0.8123, "bug": 0.1102, "howto": 0.0775}}
```

### score (ordered levels)

`criteria` is an **ordered array** of level descriptions. The answer gives the expected level, the probabilities per
level index and a confidence.

```json
{"type": "score", "instructions": "How polite is this reply?",
 "criteria": ["rude", "curt", "neutral", "warm"]}
```
```json
{"type": "score", "score": 2.31, "confidence": 0.58,
 "probabilities": {"0": 0.02, "1": 0.12, "2": 0.58, "3": 0.28}}
```

A lead answer that is a bare `{"choice": "billing"}` (no probabilities) teaches as the label `billing`. An answer that does not
parse teaches nothing.

## Multiple questions per request

Questions share one state. The answers keep the names the caller used:

```bash
curl -s http://127.0.0.1:8787/v1/systemone -H 'content-type: application/json' -d '{
  "model": "jev-latest",
  "questions": {
    "urgent": {"type": "noul", "instructions": "Is this support ticket urgent?",
               "criteria": {"true": "cannot work or loses money", "false": "can wait"}},
    "queue":  {"type": "choice", "instructions": "Which queue should this ticket go to?",
               "criteria": {"billing": "charges and refunds", "bug": "something is broken"}}
  },
  "state": {"subject": "Charged twice", "body": "My card was charged two times for May."}
}'
```

```json
{"model":"jev-latest",
 "answers":{"urgent":{"type":"noul","noul":0.12},
            "queue":{"type":"choice","choice":"billing","confidence":0.94,
                     "probabilities":{"billing":0.94,"bug":0.06}}},
 "usage":{"input_tokens":530,"cached_input_tokens":0,"output_tokens":21}}
```

- A learner is identified by the question **spec** (type, instructions, criteria), not its name. Identical specs under
  different names, even in one request, share one learner.
- In `serve` mode the request is answered locally only if **every** question may be. One question still learning
  forwards the whole request.
- A question the learners cannot parse (an unknown `type`) is opaque: forwarded as is, never learned, and any request
  containing one is forwarded whole.

## Local versus lead responses

Every response carries an `x-understudy` header:

| value | meaning |
|---|---|
| `lead` | forwarded to the lead; its response, byte for byte |
| `local` | answered by the understudent (also `/healthz` and `/status`) |
| `error` | the proxy's own error (bad request, unknown model, upstream unreachable) |

A local answer in `serve` mode:

```http
HTTP/1.1 200 OK
content-type: application/json
x-understudy: local

{"model":"jev-latest","answers":{"urgent":{"type":"noul","noul":0.0412}},"usage":{"input_tokens":0,"cached_input_tokens":0,"output_tokens":0}}
```

- `model` is the request's model, and `answers` keys equal the submitted names.
- `usage` is all zeros: nothing was spent upstream.
- Probabilities are rounded to four decimals and apportioned so they sum to exactly 1 at that precision; the
  choice and its confidence come from the printed probabilities.
- About one local answer in ten (`--audit-rate`) is also sent to the lead in the background to audit the understudent. Those
  calls cost the lead's price; nothing else does.

## Error passthrough

Upstream errors are never turned into 200s and never retried by the proxy. The exception is a [chat route](#chat-lead-adapter)
request where some questions were answered: it is a 200 whose `errors` object lists the questions that failed.

| status | what happens |
|---|---|
| 400 (for example `max_tokens_exceeded`), 402 (billing), 413, 422 | the lead's status, body and headers, unchanged, `x-understudy: lead` |
| 429, 503 | unchanged, including `Retry-After` in either form (delta-seconds or an HTTP date) |
| other 5xx, a malformed JSON body | unchanged |
| 502, `upstream_unreachable` | a transport failure (connection refused, reset); `x-understudy: error`; callers should treat it as retryable |
| 504, `upstream_unreachable` | the upstream timed out (`--timeout-secs`, default 120) |
| 502, `upstream_response_too_large` | the upstream response was over `--max-response-mib` (default 256); never truncated |
| 400, `invalid_request` | the body is not a JSON object with a string `model`, a Decisions request went to a System One route (or a System One request to a Decisions route), the `--tenant-header` header appears more than once, or it is missing under `--require-tenant` |
| 400, `unknown_model` | no route matches the model |
| 404, `not_found` | any path other than `POST /v1/systemone` (alias `/systemone`), `POST /v1/decisions` (alias `/decisions`), `GET /healthz`, `GET /status`, and `GET /metrics`; nothing is forwarded |
| 400/408/413/431/501/505, `bad_request` | the request's own HTTP framing was refused (see [limits](#limits)) |
| 503, `too_many_connections` | over `--max-conns`; carries `Retry-After: 1` |

The proxy's own errors have the shape:

```json
{"error": {"type": "unknown_model", "message": "no upstream is configured for model \"gpt-x\""}}
```

The upstream response bytes are relayed raw: no decompression, `Content-Encoding` kept, every value of a repeated header
kept, and the `Connection`-nominated headers dropped. A caller's `Accept-Encoding` goes upstream (without one, Understudy
asks for `identity`). An encoded response (`gzip`, `x-gzip`, `deflate`, or `zstd`) reaches the caller as it came, and
Understudy learns from a decoded copy, held to `--max-response-mib`. A response in any other coding (`br`, for example) is
relayed and not learned from; the capture line says why. The caller's end-to-end request headers (`Idempotency-Key`,
`Accept`, correlation ids) go upstream; only hop-by-hop ones, `Host`, and `Content-Length` do not.

## Modes and serve options

| `--mode` | behavior |
|---|---|
| `forward` | pass-through plus the capture log; nothing is learned |
| `shadow` | watch only: forward everything, learn, log what the understudent would answer; never answers locally |
| `serve` (default) | forward until a question graduates, then answer locally when every question in the request has graduated and is eligible; else forward as in shadow |
| `race` | call the lead immediately and compute the local answer beside it; the first usable result is returned (a local answer, or the lead's response), and the lead's response is never returned after a local answer, only audited |

`race` is the latency-first mode. A forwarded request is the lead's own latency (the lead call starts before any feature is
computed, so Understudy adds what shadow adds, about 0.3 ms), and a graduated, confident request is answered at local
speed while the lead call finishes in the background as an audit. The price is that **every** request reaches the lead,
so no lead calls are saved: race buys latency, and `serve` is the mode that saves lead calls (see
[Cost at scale](benchmarks.md#cost-at-scale)). A lead error after a local
answer went out is only logged; with no local answer, errors pass through unchanged.

### serve options

| flag | default | meaning |
|---|---|---|
| `--lead-url URL` | none | a catch-all lead for any model (the route is named `lead`): System One, or OpenAI Decisions when the URL path ends in `/decisions`; the caller's `Authorization` goes to it unless `--route-key-env lead=VAR` is set |
| `--route`, `--chat-route`, `--clef-route`, `--decisions-route`, `--route-key-env`, `--no-default-routes` | none | more routes, and their keys ([above](#running)) |
| `--bind` | `127.0.0.1:8787` | listen address |
| `--mode` | `serve` | `forward`, `shadow`, `serve`, or `race` (above) |
| `--snapshot-dir DIR` | `understudy-snapshots` | persist each namespace's learners under `DIR/<upstream>__<model>-<hash>`; at startup, each snapshot whose recorded route, model, upstream, and route configuration match the current routes is loaded in the background (up to `--max-namespaces`), so in `serve` mode its graduated questions are answered locally even while the lead is down; any other loads on the model's first successful lead response |
| `--no-snapshots` | off | keep learning in memory only (with `--no-capture` and `--no-model-download`, `serve` writes nothing to disk) |
| `--understudent` | `auto` | the design; `auto` starts with the model-free ones and adds the encoder designs when the model is ready |
| `--no-model-download` | off | never fetch the embedding model in the background (`auto` then keeps to the model-free designs until `understudy model fetch`) |
| `--capture FILE` / `--no-capture` | `understudy-capture.jsonl` | the capture log |
| `--capture-bodies` | off | put full request and response bodies in the log (mind what states contain) |
| `--capture-max-mib N` | off | rotate the capture log before a record would take it past N MiB ([capture log](#capture-log)) |
| `--capture-keep K` | 5 | with `--capture-max-mib`, rotated segments kept (`FILE.1` to `FILE.K`); 0 keeps none |
| `--tiers`, `--candidates`, `--target`, `--minority`, `--audit-rate`, `--min-examples`, ... | as `understudy judge` | the learning configuration ([graduation](graduation.md)) |
| `--audit-rate` | 0.1 | share of local answers also audited by the lead |
| `--max-audits` | 4 | concurrent background audit calls (extra ones are skipped) |
| `--race-max-inflight` | 64 | `race`: most lead calls in flight at once; past it a request behaves as in `serve` for that request |
| `--prefer-fast EPS` | off | `--understudent auto`: serve the cheapest graduating candidate (by a deterministic cost model) whose coverage is within EPS of the best ([auto](understudents/auto.md#prefer-fast)) |
| `--eval-labels FILE` | off | `--understudent auto`: a labeled evaluation set (JSONL `{"state_sha", "question", "truth"}`, with `question` the spec hash); a candidate whose accuracy on its labeled rows is below the lead's by more than `--eval-margin` (default 0.01, 1 point) is vetoed, once it has `--eval-min-rows` (default 50) of them ([auto](understudents/auto.md#labeled-evaluation-set)) |
| `--local-wait-ms` | 5 | how long a request waits for a busy namespace before it is forwarded |
| `--queue` | 1024 | learning queue per namespace; when full jobs are dropped and counted |
| `--save-every` | 200 | save snapshots every N learned requests (also when idle, and at shutdown on `SIGTERM` or `SIGINT`; `SIGHUP` reopens the capture log and re-reads `--question-policy` instead) |
| `--timeout-secs` | 120 | upstream request timeout |
| `--max-conns` | 512 | concurrent connections (a thread each); more get a 503 |
| `--max-body-mib` | 64 | largest request body |
| `--max-response-mib` | 256 | largest upstream response relayed |
| `--max-namespaces` | 16 | namespaces (a worker and snapshot each); beyond it forward-only |
| `--max-learners` | 256 | learners per namespace; beyond it a new spec is forwarded and never learned (it also bounds the per-question series of [`GET /metrics`](#metrics)) |
| `--read-deadline-secs` | 60 | total time to receive one request |
| `--write-timeout-secs` | 30 | total time for the client to take a response |
| `--require-key-env VAR` | off | require the listener key in `$VAR` on every request but `GET /healthz`, as `X-Understudy-Key: KEY` or `Authorization: Bearer KEY`; others get a 401 ([security](security.md#listener)) |
| `--caller-check-secs` | 600 | on a route without its own key, answer a caller locally only if the lead accepted its `Authorization` for the same model and tenant within this many seconds; a 401 or 403 from any lead call for the caller revokes it ([security](security.md#local-answers-and-caller-credentials)) |
| `--no-caller-check` | off | answer every caller locally on every route |
| `--tenant-header NAME` | off | keep tenants apart: each value of this request header gets its own namespace, learners, and snapshot (requests without it share one, and a request with it more than once is a 400); without it, all callers of a route and model share learners ([how it works](how-it-works.md#namespaces-and-learners), [security](security.md#tenants)) |
| `--require-tenant` | off | with `--tenant-header`, refuse a request without the header (400) instead of giving it the shared namespace |
| `--question-policy FILE` | off | per-question rules, `approve\|forward [MODEL] SPEC_HASH` per line: `forward` keeps a question from local answers, `approve` allows it; re-read when the file changes ([production pilot](production-pilot.md#per-question-rollback)) |
| `--require-approval` | off | with `--question-policy`, answer locally only approved questions |

A request header `x-understudy-group: G` makes the request's examples group `G` for cross-validation, so one game or
conversation is never split across folds.

## Health and status

```bash
curl -s http://127.0.0.1:8787/healthz
```
```
ok
```

`/healthz` answers `200 ok` while every namespace can learn. A namespace that can never learn (its saved snapshot belongs to a
different upstream, the flags differ from its snapshot, or the snapshot needs a missing model) makes it a `503`, with a
plain-text body that names each such namespace's route and model:

```
unhealthy: 1 namespace(s) cannot learn (route jev model jev-latest); GET /status shows each error
```

That namespace still forwards every request to its lead. `/healthz` needs no listener key, so the error text is only in
`/status`.

```bash
curl -s http://127.0.0.1:8787/status
```
```json
{
  "mode": "serve",
  "requests": 1840, "local": 612, "lead": 1228,
  "upstream_errors": 0, "rejected": 1,
  "learn_queued": 1228, "learn_dropped": 0, "learned": 1228, "learn_errors": 0,
  "audits": 58, "audits_skipped": 0, "local_busy": 2,
  "namespaces_refused": 0, "learners_refused": 0, "post_dropped": 0, "response_too_large": 0,
  "unauthorized": 0, "local_unverified": 3, "policy_forwarded": 0, "snapshot_errors": 0, "question_policy": null,
  "namespaces": [
    {
      "namespace": "jev__jev-latest-3fa1c2",
      "route": "jev", "model": "jev-latest",
      "error": null, "pending": 0, "fit_version": 14,
      "learners": [
        {"spec_hash": "c909de5a3f108856", "state": "graduated", "examples": 421, "type": "noul",
         "labels": {"supplied": false, "note": "no labeled evaluation set (--eval-labels): auto chooses among the candidates by agreement with the lead alone"}},
        {"spec_hash": "5be1a0e47d92c310", "state": "learning",  "examples": 87,  "type": "choice",
         "labels": {"supplied": false, "note": "no labeled evaluation set (--eval-labels): auto chooses among the candidates by agreement with the lead alone"}}
      ]
    }
  ]
}
```

A learner's `state` is `learning`, `graduated`, `demoted`, or `lead_only`. `labels` (`auto` only, null otherwise) says
whether a labeled evaluation set was supplied; with `--eval-labels` it holds the file, `margin`, `min_rows`, the question's
usable labels (`labeled_states`), and after a refit the labeled examples in the training window (`in_window`) and the
vetoed candidates (`vetoed`) ([auto](understudents/auto.md#labeled-evaluation-set)). A namespace whose saved snapshot belongs to a
different upstream, or that cannot be built for another reason, shows a clear `error`, forwards everything, and makes
`/healthz` a 503. `learners` is the namespace's learners as of its worker's last job, refit, or upgrade, cached so that
`/status` never waits for the worker (it is `null` until the namespace's learners are built, for example while a snapshot
loads). Before v0.4.0 it was the string `"busy"` while the worker held the namespace. `understudy status --snapshot DIR` prints each learner's mode, threshold, readout, cross-validated
agreement and coverage, and audit window from a saved snapshot, without loading the model.

## Metrics

`GET /metrics` serves the same counters as `/status`, plus latency histograms and per-question series, in the Prometheus
text exposition format (`Content-Type: text/plain; version=0.0.4; charset=utf-8`). Like `/status`, it needs the listener key
when `--require-key-env` is set; give the scraper the key as a bearer token:

```yaml
scrape_configs:
  - job_name: understudy
    authorization:
      credentials_file: /etc/prometheus/understudy-key
    static_configs:
      - targets: ["127.0.0.1:8787"]
```

The page is rendered from atomic counters and each namespace's cached learner view. It never takes a namespace's learner
lock, so a scrape neither waits for a refit nor slows a request, and it never drops a namespace that is busy.

| metric | type | labels | meaning |
|---|---|---|---|
| `understudy_info` | gauge | `version`, `mode` | 1 |
| `understudy_requests_total`, `understudy_local_total`, `understudy_lead_total` | counter | | `requests`, `local`, and `lead` of `/status` |
| `understudy_upstream_errors_total`, `understudy_rejected_total`, `understudy_response_too_large_total`, `understudy_unauthorized_total` | counter | | as in `/status` |
| `understudy_learn_queued_total`, `understudy_learned_total`, `understudy_learn_dropped_total`, `understudy_learn_errors_total`, `understudy_post_dropped_total` | counter | | `learn_queued`, `learned`, `learn_dropped`, `learn_errors`, and `post_dropped` |
| `understudy_audits_total`, `understudy_audits_skipped_total` | counter | | background audits started and skipped (`--max-audits`) |
| `understudy_race_local_total`, `understudy_race_lead_total`, `understudy_race_capped_total` | counter | | `race` mode |
| `understudy_local_busy_total`, `understudy_local_unverified_total`, `understudy_namespaces_refused_total`, `understudy_learners_refused_total` | counter | | as in `/status` |
| `understudy_demotions_total` | counter | | learners that entered `demoted` |
| `understudy_snapshot_errors_total` | counter | | snapshot saves that failed (`snapshot_errors`); each is retried at the next save point |
| `understudy_race_inflight`, `understudy_audits_inflight`, `understudy_namespaces` | gauge | | lead calls and audits in flight; namespaces |
| `understudy_request_duration_seconds` | histogram | `routed` | time to the response of every request answered `local` or by the `lead` (upstream errors included) |
| `understudy_namespace_error`, `understudy_namespace_pending`, `understudy_namespace_fit_version` | gauge | ns | 1 when the namespace cannot learn; queued jobs; `fit_version` |
| `understudy_learners` | gauge | ns, `state` | learners per state (`learning`, `graduated`, `demoted`, `lead_only`) |
| `understudy_question_info` | gauge | ns, `question`, `name`, `type` | 1 per question: the name it was first submitted under, and its type |
| `understudy_question_state` | gauge | ns, `question`, `state` | 1 for the learner's current state, 0 for the other three |
| `understudy_question_examples` | gauge | ns, `question` | examples the learner holds |
| `understudy_question_requests_total` | counter | ns, `question`, `routed` | requests that carried the question, by who answered (`local`, `lead`) |
| `understudy_question_audits_total` | counter | ns, `question`, `result` | background audits of local answers: `agree` and `disagree` entered the demotion window; `not_counted` did not (the fit changed after serving) |
| `understudy_question_demotions_total` | counter | ns, `question` | times the learner entered `demoted` |
| `understudy_question_request_duration_seconds` | histogram | ns, `question`, `routed` | time to the response of the requests that carried the question |

"ns" is the namespace labels `route`, `model`, and `tenant`. `tenant` is the 16-hex hash of the `--tenant-header` value
(the value itself is never exported), and empty without one. `question` is the question's spec hash, as in `/status` and the
capture log. The histograms' buckets are 0.5, 1, 2.5, 5, 10, 25, 50, 100, 250, and 500 ms, and 1, 2.5, 5, 10, 30, and 60 s.
A request with several questions counts once under each, with its whole latency. Coverage per question is
`understudy_question_requests_total{routed="local"}` over the sum of both `routed` values:

```promql
sum by (route, model, question) (rate(understudy_question_requests_total{routed="local"}[1h]))
  / sum by (route, model, question) (rate(understudy_question_requests_total[1h]))
histogram_quantile(0.99, sum by (le, routed) (rate(understudy_request_duration_seconds_bucket[5m])))
```

Per-question counters are recorded after the response goes out, with the capture line: a request whose post-response work
was dropped (`understudy_post_dropped_total`) is in the totals but not under its questions. Opaque questions (a type the
learners do not parse) have no series. The question and learner families are per namespace and bounded:
a namespace tracks at most `--max-learners` questions, and there are at most `--max-namespaces` namespaces (with
`--tenant-header`, one per tenant, route, and model), so the per-question series number at most
`--max-namespaces` x `--max-learners` x 50 (38 of them histogram series). At the defaults (16 and 256) that is about
205,000; lower both on a deployment with many tenants or questions. `understudy_question_state` and
`understudy_question_examples` cover the learners in the cached view; the other question families cover the questions seen
in requests or audits.

## Capture log

`--capture` writes JSONL, one line per request, plus `kind: "audit"` lines for background audits. A request refused before any
lead call (no listener key, an unknown path or model, a body without a string `model`, a tenant header problem) gets a
`kind: "rejected"` line instead, with its `path`, `status`, `error` (the error type it was answered with), `message`, and
`model` when known; its headers and body are never logged. A request whose post-response work was dropped (`post_dropped`)
has no line, and the log says so: before its next record (and at shutdown) it writes
`{"ts": ..., "kind": "dropped", "requests": N, "reason": ...}`, where N counts the requests since the last such record. So
`request` and `rejected` lines plus the `requests` of `dropped` records account for every request. A shadow-mode line:

```json
{"ts":"2026-11-02T14:03:21.482Z","kind":"request","model":"jev-latest","upstream":"jev","mode":"shadow",
 "request_bytes":612,"routed":"lead","latency_ms":418.2,"upstream_ms":417.9,"status":200,
 "usage":{"input_tokens":412,"cached_input_tokens":0,"output_tokens":9},
 "state_sha":"9d0c...","learning":"learned","refits":[],
 "questions":[{"name":"urgent","spec_hash":"c909de5a3f108856","type":"noul","opaque":false,
   "lead":"true",
   "understudent":{"label":"true","probs":{"false":0.04,"true":0.96},"eligible":true,"novel":false,
                 "demoted":false,"would_answer_local":true,"mode":"symmetric","readout":"keywords"},
   "agree":true,"learner_state":"graduated","examples":421}]}
```

| field | meaning |
|---|---|
| `ts`, `kind`, `model`, `upstream`, `mode` | when, `request`, `audit`, `rejected`, or `dropped` (above), which route and mode |
| `routed` | `local` or `lead` |
| `race_id`, `local_ms`, `lead_ms` | `race` mode: a request id shared with its audit line, the local computation's time (null if the lead answered first) and the lead call's time (null on a local line) |
| `status` | the status the caller received |
| `latency_ms` | time to the response; `upstream_ms` is the upstream's share (null for local) |
| `usage` | the upstream's usage, zeros for local |
| `request_bytes`, `state_sha` | request size and a hash of the state (for a Decisions request, the state its `input` maps to) |
| `api` | `decisions` on a request line of a Decisions route (absent for System One) |
| `learning` | `learned`, `dropped`, or why not (for example `not learned: the lead did not answer 2xx`, `forward-only: --max-namespaces reached`) |
| `refits` | any refits this request triggered: question, seconds, `n`, `mode`, `cv_agreement`, `cv_coverage` |
| `questions[]` | per question: `name`, `spec_hash`, `type`, `opaque`, `lead` (the lead's option), `understudent` (its `label`, `probs`, `eligible`, `novel`, `demoted`, `would_answer_local`, `mode`, `readout`), `agree`, `learner_state`, `examples` |
| `kind: "audit"`, `race_id` | `race` mode, after a local answer: the lead's late response, with `lead_ms` and per question `served`, `lead`, and `agree` (the audit's agreement) |
| `served` | on audits: the label that was served, the version of that question's fits when it served (`fit_version`), and whether the audit was counted (`stale` when that question refit, or the encoder designs joined, before the lead answered; a refit of another question does not make it stale) |
| `group` | present when `x-understudy-group` was sent |
| `request`, `response` | the parsed bodies, only with `--capture-bodies` (a Decisions request and response as sent and received) |

### Rotation

The capture log grows by one record per request and per audit: at 1 KiB per record, a million calls add about 1 GiB
(much more with `--capture-bodies`). Two ways bound it, and each keeps every record whole and every file `0600`.

- **Built in.** `--capture-max-mib N` rotates before a record would take the active file past N MiB: `FILE.(K-1)`
  becomes `FILE.K`, ..., `FILE` becomes `FILE.1`, and a new `FILE` starts. `--capture-keep K` (default 5) bounds the
  rotated segments; at each rotation `FILE.K` is overwritten and any `FILE.n` with n over K is removed, so at most
  N x (K + 1) MiB is on disk. A record is never split: a single record larger than N MiB goes whole into a segment of its
  own. Rotation happens under the lock that writes each record, so no record is lost while requests are being served.
- **External, with `SIGHUP`.** `SIGHUP` makes `serve` close the capture log and open its path again (creating it `0600`),
  and keep serving. Until the signal, records go to the file it has open, renamed or not, so a rename-then-HUP rotation
  (logrotate's default) loses nothing. `copytruncate` is not needed and can lose the records written between the copy and
  the truncation.

```
# /etc/logrotate.d/understudy
/var/lib/understudy/understudy-capture.jsonl {
    daily
    rotate 14
    compress
    delaycompress
    missingok
    notifempty
    create 0600 understudy understudy
    postrotate
        systemctl kill -s HUP understudy.service
    endscript
}
```

Use one or the other for a given file: built-in rotation numbers its segments `FILE.1`, `FILE.2`, and so on, the names
logrotate also uses. A rotated segment's records are in the order they were written; `ts` orders them.

## Limits

- **Namespaces and learners.** A namespace (route + model + upstream URL + route-config hash) is created by a 2xx upstream
  answer with an `answers` object for that model, or at startup from a matching snapshot. A learner is created the first
  time the lead answers its question readably in a 2xx response, so failed calls and partial answers take none of
  `--max-learners`. `--max-namespaces` and `--max-learners` cap them; beyond a cap a request is
  forward-only and counted (`namespaces_refused`, `learners_refused`).
- **Queues.** The learning queue is bounded per namespace (`--queue`) and drops when full (`learn_dropped`); post-response work
  that finds its queue full is dropped and counted (`post_dropped`), never run on the connection thread. Dropping loses a
  training example and the request's capture line (noted by a `kind: "dropped"` record), never a response.
- **Snapshot saves are retried.** A save that fails (a full disk, say) leaves the namespace unsaved, and the next save point
  (`--save-every`, the two-second idle tick, shutdown) tries again; `snapshot_errors` counts the failures. The error is printed
  when saving starts to fail and when it recovers, and again if the shutdown save fails, since what was learned after the last
  good save is then lost.
- **HTTP framing is strict.** Duplicate or conflicting `Content-Length`, `Transfer-Encoding` together with `Content-Length`, any
  coding but `chunked`, bare line feeds, and a chunk not followed by CRLF are errors that close the connection. More than 32
  trailers are refused. A request has `--read-deadline-secs` in total to arrive and a response `--write-timeout-secs` to be
  taken. 204 carries no `Content-Length`; 304 keeps the upstream's.
- **A busy namespace forwards.** In `serve` mode, if the worker holds the namespace longer than `--local-wait-ms`, the
  request is forwarded (`local_busy`). Refits and snapshot saves run without holding it, so this is rare.
- **Never point a live production caller at it** until it has run in `--mode shadow` and its capture log agrees with the lead ([production pilot](production-pilot.md)).
