# OpenAI Decisions API

**STATUS: available.** `understudy serve` takes native Decisions requests on `POST /v1/decisions`, forwards them to the
Decisions endpoint unchanged, learns from the ordered answers, and answers graduated requests locally in the Decisions shape.
Tested against a fake endpoint in `tests/it/decisions.rs`, with response fixtures recorded from the real API on 2026-12-01.

OpenAI's [guide](https://developers.openai.com/api/docs/guides/decisions.md) and
[reference](https://developers.openai.com/api/reference/resources/decisions/methods/create) describe the API:
`POST https://api.openai.com/v1/decisions`, model `gpt-6-luna` (the only one), `Authorization: Bearer`. Fireworks documents an
OpenAI-shaped `/inference/v1/decisions` too; any lead URL whose path ends in `/decisions` gets the same adapter.

## Caller

Use a separate OpenAI client for decision calls, with `base_url` set in code:

```python
from openai import OpenAI

decisions = OpenAI(base_url="http://127.0.0.1:8787/v1")   # used only for decisions.create
decision = decisions.decisions.create(
    model="gpt-6-luna",
    input="The checkout page has returned an error for every customer since 9am.",
    questions=[{"type": "predicate", "name": "urgent", "instructions": "Is this support ticket urgent?"}],
)
```

**Do not set `OPENAI_BASE_URL`: that would send chat, embeddings, images, and every other OpenAI call through Understudy too.**
Understudy answers only `/v1/decisions` (and `/v1/systemone`); any other path is a 404 and is not forwarded.

## Serve command

```bash
export OPENAI_API_KEY=...
understudy serve --lead-url https://api.openai.com/v1/decisions --route-key-env '*=OPENAI_API_KEY' --mode shadow
```

A route is a Decisions route when its URL's path ends in `/decisions` (`--lead-url`, `--route MODEL=URL`, or a `systemone`
lead in the config file), when it is a `kind = "decisions"` lead, or when it comes from `--decisions-route MODEL=URL`:

```toml
[leads.openai]
kind = "decisions"
url = "https://api.openai.com/v1/decisions"
model = "gpt-6-luna"
key_env = "OPENAI_API_KEY"
```

Without a route key, the caller's own `Authorization` is forwarded, and the caller check applies as for any route
([security](../security.md#local-answers-and-caller-credentials)). Drop `--mode shadow` to answer graduated requests locally.

## Request handling

The caller's request bytes, end-to-end headers, and `Content-Encoding` go to the lead unchanged, and the lead's response
(status, headers, and bytes) comes back unchanged, as on a System One route. A Decisions request sent to a System One route,
or a System One request sent to a Decisions route, is refused with a 400 `invalid_request` and not forwarded.

For learning, the request is read as the System One question set it means:

| Decisions | internal System One |
|---|---|
| `input` | `state` (below) |
| question `name` | the question's name; an unnamed question is `#<index>` (in the capture log) |
| `predicate` | `noul`, no criteria |
| `choice`, `choices: [{value, description}]` | `choice`, criteria `{value: description}` in order; a boolean value is the key `"true"` or `"false"` |
| `score`, `levels: [{label, description}]` | `score`, criteria the levels array, classes `"0"` to `"k-1"` |
| `instructions` as parts | one string: `input_text` texts and `input_json` data (compact JSON), joined with newlines |
| answer `probability` | `noul` |
| answer `choice`, `probabilities: [{value, probability}]` | `choice` with `probabilities: {value: probability}` |
| answer `score`, `probabilities: [{value, label, probability}]` | `score` with `probabilities: {"<value>": probability}` |
| answer `refusal` | no answer: nothing is learned for that question |
| `usage.input_tokens_details.cached_tokens` | `cached_input_tokens` in the capture log's `usage` |

The state is deterministic:

- a string `input` is the state;
- a message is `{"role", "content"}`, where the content is a string, the single part's value, or a list of part values
  (text as its string, `input_json` as its `data`, a refusal as `{"refusal": text}`);
- a tool call is `{"type", "name", "arguments"}` (`input` for a custom tool call, plus `namespace` when set), and a tool output
  is `{"type", "output"}`; call ids, item ids, statuses, `phase`, `detail`, and `prompt_cache_breakpoint` are dropped;
- a list holding one user message is that message's content, so `"text"`, `[{"role": "user", "content": "text"}]`, and the
  same message with one `input_text` part are the same state.

The lead's answers are matched to questions by position when there is one answer per question carrying that question's
`name` (`null` for an unnamed question), else by name. A choice answer without a complete probability list teaches its label;
a score answer without one teaches the level nearest to its `score`. An answer that is unusable teaches nothing: a value of
the wrong type, a probability outside [0, 1], a choice the question does not list, or a score outside its levels. A 2xx
response without an `answers` array teaches nothing.

## Local answers

When every question of a request has graduated (and the caller check passes), the answer is local, in the Decisions shape,
with `x-understudy: local`:

```json
{"model":"gpt-6-luna","answers":[
  {"type":"predicate","name":"urgent","probability":0.9731},
  {"type":"choice","name":"team","choice":"engineering","probabilities":[{"value":"billing","probability":0.0112},{"value":"engineering","probability":0.9776},{"value":"other","probability":0.0112}],"confidence":0.9776},
  {"type":"score","name":"severity","score":1.9412,"probabilities":[{"value":0,"label":"Cosmetic","probability":0.0101},{"value":1,"label":"Degraded","probability":0.0386},{"value":2,"label":"Blocked","probability":0.9513}],"confidence":0.9513}],
 "usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":0},"output_tokens":0,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":0}}
```

Answers are in question order; an unnamed question's answer has `"name": null`; choice values keep their JSON type (a boolean
stays a boolean); probabilities follow the order of `choices` and `levels` and sum to 1 at four decimals. A local answer is
never a `refusal`.

## Limitations

- **Images.** An `input_image` part anywhere in `input` makes every question of the request opaque, and one in a question's
  `instructions` makes that question opaque: forwarded, never learned, never answered locally. Learners read text only.
- **Unknown input.** An input item or part type the adapter does not know (an `item_reference`, for example) makes the request
  opaque in the same way.
- **Request options.** `prompt_cache_key`, `prompt_cache_options`, and `safety_identifier` go to the lead on forwarded
  requests and are ignored by local answers.
- **Other commands.** `judge`, `train`, and `replay` ask System One questions; a `kind = "decisions"` lead works with `serve`
  only.
- **Refusals.** The lead's refusals are relayed and never learned, so a question the lead often refuses graduates slowly.

## Tested 2026-12-01

Through a key-injecting proxy on the test machine, with synthetic inputs ("is this support ticket urgent?"):

- A request with a `predicate`, a `choice`, and a `score`: 200, answers in question order with `name`, `probability`,
  `probabilities: [{value, probability}]` (plus `label` for a score), and `confidence`; `usage` with `input_tokens_details`,
  `output_tokens_details`, and `total_tokens`; no `id` or `object` field.
- A messages `input` with `input_json`, an unnamed predicate, and a choice with boolean values: `"name": null` and boolean
  `choice` and `value` fields.
- A choice with one option: 400 `invalid_request_error` with `param` and `code`. Duplicate names: 400 (names must be unique).

The responses are the fixtures in `tests/it/fixtures/decisions/`.
