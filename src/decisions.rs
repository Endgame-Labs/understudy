//! The OpenAI Decisions API (`POST /v1/decisions`) as a `serve` lead.
//!
//! Callers send native Decisions requests to Understudy's `/v1/decisions`, and the original bytes go to the lead
//! unchanged. For learning, a request is read as the internal System One question set (`to_systemone`), and the lead's
//! ordered answers as System One answers (`lead_answers`). A local answer is written back in the Decisions shape
//! (`local_response`).
//!
//! | Decisions | System One (internal) |
//! |---|---|
//! | `input` | `state` (see `state_of`) |
//! | `predicate` | `noul`, no criteria |
//! | `choice` with `choices: [{value, description}]` | `choice`, criteria `{value: description}` (a boolean value is the key `"true"` or `"false"`) |
//! | `score` with `levels: [{label, description}]` | `score`, criteria the levels array |
//! | `name` (unique, optional) | the question's key; an unnamed question is `#<index>` |
//! | answer `probability` | `noul` |
//! | answer `probabilities: [{value, probability}]` | `probabilities: {value: probability}` |
//! | answer `refusal` | no answer (not learned) |
//!
//! An `input_image` part (in `input` or in a question's instructions), an unknown input item or part, or a malformed
//! question makes the affected questions opaque: forwarded, never learned or answered locally.

use serde_json::{Map, Value, json};

/// The key under which the translated request keeps the original Decisions request.
pub const ORIGINAL: &str = "decisions_request";

/// Whether a lead URL is a Decisions endpoint: its path ends in `/decisions` (query, fragment and trailing slashes
/// aside), as OpenAI's `/v1/decisions` and Fireworks' `/inference/v1/decisions` do.
pub fn is_endpoint(url: &str) -> bool {
    let path = url.split(['?', '#']).next().unwrap_or("").trim_end_matches('/');
    path.ends_with("/decisions")
}

/// The usage of a local answer: no tokens.
pub fn zero_usage() -> Value {
    json!({"input_tokens": 0, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0}, "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 0})
}

/// The questions of a request, in order (empty when `questions` is not an array).
fn questions(req: &Value) -> &[Value] {
    req.get("questions").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
}

/// The internal (System One) name of each question: its `name` when it has one, else `#<index>`, with more `#`s
/// when that is taken. Given names keep priority over generated ones; a repeated given name (the API refuses those)
/// gets `#`s too.
pub fn internal_names(req: &Value) -> Vec<String> {
    let qs = questions(req);
    let given: Vec<Option<&str>> = qs.iter().map(|q| q.get("name").and_then(Value::as_str)).collect();
    let mut taken: std::collections::HashSet<String> = given.iter().flatten().map(|s| s.to_string()).collect();
    let mut seen: std::collections::HashSet<&str> = Default::default();
    let mut out = vec![];
    for (i, g) in given.iter().enumerate() {
        let n = match g {
            Some(s) if seen.insert(s) => s.to_string(),
            _ => {
                let mut n = format!("#{i}");
                while taken.contains(&n) {
                    n.push('#');
                }
                taken.insert(n.clone());
                n
            }
        };
        out.push(n);
    }
    out
}

/// A choice value as a criteria key: a string as it is, a boolean as `"true"` or `"false"`.
fn choice_key(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

/// A question's instructions as one string: a string as it is; parts joined with newlines, `input_text` as its text and
/// `input_json` as its compact JSON. Err names what makes it opaque (an `input_image` or unknown part).
fn instructions_text(v: Option<&Value>) -> Result<String, String> {
    match v {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = vec![];
            for p in parts {
                match p.get("type").and_then(Value::as_str).unwrap_or("input_text") {
                    "input_text" => out.push(p.get("text").and_then(Value::as_str).ok_or("an input_text part without text")?.to_string()),
                    "input_json" => out.push(serde_json::to_string(p.get("data").unwrap_or(&Value::Null)).unwrap_or_default()),
                    "input_image" => return Err("an input_image part in the instructions".into()),
                    other => return Err(format!("an instructions part of type {other:?}")),
                }
            }
            Ok(out.join("\n"))
        }
        Some(_) => Err("instructions that are neither a string nor parts".into()),
    }
}

/// One content part of `input` as state: text as its string, `input_json` as its data, a refusal as `{"refusal"}`.
fn part_state(p: &Value) -> Result<Value, String> {
    if let Value::String(s) = p {
        return Ok(Value::String(s.clone()));
    }
    match p.get("type").and_then(Value::as_str) {
        Some("input_text" | "output_text") => p.get("text").filter(|t| t.is_string()).cloned().ok_or_else(|| "a text part without text".into()),
        Some("input_json") => Ok(p.get("data").cloned().unwrap_or(Value::Null)),
        Some("refusal") => Ok(json!({"refusal": p.get("refusal").cloned().unwrap_or(Value::Null)})),
        Some("input_image") => Err("an input_image part in the input".into()),
        other => Err(format!("an input part of type {other:?}")),
    }
}

/// Message content (or a tool output) as state: a string as it is; parts as a list, or the one part's state.
fn content_state(c: Option<&Value>) -> Result<Value, String> {
    match c {
        None | Some(Value::Null) => Ok(Value::Null),
        Some(Value::String(s)) => Ok(Value::String(s.clone())),
        Some(Value::Array(parts)) => {
            let mut out = parts.iter().map(part_state).collect::<Result<Vec<_>, _>>()?;
            Ok(if out.len() == 1 { out.pop().unwrap() } else { Value::Array(out) })
        }
        Some(_) => Err("content that is neither a string nor parts".into()),
    }
}

/// The state a Decisions `input` becomes, deterministically:
///
/// - a string is the state;
/// - a message is `{"role", "content"}`, the content a string, the one part's state, or a list of part states (text as
///   its string, `input_json` as its data, a refusal as `{"refusal": text}`);
/// - a tool call is `{"type", "name", "arguments"}` (`input` for a custom tool call, plus `namespace` when set), a
///   tool output `{"type", "output"}`; call ids, item ids, statuses, phases, `detail`, and cache breakpoints are
///   dropped;
/// - a list of one user message is that message's content, so `"text"` and `[{"role": "user", "content": "text"}]`
///   are the same state.
///
/// Err names what makes the request opaque (an `input_image`, or an item or part it does not know).
pub fn state_of(input: Option<&Value>) -> Result<Value, String> {
    let items = match input {
        Some(Value::String(s)) => return Ok(Value::String(s.clone())),
        Some(Value::Array(items)) => items,
        Some(_) => return Err("input that is neither a string nor a list".into()),
        None => return Err("no input".into()),
    };
    let mut out = vec![];
    for it in items {
        let kind = it.get("type").and_then(Value::as_str).unwrap_or("message");
        let s = match kind {
            "message" => {
                let role = it.get("role").and_then(Value::as_str).ok_or("a message without a role")?;
                json!({"role": role, "content": content_state(it.get("content"))?})
            }
            "function_call" | "custom_tool_call" => {
                let mut m = Map::new();
                m.insert("type".into(), json!(kind));
                m.insert("name".into(), it.get("name").cloned().unwrap_or(Value::Null));
                if let Some(ns) = it.get("namespace").filter(|n| !n.is_null()) {
                    m.insert("namespace".into(), ns.clone());
                }
                let field = if kind == "function_call" { "arguments" } else { "input" };
                m.insert(field.into(), it.get(field).cloned().unwrap_or(Value::Null));
                Value::Object(m)
            }
            "function_call_output" | "custom_tool_call_output" => json!({"type": kind, "output": content_state(it.get("output"))?}),
            other => return Err(format!("an input item of type {other:?}")),
        };
        out.push(s);
    }
    if out.len() == 1 && out[0]["role"] == "user" {
        return Ok(out.pop().unwrap()["content"].take());
    }
    Ok(Value::Array(out))
}

/// One Decisions question as a System One question. Err names what makes it opaque.
fn question(q: &Value) -> Result<Value, String> {
    let instructions = instructions_text(q.get("instructions"))?;
    match q.get("type").and_then(Value::as_str) {
        Some("predicate") => Ok(json!({"type": "noul", "instructions": instructions})),
        Some("choice") => {
            let choices = q.get("choices").and_then(Value::as_array).ok_or("a choice question without choices")?;
            let mut criteria = Map::new();
            for c in choices {
                let key = c.get("value").and_then(choice_key).ok_or("a choice value that is neither a string nor a boolean")?;
                if criteria.insert(key.clone(), c.get("description").cloned().unwrap_or(Value::Null)).is_some() {
                    return Err(format!("the choice value {key:?} appears twice"));
                }
            }
            Ok(json!({"type": "choice", "instructions": instructions, "criteria": criteria}))
        }
        Some("score") => {
            let levels = q.get("levels").and_then(Value::as_array).filter(|l| !l.is_empty()).ok_or("a score question without levels")?;
            Ok(json!({"type": "score", "instructions": instructions, "criteria": levels}))
        }
        other => Err(format!("a question of type {other:?}")),
    }
}

/// An opaque question as the learners see it: its Decisions type and no criteria, which `Question::from_wire` refuses
/// for every type (`predicate` is not a System One type; `choice` and `score` need criteria).
fn opaque(q: &Value, why: &str) -> Value {
    json!({"type": q.get("type").cloned().unwrap_or(Value::Null), "opaque": why})
}

/// A Decisions request as the internal System One request: `{"model", "state", "questions": {name: question}}`,
/// plus the original request under [`ORIGINAL`] (for the answer translations and the capture log). Without a usable
/// state (an image in the input, say) every question is opaque and there is no `state`.
pub fn to_systemone(req: &Value) -> Value {
    let state = state_of(req.get("input"));
    let names = internal_names(req);
    let mut qs = Map::new();
    for (q, name) in questions(req).iter().zip(names) {
        let t = match &state {
            Err(why) => opaque(q, why),
            Ok(_) => question(q).unwrap_or_else(|why| opaque(q, &why)),
        };
        qs.insert(name, t);
    }
    let mut out = Map::new();
    out.insert("model".into(), req.get("model").cloned().unwrap_or(Value::Null));
    if let Ok(s) = state {
        out.insert("state".into(), s);
    }
    out.insert("questions".into(), Value::Object(qs));
    out.insert(ORIGINAL.into(), req.clone());
    Value::Object(out)
}

/// One lead answer as a System One answer for the question it answers; None when it is a refusal, of another type, or
/// unusable (a choice value the question does not list, or a score outside its levels).
fn answer(q: &Value, a: &Value) -> Option<Value> {
    let qtype = q.get("type").and_then(Value::as_str)?;
    if a.get("type").and_then(Value::as_str) != Some(qtype) {
        return None; // a refusal, or not an answer to this question
    }
    match qtype {
        "predicate" => Some(json!({"type": "noul", "noul": a.get("probability")?.as_f64()?})),
        "choice" => {
            let keys: Vec<String> = q.get("choices")?.as_array()?.iter().map(|c| c.get("value").and_then(choice_key)).collect::<Option<_>>()?;
            let choice = choice_key(a.get("choice")?)?;
            if !keys.contains(&choice) {
                return None; // not a value this question has
            }
            let mut probs = Map::new();
            for p in a.get("probabilities").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]) {
                if let (Some(k), Some(x)) = (p.get("value").and_then(choice_key), p.get("probability").filter(|x| x.is_number())) {
                    probs.insert(k, x.clone());
                }
            }
            if probs.len() == keys.len() && keys.iter().all(|k| probs.contains_key(k)) {
                let ordered: Map<String, Value> = keys.iter().map(|k| (k.clone(), probs[k].clone())).collect();
                Some(json!({"type": "choice", "choice": choice, "probabilities": ordered}))
            } else {
                Some(json!({"type": "choice", "choice": choice}))
            }
        }
        "score" => {
            let k = q.get("levels")?.as_array()?.len();
            let mut probs: Vec<Option<Value>> = vec![None; k];
            for p in a.get("probabilities").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]) {
                if let (Some(i), Some(x)) = (p.get("value").and_then(Value::as_u64).filter(|&i| (i as usize) < k), p.get("probability").filter(|x| x.is_number())) {
                    probs[i as usize] = Some(x.clone());
                }
            }
            if probs.iter().all(Option::is_some) {
                let m: Map<String, Value> = probs.into_iter().enumerate().map(|(i, x)| (i.to_string(), x.unwrap())).collect();
                return Some(json!({"type": "score", "probabilities": m}));
            }
            // no full distribution: the nearest level to the score is the label (a score outside the levels is unusable)
            let s = a.get("score")?.as_f64().filter(|s| (0.0..=(k - 1) as f64).contains(s))?;
            Some(Value::String((s.round() as usize).to_string()))
        }
        _ => None,
    }
}

/// The lead's Decisions response as the System One response the learners read: `{"model", "answers": {name:
/// answer}, "usage"}`. Answers are matched to questions by position when there is one per question and its name is the
/// question's (`null` for an unnamed one), else by name. Refusals and unusable answers are left out. None when the body
/// is not a Decisions response (no `answers` array).
pub fn lead_answers(orig: &Value, body: &[u8]) -> Option<Vec<u8>> {
    let resp: Value = serde_json::from_slice(body).ok()?;
    let answers = resp.get("answers")?.as_array()?;
    let qs = questions(orig);
    let names = internal_names(orig);
    let by_position = answers.len() == qs.len();
    let mut out = Map::new();
    for (i, (q, name)) in qs.iter().zip(&names).enumerate() {
        let qname = q.get("name").cloned().unwrap_or(Value::Null);
        let a = if by_position && answers[i].get("name").cloned().unwrap_or(Value::Null) == qname {
            Some(&answers[i])
        } else if qname.is_string() {
            answers.iter().find(|a| a.get("name") == Some(&qname))
        } else {
            None
        };
        if let Some(t) = a.and_then(|a| answer(q, a)) {
            out.insert(name.clone(), t);
        }
    }
    let u = resp.get("usage").cloned().unwrap_or(Value::Null);
    let usage = json!({
        "input_tokens": u.get("input_tokens").cloned().unwrap_or(Value::Null),
        "cached_input_tokens": u.pointer("/input_tokens_details/cached_tokens").cloned().unwrap_or(Value::Null),
        "output_tokens": u.get("output_tokens").cloned().unwrap_or(Value::Null),
    });
    serde_json::to_vec(&json!({"model": resp.get("model").cloned().unwrap_or(Value::Null), "answers": out, "usage": usage})).ok()
}

/// A local answer in the Decisions shape: one answer per question, in question order, from the System One answers
/// the learners gave (keyed by internal name). None when a question has no answer.
pub fn local_response(model: &str, orig: &Value, answers: &Map<String, Value>) -> Option<Value> {
    let names = internal_names(orig);
    let mut out = vec![];
    for (q, name) in questions(orig).iter().zip(&names) {
        let a = answers.get(name)?;
        let qname = q.get("name").cloned().unwrap_or(Value::Null);
        let probs = a.get("probabilities").and_then(Value::as_object);
        let v = match q.get("type").and_then(Value::as_str)? {
            "predicate" => json!({"type": "predicate", "name": qname, "probability": a.get("noul")?}),
            "choice" => {
                let choices = q.get("choices")?.as_array()?;
                let typed = |k: &str| choices.iter().map(|c| &c["value"]).find(|v| choice_key(v).as_deref() == Some(k)).cloned();
                let probabilities: Vec<Value> = choices
                    .iter()
                    .map(|c| Some(json!({"value": c["value"], "probability": probs?.get(&choice_key(&c["value"])?)?})))
                    .collect::<Option<_>>()?;
                json!({"type": "choice", "name": qname, "choice": typed(a.get("choice")?.as_str()?)?, "probabilities": probabilities, "confidence": a.get("confidence")?})
            }
            "score" => {
                let levels = q.get("levels")?.as_array()?;
                let probabilities: Vec<Value> = levels
                    .iter()
                    .enumerate()
                    .map(|(i, l)| Some(json!({"value": i, "label": l.get("label").cloned().unwrap_or(Value::Null), "probability": probs?.get(&i.to_string())?})))
                    .collect::<Option<_>>()?;
                json!({"type": "score", "name": qname, "score": a.get("score")?, "probabilities": probabilities, "confidence": a.get("confidence")?})
            }
            _ => return None,
        };
        out.push(v);
    }
    Some(json!({"model": model, "answers": out, "usage": zero_usage()}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::question::Question;

    fn parses(q: &Value) -> bool {
        Question::from_wire(q, None).is_ok()
    }

    #[test]
    fn endpoints() {
        assert!(is_endpoint("https://api.openai.com/v1/decisions"));
        assert!(is_endpoint("https://api.fireworks.ai/inference/v1/decisions/?x=1"));
        assert!(!is_endpoint("https://example.com/v1/systemone"));
        assert!(!is_endpoint("https://example.com/v1/decisionsx"));
    }

    #[test]
    fn questions_and_names() {
        let req = json!({"model": "m", "input": "t", "questions": [
            {"type": "predicate", "name": "urgent", "instructions": "Is this support ticket urgent?"},
            {"type": "choice", "instructions": [{"type": "input_text", "text": "Which team?"}], "choices": [{"value": "billing", "description": "Money."}, {"value": true}]},
            {"type": "score", "name": "#1", "instructions": "How severe?", "levels": [{"label": "low"}, {"label": "high"}]},
            {"type": "choice", "name": "dup", "instructions": "x", "choices": [{"value": "a"}, {"value": "a"}]},
            {"type": "predicate", "name": "img", "instructions": [{"type": "input_image", "image_url": "https://example.com/a.png"}]},
        ]});
        assert_eq!(internal_names(&req), vec!["urgent", "#1#", "#1", "dup", "img"]);
        let t = to_systemone(&req);
        assert_eq!(t["state"], "t");
        let qs = t["questions"].as_object().unwrap();
        assert_eq!(qs["urgent"], json!({"type": "noul", "instructions": "Is this support ticket urgent?"}));
        assert_eq!(qs["#1#"], json!({"type": "choice", "instructions": "Which team?", "criteria": {"billing": "Money.", "true": null}}));
        assert_eq!(qs["#1"]["criteria"], json!([{"label": "low"}, {"label": "high"}]));
        assert!(parses(&qs["urgent"]) && parses(&qs["#1#"]) && parses(&qs["#1"]));
        assert!(!parses(&qs["dup"]) && !parses(&qs["img"]), "opaque questions are refused by the learners");
        assert_eq!(t[ORIGINAL], req);
    }

    #[test]
    fn input_forms_map_to_one_state() {
        let s = |v: Value| state_of(Some(&v));
        assert_eq!(s(json!("text")), Ok(json!("text")));
        assert_eq!(s(json!([{"role": "user", "content": "text"}])), Ok(json!("text")));
        assert_eq!(s(json!([{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "text", "prompt_cache_breakpoint": {"mode": "explicit"}}]}])), Ok(json!("text")));
        assert_eq!(
            s(json!([{"role": "developer", "content": "d"}, {"role": "user", "content": [{"type": "input_text", "text": "t"}, {"type": "input_json", "data": {"k": 1}}]}])),
            Ok(json!([{"role": "developer", "content": "d"}, {"role": "user", "content": ["t", {"k": 1}]}]))
        );
        assert_eq!(
            s(json!([{"type": "function_call", "call_id": "c1", "id": "x", "name": "lookup", "arguments": "{}", "status": "completed"}, {"type": "function_call_output", "call_id": "c1", "output": "not found"}])),
            Ok(json!([{"type": "function_call", "name": "lookup", "arguments": "{}"}, {"type": "function_call_output", "output": "not found"}]))
        );
        assert!(s(json!([{"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AA"}]}])).is_err());
        assert!(s(json!([{"type": "item_reference", "id": "x"}])).is_err());
        // an image in the input makes every question opaque, and there is no state
        let t = to_systemone(&json!({"model": "m", "input": [{"role": "user", "content": [{"type": "input_image", "image_url": "https://example.com/a.png"}]}], "questions": [{"type": "predicate", "name": "p", "instructions": "Damaged?"}]}));
        assert!(t.get("state").is_none());
        assert!(!parses(&t["questions"]["p"]));
    }

    #[test]
    fn answers_both_ways() {
        let req: Value = serde_json::from_str(include_str!("../tests/it/fixtures/decisions/mixed.request.json")).unwrap();
        let body = include_bytes!("../tests/it/fixtures/decisions/mixed.response.json");
        let so: Value = serde_json::from_slice(&lead_answers(&req, body).unwrap()).unwrap();
        assert_eq!(so["answers"]["urgent"], json!({"type": "noul", "noul": 1.0}));
        assert_eq!(so["answers"]["team"], json!({"type": "choice", "choice": "engineering", "probabilities": {"billing": 0.0, "engineering": 1.0, "other": 0.0}}));
        assert_eq!(so["answers"]["severity"], json!({"type": "score", "probabilities": {"0": 0.0, "1": 0.0, "2": 1.0}}));
        assert_eq!(so["usage"], json!({"input_tokens": 417, "cached_input_tokens": 0, "output_tokens": 0}));
        // the learners parse every translated answer
        let t = to_systemone(&req);
        for (name, a) in so["answers"].as_object().unwrap() {
            let q = Question::from_wire(&t["questions"][name], None).unwrap();
            assert!(q.parse_answer(a).is_ok(), "{name}");
        }
        // unnamed questions and boolean choices
        let req: Value = serde_json::from_str(include_str!("../tests/it/fixtures/decisions/messages.request.json")).unwrap();
        let body = include_bytes!("../tests/it/fixtures/decisions/messages.response.json");
        let so: Value = serde_json::from_slice(&lead_answers(&req, body).unwrap()).unwrap();
        assert_eq!(so["answers"]["#0"], json!({"type": "noul", "noul": 1.0}));
        assert_eq!(so["answers"]["needs_reply"]["choice"], "true");
        // a refusal is left out
        let refused = br#"{"model":"gpt-6-luna","answers":[{"type":"refusal","name":null},{"type":"refusal","name":"needs_reply"}]}"#;
        let so: Value = serde_json::from_slice(&lead_answers(&req, refused).unwrap()).unwrap();
        assert_eq!(so["answers"], json!({}));
        // local answers come back typed, in question order
        let mut a = Map::new();
        a.insert("#0".into(), json!({"type": "noul", "noul": 0.9}));
        a.insert("needs_reply".into(), json!({"type": "choice", "choice": "false", "confidence": 0.8, "probabilities": {"true": 0.2, "false": 0.8}}));
        let r = local_response("gpt-6-luna", &req, &a).unwrap();
        assert_eq!(r["answers"], json!([
            {"type": "predicate", "name": null, "probability": 0.9},
            {"type": "choice", "name": "needs_reply", "choice": false, "probabilities": [{"value": true, "probability": 0.2}, {"value": false, "probability": 0.8}], "confidence": 0.8},
        ]));
        assert_eq!(r["usage"]["total_tokens"], 0);
    }

    #[test]
    fn fireworks_answers_read_as_openai_answers_do() {
        // recorded from Fireworks' /inference/v1/decisions; its choice `confidence` is not the top probability, and is not read
        let req: Value = serde_json::from_str(include_str!("../tests/it/fixtures/decisions/fireworks.mixed.request.json")).unwrap();
        let so: Value = serde_json::from_slice(&lead_answers(&req, include_bytes!("../tests/it/fixtures/decisions/fireworks.mixed.response.json")).unwrap()).unwrap();
        assert_eq!(so["model"], "accounts/fireworks/models/rune");
        assert_eq!(so["answers"]["team"]["choice"], "engineering");
        assert_eq!(so["answers"]["severity"]["probabilities"].as_object().unwrap().len(), 3);
        assert_eq!(so["usage"], json!({"input_tokens": 384, "cached_input_tokens": 0, "output_tokens": 0}));
        let t = to_systemone(&req);
        for (name, a) in so["answers"].as_object().unwrap() {
            let q = Question::from_wire(&t["questions"][name], None).unwrap();
            assert!(q.parse_answer(a).is_ok(), "{name}");
        }
        assert_eq!(so["answers"].as_object().unwrap().len(), 3);
        // an unnamed predicate and a boolean choice
        let req: Value = serde_json::from_str(include_str!("../tests/it/fixtures/decisions/fireworks.unnamed.request.json")).unwrap();
        let so: Value = serde_json::from_slice(&lead_answers(&req, include_bytes!("../tests/it/fixtures/decisions/fireworks.unnamed.response.json")).unwrap()).unwrap();
        assert_eq!(so["answers"]["#0"]["type"], "noul");
        assert_eq!(so["answers"]["needs_reply"]["choice"], "true");
        // its errors are not Decisions responses
        assert!(lead_answers(&req, include_bytes!("../tests/it/fixtures/decisions/fireworks.invalid.response.json")).is_none());
    }

    #[test]
    fn unusable_answers_are_left_out() {
        let req: Value = serde_json::from_str(include_str!("../tests/it/fixtures/decisions/mixed.request.json")).unwrap();
        let read = |answers: Value| -> Value { serde_json::from_slice(&lead_answers(&req, &serde_json::to_vec(&json!({"answers": answers})).unwrap()).unwrap()).unwrap() };
        // a probability that is not a number, a choice value the question does not list, a score outside the levels
        let a = read(json!([
            {"type": "predicate", "name": "urgent", "probability": "0.9"},
            {"type": "choice", "name": "team", "choice": "sales", "probabilities": [{"value": "billing", "probability": 0.2}, {"value": "engineering", "probability": 0.7}, {"value": "other", "probability": 0.1}]},
            {"type": "score", "name": "severity", "score": 2.5},
        ]));
        assert_eq!(a["answers"], json!({}));
        assert_eq!(read(json!([{"type": "score", "name": "severity", "score": -0.1}]))["answers"], json!({}));
        // in range: the nearest level; a listed choice without probabilities is its label
        assert_eq!(read(json!([{"type": "score", "name": "severity", "score": 1.6}]))["answers"]["severity"], "2");
        assert_eq!(read(json!([{"type": "choice", "name": "team", "choice": "other"}]))["answers"]["team"], json!({"type": "choice", "choice": "other"}));
        // not a Decisions response
        assert!(lead_answers(&req, br#"{"answers": {"urgent": {"type": "noul", "noul": 0.9}}}"#).is_none());
        assert!(lead_answers(&req, br#"{"answers": ["#).is_none());
    }
}
