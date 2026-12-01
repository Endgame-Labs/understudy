//! The labeled evaluation set (`--eval-labels`): an operator's independent labels, joined to the training window by
//! state hash, that let `auto` veto a candidate whose answers are less accurate than the lead's.
//!
//! At each refit every graduated candidate is scored on the labeled rows of its window with its out-of-sample
//! predictions (`Fit::oos`: out-of-fold for the fitted designs, the certify part for `--abstain calibrated`, the rows its
//! LLM never saw for `rules`). On those rows the question would serve the candidate's answer where it answers and the
//! lead's answer elsewhere; that accuracy is compared with the lead's on the same rows. With `b` rows where the candidate
//! answered and was right while the lead was wrong, `c` rows the other way round, and `m` labeled rows, the change is
//! `(b - c) / m`. A candidate is vetoed when `m >= min_rows` and the change is below `-margin` (`veto`).

use crate::question::Question;
use crate::understudent::Oos;
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::{Value, json};
use std::collections::HashMap;

/// `--eval-margin`'s default: the accuracy (as a fraction, 0.01 = 1 point) a candidate may lose against the lead on the
/// labeled rows before it is vetoed. One point under the production pilot's 2.0-point rollback threshold, because the
/// out-of-fold estimate on the window's labeled rows understated the loss realized afterwards by 2 to 3 points in the
/// benchmark replays.
pub const DEFAULT_MARGIN: f64 = 0.01;
/// `--eval-min-rows`'s default: labeled rows in a candidate's evaluation before a veto can apply.
pub const DEFAULT_MIN_ROWS: usize = 50;

/// The labeled evaluation set of one run.
#[derive(Clone, Debug, Default)]
pub struct EvalSet {
    /// Where the labels came from (shown in the status).
    pub source: String,
    /// Question name or spec hash -> state hash -> truth, as written in the file.
    pub labels: HashMap<String, HashMap<String, Value>>,
    pub margin: f64,
    pub min_rows: usize,
}

impl EvalSet {
    /// Read a label file: JSONL `{"state_sha", "question", "truth"}`, one line per labeled state and question (the
    /// production pilot's format). Blank lines are skipped; a state labeled twice for one question with different
    /// truths is an error.
    pub fn load(path: &std::path::Path, margin: f64, min_rows: usize) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("--eval-labels {}", path.display()))?;
        Self::parse(&text, &path.display().to_string(), margin, min_rows)
    }

    pub fn parse(text: &str, source: &str, margin: f64, min_rows: usize) -> Result<Self> {
        ensure!((0.0..=1.0).contains(&margin), "--eval-margin wants a fraction between 0 and 1, got {margin}");
        let mut labels: HashMap<String, HashMap<String, Value>> = HashMap::new();
        for (i, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let at = || format!("{source} line {}", i + 1);
            let v: Value = serde_json::from_str(line).with_context(at)?;
            let field = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_string).ok_or_else(|| anyhow!("{}: no string {k:?}", at()));
            let (sha, q) = (field("state_sha")?, field("question")?);
            let truth = v.get("truth").filter(|t| !t.is_null()).cloned().ok_or_else(|| anyhow!("{}: no \"truth\"", at()))?;
            match labels.entry(q).or_default().entry(sha) {
                std::collections::hash_map::Entry::Occupied(e) if *e.get() != truth => {
                    bail!("{}: state {} is labeled {} and {} for the same question", at(), e.key(), e.get(), truth)
                }
                std::collections::hash_map::Entry::Occupied(_) => {}
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(truth);
                }
            }
        }
        Ok(EvalSet { source: source.into(), labels, margin, min_rows })
    }

    /// One question's labels (those filed under its name and under its spec hash) as class indices, and how many
    /// name no class of the question (they are ignored).
    pub fn for_question(&self, name: &str, key: &str, q: &Question) -> (HashMap<String, usize>, usize) {
        let mut out = HashMap::new();
        let mut unusable = 0;
        for m in [name, key].iter().filter_map(|k| self.labels.get(*k)) {
            for (sha, t) in m {
                match q.parse_answer(t) {
                    Ok((c, None)) => {
                        out.insert(sha.clone(), c);
                    }
                    _ => unusable += 1,
                }
            }
        }
        (out, unusable)
    }

    /// A question's `labels` status before any refit has scored it.
    pub fn status(&self, name: &str, key: &str, q: &Question) -> Value {
        let (l, unusable) = self.for_question(name, key, q);
        json!({"supplied": true, "source": self.source, "margin": self.margin, "min_rows": self.min_rows,
               "labeled_states": l.len(), "unusable": unusable})
    }
}

/// An `auto` question's `labels` status when no evaluation set was given.
pub fn no_labels() -> Value {
    json!({"supplied": false, "note": "no labeled evaluation set (--eval-labels): auto chooses among the candidates by agreement with the lead alone"})
}

/// Whether the measured change `(b - c) / m` is below `-margin`; false below `min_rows` labeled rows.
///
/// The point estimate, not a confidence bound. A false veto costs coverage only (the lead, or a candidate that was not
/// vetoed, answers instead), while a missed one costs accuracy. On the benchmark sets the harmful serving candidates lose
/// 2 to 3 of the first 100 labeled rows out of fold. A bound that requires confidence of harm (the paired difference's upper
/// end, z = 1, below `-margin`) needs 3 net losses in 100 rows at a 1-point margin and 4 at 2 points, so it keeps those
/// that lose 2 (docs/benchmarks.md, "A labeled evaluation set"). A bound that requires confidence of no harm
/// vetoes nearly every candidate on 100 rows.
pub fn veto(m: usize, b: usize, c: usize, margin: f64, min_rows: usize) -> bool {
    m > 0 && m >= min_rows && (b as f64 - c as f64) / (m as f64) < -margin
}

/// Score one candidate on the labeled rows: `rows` gives each training row's state hash, the lead's answer (its
/// training label), and the candidate's out-of-sample verdict.
pub fn score<'a>(rows: impl Iterator<Item = (&'a str, usize, Oos)>, labels: &HashMap<String, usize>, margin: f64, min_rows: usize) -> Value {
    let (mut m, mut unseen, mut answered, mut right, mut lead_right, mut b, mut c) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    for (sha, lead, oos) in rows {
        let Some(&truth) = labels.get(sha) else { continue };
        let served = match oos {
            Oos::Unseen => {
                unseen += 1;
                continue;
            }
            Oos::Forward => lead,
            Oos::Answer(x) => {
                answered += 1;
                x
            }
        };
        m += 1;
        right += usize::from(served == truth);
        lead_right += usize::from(lead == truth);
        b += usize::from(served == truth && lead != truth);
        c += usize::from(served != truth && lead == truth);
    }
    let vetoed = veto(m, b, c, margin, min_rows);
    let share = |x: usize| if m > 0 { json!(x as f64 / m as f64) } else { Value::Null };
    let why = if m < min_rows {
        format!("{m} labeled rows, under the {min_rows} a veto needs: not vetoed")
    } else if vetoed {
        format!("accuracy below the lead's by more than {margin} on {m} labeled rows")
    } else {
        format!("accuracy within {margin} of the lead's on {m} labeled rows")
    };
    json!({"rows": m, "unseen": unseen, "answered": answered, "accuracy": share(right), "lead_accuracy": share(lead_right),
           "change": if m > 0 { json!((b as f64 - c as f64) / m as f64) } else { Value::Null },
           "local_right_lead_wrong": b, "local_wrong_lead_right": c, "vetoed": vetoed, "why": why})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn veto_needs_the_minimum_rows_and_a_change_below_the_margin() {
        // 3 of 100 rows lost, none gained: -3 points
        assert!(veto(100, 0, 3, 0.02, 50));
        // exactly the margin is not below it; a correction offsets an error
        assert!(!veto(100, 0, 2, 0.02, 50));
        assert!(!veto(100, 1, 3, 0.02, 50));
        // a higher rate on 40 rows: under the minimum
        assert!(!veto(40, 0, 4, 0.02, 50));
        // no disagreement, or as many corrections as errors: never
        assert!(!veto(500, 0, 0, 0.02, 50));
        assert!(!veto(500, 10, 10, 0.02, 50));
        assert!(!veto(0, 0, 0, 0.02, 0));
    }

    #[test]
    fn labels_parse_and_resolve_by_name_or_key() {
        let q = Question::from_wire(&json!({"type": "noul", "instructions": "urgent?"}), None).unwrap();
        let key = q.key();
        let text = format!(
            "{{\"state_sha\": \"a\", \"question\": \"urgent\", \"truth\": \"true\"}}\n\n{{\"state_sha\": \"b\", \"question\": \"{key}\", \"truth\": false}}\n\
             {{\"state_sha\": \"c\", \"question\": \"urgent\", \"truth\": \"maybe\"}}\n{{\"state_sha\": \"d\", \"question\": \"other\", \"truth\": \"true\"}}\n"
        );
        let e = EvalSet::parse(&text, "t", 0.02, 50).unwrap();
        let (l, bad) = e.for_question("urgent", &key, &q);
        assert_eq!((l.get("a"), l.get("b"), l.len(), bad), (Some(&1), Some(&0), 2, 1));
        assert!(EvalSet::parse("{\"state_sha\": \"a\", \"question\": \"q\", \"truth\": \"true\"}\n{\"state_sha\": \"a\", \"question\": \"q\", \"truth\": \"false\"}", "t", 0.02, 50).is_err());
        assert!(EvalSet::parse("{\"state_sha\": \"a\", \"question\": \"q\"}", "t", 0.02, 50).is_err());
    }

    #[test]
    fn score_compares_the_served_answers_with_the_lead_on_the_same_rows() {
        let labels: HashMap<String, usize> = (0..61).map(|i| (format!("s{i}"), 1)).collect();
        // the lead is right everywhere; the candidate answers 30 rows, 5 of them wrongly; one row is unseen, one unlabeled
        let rows: Vec<(String, usize, Oos)> = (0..62)
            .map(|i| {
                let oos = match i {
                    0..5 => Oos::Answer(0),
                    5..30 => Oos::Answer(1),
                    60 => Oos::Unseen,
                    _ => Oos::Forward,
                };
                (format!("s{}", if i == 61 { 999 } else { i }), 1, oos)
            })
            .collect();
        let v = score(rows.iter().map(|(s, l, o)| (s.as_str(), *l, *o)), &labels, 0.02, 50);
        assert_eq!((v["rows"].as_u64(), v["unseen"].as_u64(), v["answered"].as_u64(), v["local_wrong_lead_right"].as_u64()), (Some(60), Some(1), Some(30), Some(5)));
        assert_eq!(v["lead_accuracy"], json!(1.0));
        assert!((v["change"].as_f64().unwrap() + 5.0 / 60.0).abs() < 1e-12);
        assert_eq!(v["vetoed"], json!(true));
    }
}
