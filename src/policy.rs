//! Per-question serving controls for `serve` (`--question-policy FILE`): which questions may be answered locally, by
//! the question's spec hash (`spec_hash` in `/status` and the capture log), optionally scoped to one model.
//!
//! The file has one rule per line, `#` starts a comment, and blank lines are skipped:
//!
//! ```text
//! approve 3f2a9c0d1e7b4a56            # may answer locally, for every model
//! approve jev-latest 3f2a9c0d1e7b4a56 # ... for this model only
//! forward 9b1c4d2e5f6a7b80            # never answered locally
//! ```
//!
//! `forward` wins over `approve`. Without `--require-approval`, a question with no rule answers locally once it
//! graduates (the default behavior); with it, only an approved question does. A request is answered locally only when
//! every question in it may be; otherwise the whole request is forwarded, and learning continues either way.

use anyhow::{Result, bail, ensure};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// What the policy says about one question.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// An `approve` rule matches.
    Approved,
    /// A `forward` rule matches.
    Forward,
    /// No rule matches, and approval is not required: the question answers locally once it graduates.
    Auto,
    /// No rule matches, and approval is required.
    Unapproved,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        match self {
            Verdict::Approved => "approved",
            Verdict::Forward => "forward",
            Verdict::Auto => "auto",
            Verdict::Unapproved => "unapproved",
        }
    }

    /// Whether the question may be answered locally.
    pub fn allows(self) -> bool {
        matches!(self, Verdict::Approved | Verdict::Auto)
    }
}

/// A parsed policy file.
#[derive(Clone, Debug, Default)]
pub struct Policy {
    /// (model, spec hash); a model of None matches every model.
    approve: HashSet<(Option<String>, String)>,
    forward: HashSet<(Option<String>, String)>,
    pub require_approval: bool,
}

impl Policy {
    /// Parse a policy file's text. Errors name the line.
    pub fn parse(text: &str, require_approval: bool) -> Result<Policy> {
        let mut p = Policy { require_approval, ..Default::default() };
        for (i, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let w: Vec<&str> = line.split_whitespace().collect();
            let (verb, model, hash) = match w.as_slice() {
                [v, h] => (*v, None, *h),
                [v, m, h] => (*v, Some(m.to_string()), *h),
                _ => bail!("line {}: expected `approve|forward [MODEL] SPEC_HASH`, got {raw:?}", i + 1),
            };
            ensure!(hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()), "line {}: {hash:?} is not a spec hash (16 hex digits, as `spec_hash` in /status)", i + 1);
            let key = (model, hash.to_ascii_lowercase());
            match verb {
                "approve" => p.approve.insert(key),
                "forward" => p.forward.insert(key),
                _ => bail!("line {}: unknown rule {verb:?} (approve or forward)", i + 1),
            };
        }
        Ok(p)
    }

    /// The verdict for a question of `model`.
    pub fn verdict(&self, model: &str, spec_hash: &str) -> Verdict {
        let hit = |set: &HashSet<(Option<String>, String)>| set.contains(&(None, spec_hash.to_string())) || set.contains(&(Some(model.to_string()), spec_hash.to_string()));
        if hit(&self.forward) {
            Verdict::Forward
        } else if hit(&self.approve) {
            Verdict::Approved
        } else if self.require_approval {
            Verdict::Unapproved
        } else {
            Verdict::Auto
        }
    }

    /// Number of rules.
    pub fn rules(&self) -> usize {
        self.approve.len() + self.forward.len()
    }
}

/// The policy file and what was last loaded from it.
pub struct PolicyFile {
    pub path: PathBuf,
    pub require_approval: bool,
    /// The file's modification time at the last load attempt (a reload is due when it changes).
    pub seen: Option<SystemTime>,
}

impl PolicyFile {
    pub fn new(path: &Path, require_approval: bool) -> PolicyFile {
        PolicyFile { path: path.to_path_buf(), require_approval, seen: None }
    }

    pub fn mtime(&self) -> Option<SystemTime> {
        std::fs::metadata(&self.path).and_then(|m| m.modified()).ok()
    }

    /// Read and parse the file now.
    pub fn load(&mut self) -> Result<Policy> {
        self.seen = self.mtime();
        let text = std::fs::read_to_string(&self.path).map_err(|e| anyhow::anyhow!("{}: {e}", self.path.display()))?;
        Policy::parse(&text, self.require_approval).map_err(|e| anyhow::anyhow!("{}: {e:#}", self.path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: &str = "3f2a9c0d1e7b4a56";
    const B: &str = "9b1c4d2e5f6a7b80";

    #[test]
    fn rules_scope_by_model_and_forward_wins() {
        let p = Policy::parse(&format!("# comment\napprove {A}\n\nforward m2 {A}  # not for m2\napprove m1 {B}\n"), false).unwrap();
        assert_eq!(p.verdict("m1", A), Verdict::Approved);
        assert_eq!(p.verdict("m2", A), Verdict::Forward);
        assert_eq!(p.verdict("m1", B), Verdict::Approved);
        assert_eq!(p.verdict("m2", B), Verdict::Auto);
        let strict = Policy::parse(&format!("approve m1 {B}\n"), true).unwrap();
        assert_eq!(strict.verdict("m2", B), Verdict::Unapproved);
        assert!(!strict.verdict("m2", B).allows());
        assert_eq!(p.rules(), 3);
    }

    #[test]
    fn a_bad_line_is_an_error_that_names_it() {
        for bad in ["allow 3f2a9c0d1e7b4a56", "approve nothex", "approve a b c d"] {
            let e = Policy::parse(&format!("\n{bad}\n"), false).unwrap_err().to_string();
            assert!(e.starts_with("line 2:"), "{e}");
        }
    }
}
