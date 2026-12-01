//! Synthetic harness for demotion: a graduated understudent whose true agreement with the lead (or, one-sided, whose true
//! miss rate) is known answers a stream of single-question requests locally. Each local answer is audited with probability
//! `--audit-rate` (0.10) through the real audit window (`Serving::audit`: last 100 audits, judged from 20). The harness
//! counts the local answers, and the wrong ones, that reach callers before the question is demoted. Prints a Markdown table.
//!
//!     cargo run --release --example demotion_sim [trials]
//!
//! Assumptions: the audit window starts empty (a first graduation), every eligible request is answered locally (no other
//! question in the request forwards it, so local answers are the only audits), errors are independent, and no refit
//! changes the fit during the stream. A stream that is not demoted within `CAP` local answers stops there, so its means are
//! counted up to the cap.
use std::sync::Arc;
use understudy::rng::Xoshiro;
use understudy::understudent::{Fit, Mode, Serving};

const TARGET: f64 = 0.90;
const AUDIT_RATE: f64 = 0.10;
const CAP: usize = 100_000;

fn unif(r: &mut Xoshiro) -> f64 {
    (r.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

/// One stream; returns (demoted, local answers served, wrong local answers served), counting the answer that demoted it.
fn run(r: &mut Xoshiro, mode: Mode, bad: f64) -> (bool, usize, usize) {
    let mut s = Serving { fit: Arc::new(Fit { mode: Some(mode), ..Default::default() }), ..Default::default() };
    let mut wrong = 0;
    for n in 1..=CAP {
        // the understudent answers "no" (class 0); a bad answer is one the lead calls "yes"
        let answer = usize::from(unif(r) < bad);
        wrong += answer;
        if unif(r) < AUDIT_RATE {
            s.audit(0, answer, TARGET);
            if s.demoted {
                return (true, n, wrong);
            }
        }
    }
    (false, CAP, wrong)
}

fn main() {
    let trials: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(10_000);
    println!("audit rate {AUDIT_RATE}, window 100, minimum 20, target {TARGET}, cap {CAP} local answers, {trials} trials per row\n");
    println!("| mode | true agreement | true miss rate | P(demoted within cap) | mean audits | mean local answers | mean wrong local answers |");
    println!("|---|---|---|---|---|---|---|");
    let cells: &[(Mode, f64)] = &[
        (Mode::Symmetric, 0.50),
        (Mode::Symmetric, 0.70),
        (Mode::Symmetric, 0.75),
        (Mode::Symmetric, 0.80),
        (Mode::Symmetric, 0.85),
        (Mode::Symmetric, 0.88),
        (Mode::Symmetric, 0.90),
        (Mode::Symmetric, 0.95),
        (Mode::OneSided, 0.20),
        (Mode::OneSided, 0.10),
        (Mode::OneSided, 0.05),
        (Mode::OneSided, 0.03),
    ];
    for (i, &(mode, x)) in cells.iter().enumerate() {
        let bad = if mode == Mode::Symmetric { 1.0 - x } else { x };
        let mut r = Xoshiro::new(i as u64);
        let (mut dem, mut local, mut wrong) = (0usize, 0usize, 0usize);
        for _ in 0..trials {
            let (d, n, w) = run(&mut r, mode, bad);
            dem += usize::from(d);
            local += n;
            wrong += w;
        }
        let t = trials as f64;
        let (agree, miss) = if mode == Mode::Symmetric { (format!("{x:.2}"), "-".into()) } else { ("-".into(), format!("{x:.2}")) };
        println!(
            "| {} | {agree} | {miss} | {:.1}% | {:.1} | {:.0} | {:.0} |",
            mode.name(),
            100.0 * dem as f64 / t,
            local as f64 / t * AUDIT_RATE,
            local as f64 / t,
            wrong as f64 / t,
        );
    }
}
