//! The integration tests, one crate (one binary to build and link): each module is one area. Run one area with
//! `cargo test --release --test it serve::`.

mod auto;
mod capture;
mod chat;
mod clef;
mod demo;
mod decisions;
mod designs;
mod eval_labels;
mod grouped;
mod lazy_auto;
mod merged;
mod metrics;
mod pilot;
mod process;
mod real_model;
mod rules;
mod sequential;
mod serve;
mod timing;
mod train_cap;
mod understudent;
mod understudents;
mod wave2;
