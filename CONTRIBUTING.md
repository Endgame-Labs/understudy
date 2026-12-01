# Contributing

## Build

Requirements: Rust 1.89 or newer (the `rust-version` in `Cargo.toml`; the vendored encoder uses AVX-512 intrinsics stabilized in 1.89), and Go 1.24 or newer for the benchmark harness.

```bash
cargo build --release                                   # target/release/understudy
(cd bench && go build -o ../target/understudy-bench .)  # the benchmark harness
```

The encoder designs need the EmbeddingGemma 2 checkpoint: `target/release/understudy model fetch` downloads and verifies
it (about 1.5 GB). The `keywords`, `shape`, `memo`, and `checklist` designs need no model.

## Test

```bash
cargo test --release
(cd bench && go vet ./... && go test ./...)
```

Both suites must pass before a change is merged. CI also checks the build at the declared minimum Rust version, runs the
Rust tests on macOS, fails on any compiler warning, and runs `scripts/check-root`, which fails on a top-level file or directory that is not on its allowlist, and `scripts/smoke`, which tries the documented commands from a
clean directory with no network, credentials, or model. The integration tests are one crate, `tests/it/`, with a module per area,
so one binary is built and linked; the wall-clock latency bounds are asserted only with `UNDERSTUDY_TIMING_TESTS=1`, which the Linux CI job sets (elsewhere those tests print their numbers); `cargo test --release --test it serve::` runs one area. From a clean `target/`, the
Rust suite takes about 3.5 minutes on 8 cores. Replay benchmarks over the synthetic datasets in `data/` need no lead
calls; see [docs/examples.md](docs/examples.md).

## Pull requests

1. Fork the repository, and create a branch from `main`.
2. Keep each pull request to one change. Update the relevant page in `docs/` and [SPEC.md](SPEC.md) in the same change
   as the code.
3. Add or update tests for behavior changes.
4. Open the pull request against `main`, with a description of what changed and how it was tested.

Docs follow the writing standard in [AGENTS.md](AGENTS.md#docs): neutral third person, plain-noun headings, facts and
numbers, American spelling, and the Oxford comma. Datasets and run artifacts follow its
[data boundaries](AGENTS.md#data-boundaries).

## Security issues

Do not open a public issue for a vulnerability. Follow [SECURITY.md](SECURITY.md).

## License

Contributions are licensed under the [MIT License](LICENSE).
