# Releasing

Understudy follows [Semantic Versioning](https://semver.org/). Tags are `vX.Y.Z`. Before 1.0, a patch release
(`0.1.1`) contains fixes only, and a minor release (`0.2.0`) adds features or changes behavior. A version with a
pre-release suffix (`0.2.0-rc.1`) is published as a GitHub pre-release.

Pushing a tag runs the cargo-dist [Release](.github/workflows/release.yml) workflow. It builds the archives for
x86_64 and aarch64 Linux and macOS, the SHA-256 checksums, the shell installer, and the Homebrew formula, and creates the
GitHub release with the tag's [CHANGELOG.md](CHANGELOG.md) section as its notes. When it succeeds, three workflows
follow it:

| workflow | publishes |
|---|---|
| [deb](.github/workflows/deb.yml) | `understudy_X.Y.Z_amd64.deb` and `understudy_X.Y.Z_arm64.deb`, uploaded to the release |
| [docker](.github/workflows/docker.yml) | `ghcr.io/endgame-labs/understudy:X.Y.Z`, plus `latest` (or `preview` for a pre-release) |
| [Publish Homebrew formula](.github/workflows/publish-homebrew.yml) | `Formula/understudy.rb` in `Endgame-Labs/homebrew-oss` |

## Publishing while the token is read-only

An Endgame-Labs organization policy makes every workflow's `GITHUB_TOKEN` read-only. The Release workflow still builds
every artifact, but its `host` job fails at "Create GitHub Release" with HTTP 403 (`Resource not accessible by
integration`), and deb, docker, and the Homebrew formula, which run only after a successful Release, do not start.
Until the policy changes, a maintainer with write access publishes the release by hand from that run's artifacts: they
create the release for the tag with the changelog section as its notes, upload the artifacts after checking their
checksums, and run the deb, docker, and Homebrew workflows for the tag with `workflow_dispatch` or by hand. Step 7 below
then means: wait until the Release run's build jobs have succeeded, and hand the tag to that maintainer.

## Changelog

Every change that a user can see adds a line under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md), in the same
commit as the change, under one of `Added`, `Changed`, `Deprecated`, `Removed`, `Fixed`, or `Security`. Each line names
its issue, for example `(#16)`.

## Steps

1. Start from an up-to-date `main` with a clean tree and green CI:

   ```bash
   git switch main && git pull --ff-only && git status --short
   ```

2. Move the changelog entries. Rename `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD` (the UTC date), add a new empty
   `## [Unreleased]` above it, and add the link line at the bottom:

   ```text
   [X.Y.Z]: https://github.com/endgame-labs/understudy/releases/tag/vX.Y.Z
   ```

   Point the `[Unreleased]` link at `compare/vX.Y.Z...HEAD`.

3. Bump the version. `scripts/set-version` updates `Cargo.toml`, `Cargo.lock`, and the pinned install commands in
   `README.md` and `docs/install.md`, then lists any other file that still mentions the old version:

   ```bash
   scripts/set-version X.Y.Z
   ```

4. Run the tests and check the release plan. `dist plan` reads the changelog section for the new version; it fails when
   the section is missing or does not parse.

   ```bash
   cargo test --release
   (cd bench && go vet ./... && go test ./...)
   dist plan --tag vX.Y.Z
   ```

5. Commit and push the release commit, then wait for CI on it to pass:

   ```bash
   git commit -am "Release vX.Y.Z"
   git push origin main
   ```

6. Tag the release commit and push the tag:

   ```bash
   git tag -a vX.Y.Z -m "Release vX.Y.Z"
   git push origin vX.Y.Z
   ```

7. Watch the workflows until Release, deb, docker, and Publish Homebrew formula have all finished with `success`:

   ```bash
   curl -s 'https://api.github.com/repos/Endgame-Labs/understudy/actions/runs?per_page=10' \
     | jq -r '.workflow_runs[] | [.name, .head_branch, .status, .conclusion] | @tsv'
   ```

8. Verify the release:

   ```bash
   curl -s https://api.github.com/repos/Endgame-Labs/understudy/releases/tags/vX.Y.Z \
     | jq -r '.prerelease, .body, (.assets[].name)'
   ```

   - The notes match the changelog section.
   - The assets are the four `.tar.xz` archives with their `.sha256` files, `sha256.sum`, `source.tar.gz` with its
     `.sha256`, `understudy-installer.sh`, `understudy.rb`, `dist-manifest.json`, and both `.deb` packages.
   - The installer and the image report the new version:

     ```bash
     curl -fsSL https://github.com/endgame-labs/understudy/releases/download/vX.Y.Z/understudy-installer.sh | sh
     understudy --version
     docker run --rm ghcr.io/endgame-labs/understudy:X.Y.Z --version
     ```

## A failed release

A published tag is never deleted or moved. If a workflow fails:

- A transient failure (a runner or network error) is re-run from the Actions page by someone with write access, or for
  deb, docker, and the Homebrew formula with `workflow_dispatch` and the tag as input.
- A failure that needs a code or workflow change, or a Release run that cannot be re-run, is fixed on `main` and shipped
  as the next patch release. The failed version keeps its tag and its changelog section, and the next section says that
  it carries those changes.
- `release.yml` is generated by `dist init` and then edited by hand (the plan job retries the dist download), with
  `allow-dirty = ["ci"]` in `dist-workspace.toml`. After regenerating it, re-apply the edit.
