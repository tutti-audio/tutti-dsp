# Releasing

The crates of this repository depend on `tutti-units`, `tutti-buffers` (with `tutti-spectrum`)
and `tutti-rt-capped-vec`, which are git dependencies pinned by revision until they are published,
and crates.io refuses a crate with a git dependency. Release order: those crates first, then the
crates here in dependency order (release-plz does the last step: the level-0 crates, then each
level above them).

## Secrets and switches

- `CARGO_REGISTRY_TOKEN` (repository secret): publishes to crates.io.
- `RELEASE_PLZ_TOKEN` (repository secret): a personal access token or GitHub App token with contents
  and pull-requests write. The release PR is opened with it, because a pull request opened with
  `GITHUB_TOKEN` triggers no workflow and the required `CI result` check would never run on it.
- `RELEASE_ENABLED` (repository variable): both jobs of `release.yml` are held until it is `true`.

## After the upstream crates are published

Make these changes in one pull request, before the first release:

1. In the root `Cargo.toml`, replace each `git` + `rev` entry (`tutti-units`, `tutti-test-support`,
   `tutti-music`, `tutti-buffers`, `tutti-spectrum`, `tutti-rt-capped-vec`) by the published
   version. `tutti-test-support` is `publish = false` upstream and stays a git dev-dependency
   without a `version`, so cargo strips it from a published manifest.
2. In `deny.toml`, remove the `allow-git` list.
3. In `.github/workflows/ci.yml`, remove `continue-on-error` from the `cargo package --workspace`
   step, and the step that checks the revisions agree.

Until then the `package` job checks the manifests (the files of each package, at most five
keywords of at most 20 characters, one revision per upstream repository) and `cargo package` itself
cannot resolve the git dependencies.
