#!/usr/bin/env bash
# usage: ci/check-layers-test.sh
#
# The test of check-layers.sh: each case breaks, or leaves alone, a scratch copy of the workspace
# and pins what the check says of it.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(dirname "$here")
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
failed=0

fresh() {
  rm -rf "$scratch/ws"
  mkdir "$scratch/ws"
  cp -R "$repo/Cargo.toml" "$repo/Cargo.lock" "$repo/CONTRIBUTING.md" "$repo/crates" "$repo/testing" "$scratch/ws/"
}

# add <crate> <manifest table> <dependency line>: a new table is appended, one there is extended.
add() {
  local manifest="$scratch/ws/crates/$1/Cargo.toml"
  if grep -qxF "[$2]" "$manifest"; then
    sed -i.orig "/^\[$2\]\$/a\\
$3
" "$manifest"
  else
    printf '\n[%s]\n%s\n' "$2" "$3" >>"$manifest"
  fi
}

# expect <pass|fail> <case> [text the output holds]
expect() {
  local got=pass output
  output=$("$here/check-layers.sh" "$scratch/ws" 2>&1) || got=fail
  if [ "$got" != "$1" ] || ! grep -qF "${3:-}" <<<"$output"; then
    echo "FAILED: $2: expected $1 with '${3:-}', got $got:"
    echo "$output"
    failed=1
  else
    echo "ok: $2"
  fi
}

fresh
expect pass "the workspace as it is"

fresh
add tutti-dsp-noise dependencies 'tutti-dsp-window = { workspace = true, optional = true }'
expect fail "an optional sideways dependency" \
  "tutti-dsp-noise (level 0) depends on tutti-dsp-window (level 0) [optional]"

fresh
add tutti-dsp-noise dependencies 'tutti-dsp-window.workspace = true'
expect fail "a sideways dependency" \
  "tutti-dsp-noise (level 0) depends on tutti-dsp-window (level 0): a"

fresh
add tutti-dsp-lti build-dependencies 'tutti-dsp-window.workspace = true'
expect fail "a sideways build dependency" \
  "tutti-dsp-lti (level 0) depends on tutti-dsp-window (level 0) [build]"

fresh
add tutti-dsp-lti dev-dependencies 'tutti-dsp-window.workspace = true'
expect pass "a sideways dev-dependency"

fresh
add tutti-dsp-noise dependencies 'tutti-dsp-fixtures.workspace = true'
expect fail "a dependency on a testing crate" \
  "tutti-dsp-noise depends on tutti-dsp-fixtures, which has no level"

fresh
sed -i.orig 's/^| 0 | \[`tutti-dsp-noise`\]/| 1 | [`tutti-dsp-noise`]/' "$scratch/ws/CONTRIBUTING.md"
expect fail "a row above its crate's level" \
  "tutti-dsp-noise is at level 1 in the CONTRIBUTING.md table; its dependencies put it at level 0"

fresh
sed -i.orig '/^| 0 | \[`tutti-dsp-chaos`\]/d' "$scratch/ws/CONTRIBUTING.md"
expect fail "a crate with no row" "tutti-dsp-chaos has no row in the CONTRIBUTING.md table"

exit $failed
