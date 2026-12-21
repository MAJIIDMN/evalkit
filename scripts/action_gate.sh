#!/usr/bin/env bash
# Evaluate BASE_REF and the current checkout with the same config, then gate the pair.
# action.yml runs this; it also works locally: BASE_REF=main EVAL_CONFIG=... GATE_CONFIG=... ./action_gate.sh
#
# Each run imports its own code: the base run executes inside a worktree of BASE_REF with that
# worktree's IMPORT_DIRS first on PYTHONPATH, ahead of the project's editable install.
# Each side has its own cache under CACHE_DIR: the cache key covers config and input, not code, so
# a shared cache would replay base outputs for a PR that only changed code.
set -euo pipefail

: "${EVAL_CONFIG:?set EVAL_CONFIG to the run config}"
: "${GATE_CONFIG:?set GATE_CONFIG to the gate rules}"
: "${BASE_REF:?set BASE_REF to the commit to compare against}"
head=$(pwd)
EVALKIT="${EVALKIT:-$head/.venv/bin/evalkit}"
OUT="${OUT:-$head/.evalkit-gate}"
IMPORT_DIRS="${IMPORT_DIRS:-src .}"
CACHE_DIR="${CACHE_DIR:-$OUT/cache}"

rm -rf "$OUT/base" "$OUT/runs"
mkdir -p "$OUT" "$CACHE_DIR"
OUT=$(cd "$OUT" && pwd)
CACHE_DIR=$(cd "$CACHE_DIR" && pwd)
git worktree prune

if ! git cat-file -e "$BASE_REF^{commit}" 2>/dev/null; then
  git fetch --no-tags --depth=1 origin "$BASE_REF"
fi
git worktree add --detach "$OUT/base" "$BASE_REF" > /dev/null
trap 'git worktree remove --force "$OUT/base" > /dev/null 2>&1 || true' EXIT

pythonpath_for() {
  local dir path=""
  for dir in $IMPORT_DIRS; do path="$path${path:+:}$1/$dir"; done
  echo "$path${PYTHONPATH:+:$PYTHONPATH}"
}

evaluate() {  # evaluate <checkout dir> <run name>
  (cd "$1" && PYTHONPATH=$(pythonpath_for "$1") $EVALKIT run -c "$EVAL_CONFIG" \
    -o name="$2" -o cache.path="$CACHE_DIR/$2" --output-dir "$OUT/runs" > "$OUT/$2.log")
}

evaluate "$OUT/base" base
evaluate "$head" head

set +e
$EVALKIT gate "$OUT/runs/base" "$OUT/runs/head" -c "$GATE_CONFIG" --out "$OUT/comment.md" > /dev/null
status=$?
set -e
[ "$status" -gt 1 ] && { echo "evalkit gate crashed (exit $status)" >&2; exit "$status"; }

verdict=$([ "$status" -eq 0 ] && echo pass || echo fail)
echo "evalkit gate: $verdict (comment: $OUT/comment.md)"
if [ -n "${GITHUB_OUTPUT:-}" ]; then
  { echo "status=$verdict"; echo "exit-code=$status"; echo "comment-path=$OUT/comment.md"; } >> "$GITHUB_OUTPUT"
fi
if [ "${FAIL_ON_REGRESSION:-true}" = true ]; then exit "$status"; fi
