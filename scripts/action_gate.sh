#!/usr/bin/env bash
# Evaluate BASE_REF and the current checkout with the same config, then gate the pair.
# action.yml runs this; locally: BASE_REF=main EVAL_CONFIG=... GATE_CONFIG=... ./action_gate.sh
#
# The base run happens in a worktree of BASE_REF, with that worktree's IMPORT_DIRS first on
# PYTHONPATH so it imports the base code rather than the head's editable install. Relative cache
# paths resolve inside each checkout, so the two sides never share cached outputs.
set -euo pipefail

: "${EVAL_CONFIG:?set EVAL_CONFIG to the run config}"
: "${GATE_CONFIG:?set GATE_CONFIG to the gate rules}"
: "${BASE_REF:?set BASE_REF to the commit to compare against}"
head=$(pwd)
# Unquoted on use on purpose: EVALKIT may be a command with arguments, e.g. "uv run evalkit".
EVALKIT="${EVALKIT:-$head/.venv/bin/evalkit}"
OUT="${OUT:-$head/.evalkit-gate}"
IMPORT_DIRS="${IMPORT_DIRS:-src .}"

rm -rf "$OUT"
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
git worktree prune

if ! git cat-file -e "$BASE_REF^{commit}" 2>/dev/null; then
  git fetch --no-tags --depth=1 origin "$BASE_REF"
fi
git worktree add --detach "$OUT/base" "$BASE_REF" > /dev/null
trap 'git worktree remove --force "$OUT/base" > /dev/null 2>&1 || true' EXIT

from_base_or_head() {  # the base commit's copy of a file; the head's when the PR adds it
  if [ -f "$OUT/base/$1" ]; then echo "$OUT/base/$1"; else
    echo "note: $1 is new in this PR; using the head copy for the base run" >&2
    echo "$head/$1"
  fi
}

pythonpath_for() {
  local dir path=""
  for dir in $IMPORT_DIRS; do path="$path${path:+:}$1/$dir"; done
  echo "$path${PYTHONPATH:+:$PYTHONPATH}"
}

evaluate() {  # evaluate <checkout dir> <config file> <run name>
  (cd "$1" && PYTHONPATH=$(pythonpath_for "$1") $EVALKIT run -c "$2" -o name="$3" \
    --output-dir "$OUT/runs" > "$OUT/$3.log")
}

evaluate "$OUT/base" "$(from_base_or_head "$EVAL_CONFIG")" base
evaluate "$head" "$head/$EVAL_CONFIG" head

# Rules come from the base commit, so a PR cannot loosen the gate it is judged by.
rules=$(from_base_or_head "$GATE_CONFIG")
set +e
$EVALKIT gate "$OUT/runs/base" "$OUT/runs/head" -c "$rules" --out "$OUT/comment.md" > /dev/null
status=$?
set -e
[ "$status" -gt 1 ] && { echo "evalkit gate crashed (exit $status)" >&2; exit "$status"; }

verdict=$([ "$status" -eq 0 ] && echo pass || echo fail)
echo "evalkit gate: $verdict (comment: $OUT/comment.md)"
if [ -n "${GITHUB_OUTPUT:-}" ]; then
  { echo "status=$verdict"; echo "exit-code=$status"; echo "comment-path=$OUT/comment.md"; } >> "$GITHUB_OUTPUT"
fi
if [ "${FAIL_ON_REGRESSION:-true}" = true ]; then exit "$status"; fi
