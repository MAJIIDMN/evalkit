#!/usr/bin/env bash
# Gate 5 deliberately degraded and 3 neutral candidates against the toy baseline.
# Exits 1 unless at least 4 of 5 bad candidates fail the gate and no neutral one does (PRD targets).
set -uo pipefail

RUN="${RUN:-uv run --no-sync}"
OUT="${OUT:-runs/demo}"
GATE="${GATE:-configs/gate.yaml}"

$RUN evalkit run -c configs/toy.yaml --output-dir "$OUT" > /dev/null || exit 1

caught=0 bad=0 false_alarms=0 neutral=0
printf '\n| Candidate | Kind | Gate | Failed rules |\n|---|---|---|---|\n'
for cfg in configs/bad/*.yaml configs/neutral/*.yaml; do
  name=$(basename "$cfg" .yaml)
  kind=$(basename "$(dirname "$cfg")")
  $RUN evalkit run -c "$cfg" --output-dir "$OUT" > /dev/null || exit 1
  $RUN evalkit gate "$OUT/toy" "$OUT/$name" -c "$GATE" --out "$OUT/$name/pr_comment.md" > /dev/null
  status=$?
  [ "$status" -gt 1 ] && { echo "gate crashed on $name (exit $status)"; exit 1; }
  failed=$(grep -E '^\| [a-z_]+ \| fail \|' "$OUT/$name/pr_comment.md" | cut -d'|' -f2 | xargs | tr ' ' ',')
  verdict=$([ "$status" -eq 1 ] && echo FAIL || echo pass)
  printf '| %s | %s | %s | %s |\n' "$name" "$kind" "$verdict" "${failed:--}"
  if [ "$kind" = bad ]; then
    bad=$((bad + 1)); [ "$status" -eq 1 ] && caught=$((caught + 1))
  else
    neutral=$((neutral + 1)); [ "$status" -eq 1 ] && false_alarms=$((false_alarms + 1))
  fi
done

printf '\nRegressions caught: %d/%d. False alarms: %d/%d.\n' "$caught" "$bad" "$false_alarms" "$neutral"
printf 'PR comments: %s/<candidate>/pr_comment.md\n' "$OUT"
[ "$caught" -ge 4 ] && [ "$false_alarms" -eq 0 ]
