# Calibration demo data

Self-written by the kit author (MIT, like the rest of the repo).

| File | What it holds |
|---|---|
| `outputs.jsonl` | Recorded answers for the 48 toy questions. Most come from the toy bot; 15 were rewritten by hand to be right in other words (`two thousand and nine`, `1.8 kg`) or subtly wrong (`47 seconds`, `Ingrid Hansen`). |
| `human_labels.jsonl` | One `pass`/`fail` label per answer, judged by hand; rewritten rows carry a `note`. |
| `pairwise_verdicts.jsonl` | A synthetic pairwise-judge log: 16 questions judged in both orders, where 5 verdicts follow the slot instead of the content. It shows the file format and what `evalkit position-bias` reports. |
