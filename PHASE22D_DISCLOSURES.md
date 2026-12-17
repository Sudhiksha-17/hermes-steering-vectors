# Phase 22d disclosures

- **The pirate result is not reused.** Phase 22's segment 1 found the pirate vector clean (judge-1 true-positive rate
  1.00 on its positives) but inert at L12 α0.3 (present rate 0.01). Pirate is in the held-out persona family. Choosing
  a scale, layer or extraction method on it would leak the test family into a design decision. So this diagnostic
  uses no persona or tone behaviour, and the pirate result plays no part in its rules or recommendation.
- **Seen before the predictions:** Phase 22's 3B validation and screening rates, listed in
  `PHASE22D_PREDICTION.md`.
- **The spec text was cut off after "Snapshot".** The infrastructure lines that followed in the user's message
  (relink preflight including the 32B and bge, a verified push after every arm, BLOCKED handling, a bundle, leave the
  pod running) were taken as the continuation of that sentence.
- **Smoke-test fixes (before any real run).** `phase22d_report.py` crashed on the reduced smoke grid, which had no
  topic behaviour and no α 0.6. The emotion and topic split now reads each behaviour's family, and the language count
  skips conditions that were not run. Neither change affects the full grid. `phase22d.py` itself was unchanged by the
  smoke test.
- **Post-hoc coherence check (after the results were seen).** Reading samples at the rule-3 setting (L12 α1.5)
  showed word salad that the agreed non-degeneracy measure cannot detect. `phase22d_coherence.py` (unsteered-subject
  NLL per sample) was written and run afterwards. Its thresholds (3.0 and 3.5) were chosen after seeing the data and
  are descriptive only. The pre-registered readings of rules 1–5 are reported unchanged. The coherence result informs
  only the recommendation.
