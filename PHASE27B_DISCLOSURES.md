# Phase 27b disclosures: changes after the amendments were pushed

- 2026-12-21 00:45 UTC: **Byte-fallback rule (A6.2) and Hindi, found before any run.** A unit test of `check_v2.py` on a
  hand-written Hindi sentence (not any evaluation reply) showed that the literal byte-fallback rule fires on ordinary
  Hindi. Qwen's vocabulary splits many Devanagari characters into partial-byte tokens: 24 of 39 tokens, in runs of 4 to
  10. As A18 requires, the check is **not** changed before stage 0. Stage 0 runs with the rule exactly as pushed, and
  the rule is corrected on the development set, which contains Hindi. Stage 0's French and Chinese known-good set is
  not affected. The known-bad sets may be failed more easily in Hindi, which is why the frozen check is re-checked
  against stage 0 (A18).
- 2026-12-21 00:45 UTC: **Smoke test (A30).** It ran every stage on substitute replies (Phase 27a half-data B and 0.9×,
  French, Hindi, Japanese), with tiny bars and scratch output. It found no code bug. Its numbers are not used.
