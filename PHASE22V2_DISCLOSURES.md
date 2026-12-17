# Phase 22 v2 disclosures

- **Smoke test (scratch only, after the pre-registration push at `78185c1`, before any real run).** Gate A ran with 2
  behaviours, 1 language, 2 controls and 8 texts and samples each. Its numbers are not reported.
- **Code changes after the pre-registration push, before any real run:**
  - `phase22v2.py` now records stage timings (texts, training, samples, judging) in the gate-A output, for the
    gate-B cost projection. This is recording only.
  - `phase22v2_report.py` (the report generator, which only formats) was written after pre-registration. It was
    fixed to handle the smoke run's missing vectors, and writes to the scratch directory in smoke mode.
  - No threshold, split, judge prompt or rule changed.
- **The reader is the agent (Claude), not blind to the condition.**
