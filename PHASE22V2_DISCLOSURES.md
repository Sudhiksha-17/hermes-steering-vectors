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

## Amendment 3, code smoke test before gate B (2026-12-18)

Before gate B's D stage ran, I tested the training and D code on one gate A vector (food), 16 prompts, with
throwaway outputs that are not used anywhere. What I saw:

- **The code is correct:** seed 0 reproduced the stored food vector exactly (difference norm 0.0).
- **The half-data vectors are far apart:** cos(A, B) = 0.25, and cos(bank, A) = 0.70.
- **D values, in nats per token:**

  | pair | D |
  |---|---|
  | D(A‖B), the seed pair | 0.66 |
  | D(food‖A) | 0.32 |
  | D(food‖B) | 0.37 |
  | D(food‖ocean) | 0.57 |
  | D(food‖joy) | 0.76 |
  | D(food‖random) | 1.24 |
  | D(food‖French) | 3.84 |

- **What this suggests:** if it holds across candidates, the item 51 reference (half-data seed pairs) will be high
  enough that many near neighbours fail G2. The alternative reference D(bank‖half), which item 51 reports as a
  sensitivity, would be about half as large.
- **I changed nothing.** Amendment 3 is frozen as pushed. Both outcomes will be reported, and the user decides.
