# Phase 18 in-language control: disclosures

Deviations from the code as pre-registered. No rule was changed.

**D1 (2026-12-19, 17:57 UTC): plain code bug, Spanish residual norm.** The closure stage failed twice in a row with
the same error (`TypeError: Tensor * NoneType` in `target`) at the Spanish cell. `vectors/spanish_L12.pt` has no saved
residual norm. Phase 18 (`phase18_train.py`) computed this norm at run time with `build_vectors.residual_norm` on the
first 64 training WildChat prompts with the neutral system prompt, and did not save it. Its logs give 59.323 for all
three Spanish runs. The fix: `target` now computes the norm with the same recipe and stops with an error unless the
result is within 0.01 of the logged 59.323. The three cells already finished were not affected (their files carry a
norm). No threshold, cell, prompt or seed changed.
