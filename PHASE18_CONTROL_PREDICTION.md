# Phase 18 in-language control: predictions, written before any run

Scored automatically in section 4 of `PHASE18_CONTROL.md`.

| # | Prediction | Confidence | Reasoning |
|---|---|---|---|
| P1 | The reproduction check matches (51.5 and 62.9 to one decimal) | 0.85 | Same code, seeds, batch sizes and weights. GPU kernels can differ in the last bits between sessions, and a 0.05-point drift would break a one-decimal match. |
| P2 | Japanese: share recovered ≥ 0.80 at **both** α (mainly explained) | 0.40 | The translator's prompts are long, polite Japanese paragraphs. A one-line Japanese request removes the English-prompt mismatch but not the register and style the translator also carries. |
| P3 | Japanese: share ≥ 0.20 at both α (at least partly explained) | 0.80 | Writing the prompt in Japanese is the single most visible difference from the English search prompt. |
| P4 | Italian and Spanish: share ≥ 0.80 at both (mainly explained) | 0.55 | Phase 18 found that a 44-character Spanish prompt scored the same as a 139-character one, which points to the language, not the content. |
| P5 | At least 3 of the 4 cells read "mainly explained" | 0.40 | Combines P2 and P4. |
| P6 | Some in-language prompt raises closure over the search prompt while lowering the reply-language rate | 0.60 | Wjas2 already did (53% against 92.5%). In-language prompts may match the steered model's mixed-language replies better than a strict "always answer in X" rule. |

Also expected, not scored: the in-language rung 3a will score between the one-liner and the translator prompts at the Japanese cells.
