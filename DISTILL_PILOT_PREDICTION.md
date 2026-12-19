# Distillation pilot: predictions, written before any run

Report-only job: these predictions decide nothing. They are scored automatically in section 7 of `DISTILL_PILOT.md`.

| # | Prediction | Confidence | Reasoning |
|---|---|---|---|
| P1 | Method T recovers more of the prompt's effect (prompted to steered) than D at its natural norm, for most of the 30 prompts | 0.75 | T is optimised on exactly this quantity (on training questions). D is a mean difference with no fitting. |
| P2 | The median recovered share for T0 across the 30 prompts is ≥ 0.50 | 0.55 | Heyman and Vandeputte: fixed vectors capture prompts only partly. Single behaviours such as language are easy, but personas and formats depend on position. |
| P3 | Languages are the best-distilled category for T0 (highest median recovered share) | 0.45 | Phase 24 and 25a show language is a strong linear direction. Topics are a close second. |
| P4 | Formats are the worst-distilled category for T0 | 0.40 | "Begin with 'Certainly'" and list structure are position-specific, which a constant additive vector cannot express. |
| P5 | The median cosine between T seeds is ≥ 0.80 | 0.50 | The loss is smooth in v, but the vector has 3,584 dimensions and only 128 sequences. Directions the data does not constrain stay at their random start, which lowers the cosine. |
| P6 | The median cosine between D halves is ≥ 0.90 | 0.70 | Means over roughly 2,000 tokens each. |
| P7 | Random directions at T0's norm recover ≤ 0 (median) | 0.85 | A random push of that size should only add divergence. |
| P8 | D at twice its natural norm recovers more than at its natural norm, for most prompts | 0.65 | The prompt-minus-neutral activation difference is diluted by tokens the prompt barely affects, so its natural norm likely undershoots. |

Also expected, not scored: the two directions of fidelity will disagree most for personas (a steered model can produce pirate words without matching the prompted model's distribution); the empty-prompt control will give D = 0 and N/A ratios, as A2b says; and method T will take about 1 to 2 minutes per vector.
