# Phase 25a predictions, written before any run

Confidences are my probabilities that the statement turns out true. They are scored automatically in section 7 of `PHASE25A_RESULTS.md` (`report_25a.predictions`).

| # | Prediction | Confidence | Reasoning |
|---|---|---|---|
| P1 | The recommended setting is **D at layer 20** | 0.40 | Both changes point the same way in the literature (CLaS-Bench, Michaelov et al. on Qwen 2.5 7B). Other outcomes: M at L20 0.15, D at L9 0.10, M at L9 0.10, no setting works 0.25. |
| P2 | At least one setting **works** (≥ 4 of 6 languages at success ≥ 0.50) | 0.70 | Phase 24's 14B-text vectors already passed coherence in 22 of 23 languages at layer 9 and stayed on topic. The four-check rule is stricter, though, and Turkish and Hindi may hold some settings back. |
| P3 | Method effect at layer 20 (D minus M) is **positive** | 0.60 | Difference-of-means on web text has no "reply to an unrelated question" training signal to distort it. But M is trained directly to produce the language. |
| P4 | ... and its 90% interval **excludes zero** in D's favour | 0.35 | Six languages and 64 questions give wide intervals. |
| P5 | Layer effect for D (20 minus 9) is **positive** | 0.70 | Michaelov et al. find difference-of-means best in the final third of layers on this model. |
| P6 | Layer effect for M (20 minus 9) is **positive** | 0.55 | A trained vector can adapt to either layer; a weak lean towards the later layer. |
| P7 | D's half-window cosine is **≥ 0.95** for every language at both layers | 0.80 | 256 windows of about 190 tokens each is a lot of averaging; language identity is a dominant direction. |
| P8 | Some setting's best α is at the **edge** of the grid (0.2 or 1.0) for some language | 0.60 | The grid is a guess (§1.2), and with 24 setting-language pairs at least one edge is likely. |
| P9 | The verbalizer **passes its sanity check** (≥ 5 of 10 in ≥ 4 languages) | 0.65 | It was trained on WildChat and FineWeb activations, which include many languages. A single last-token activation may say more about the topic than the language, though. |
| P10 | Descriptions of the steering vectors name the right language in **≥ 50%** (pooled over languages) | 0.40 | Steering directions are differences, not activations. Rescaled to norm 150 they may be off the verbalizer's training distribution. D vectors are closer to activation statistics than M vectors. |
| P11 | Verbalizer prompts reach closure **within 10 points of the oracle** in ≥ 4 of 6 languages | 0.35 | Conditional on descriptions naming the language, the 14B usually writes a "respond in X" style prompt, which should be close to the oracle. Unconditionally lower. |

Also expected, not scored: the instructed reference will be least reliable for Turkish and Hindi; correctness on MGSM will drop under steering more for M than for D; and the secondary D variant (minus the all-language mean) will be within ±0.10 of the primary D's success.
