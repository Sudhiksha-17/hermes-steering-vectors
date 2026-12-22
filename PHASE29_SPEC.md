# Phase 29 (slim): replicate the matching measure and widen it to more vectors

Status: specification. Nothing runs until `PHASE29_SPEC.md`, `PHASE29_AMENDMENTS.md` and `PHASE29_PREDICTION.md` are pushed and verified. Branch `phase29` from the current `phase28` head.

## 0. Why, and what is deliberately left out

Phase 28 validated a paired classifier two-sample test as a matching measure (same-vector comparisons at chance, steered against unsteered near 1, near-copies inside the margin, a known-answer test in the right direction). Before the first translator test (Phase 30), this phase does only what changes the next decision:

1. **Replicate** Phase 28 on fresh questions and seeds.
2. **Widen** to more vectors (four new languages plus Russian and Japanese, and four format behaviours), so the translator has more than a handful of vectors to train and test on, and so we know where plain prompts are hard to distinguish from vectors.
3. **Report against M** (a same-language different vector) as a paired AUC difference, so "got the language right" cannot inflate results.

**Deferred to a single robustness phase before write-up** (not run here): a fine-tuned classifier with seeds, a second embedding model, 512-token comparisons, and multiplicity adjustments. The results file says these were deferred.

The claim stays **distributional distinguishability under these representations and sample sizes**. **Nothing here is human-validated.**

## 1. Untested adaptations (flagged for the user)

1. **Strength for new languages** chosen by a judge-free, behaviour-only rule, on screening questions separate from the evaluation set (§4.2).
2. **M vectors for new languages,** trained with the Phase 25a recipe on the Phase 23a 14B texts, with α chosen by the same rule.
3. **Format vectors** from the distillation pilot's trained vectors (layer 20), rebuilt deterministically as in Phase 28.
4. **Relative classifier distinguishability against M,** reported as a paired AUC difference; the ratio is descriptive only (§6).
5. **Per-domain gating:** a domain failing its gates is excluded and reported, without stopping the others (§8).
6. **Replication reported as a difference with uncertainty** (§9.1).

## 2. Rules

- Every threshold, margin and reading here is fixed before any run. Implementation choices go in the amendments first.
- **Do not stop to ask the user anything.** Where something is ambiguous, take the conservative choice, record it, and continue.
- No rule changes after the amendments; deviations go to `PHASE29_DISCLOSURES.md`.
- **Margins are computed and pushed before any prompt comparison.**
- Every number that decides or reports anything is saved after each stage. `N/A`, never `0`. Out-of-fold predictions are saved for every comparison.
- Push and verify after every stage. **Do not stop the pod at the end.**

## 3. Questions

- **600 new English WildChat evaluation questions,** disjoint from every question used in Phases 25a to 28 (checked mechanically, as Phase 28 did). The same 600 for every condition.
- **64 separate screening questions** for the strength rule (§4.2), disjoint from the 600 and from every earlier phase.

## 4. Domains and conditions

### 4.1 Replication: French, Chinese, lowercase

Exactly the Phase 28 conditions (TA, TB, HA, HB, T11, M, PE, PI, U, R; and SA, SB, S1, P, U, R), with new seeds.

### 4.2 New languages: Spanish, German, Italian, Portuguese, Russian, Japanese

- **Vectors:** difference-of-means at layer 9 from the Phase 24 FineWeb-2 windows, minus the English windows, as Phase 25a; half-data vectors from disjoint halves.
- **Strength (behaviour-only rule):** for Spanish, German, Italian and Portuguese, the smallest α in {0.2, 0.3, 0.4, 0.6} at which lingua assigns at least 85% of replies to the target language, on the 64 screening questions. Repetition is reported as a descriptor at every α, never used for selection. Russian and Japanese reuse their Phase 25a α. If no α qualifies, the language is excluded and reported.
- **This rule does not make interventions equally strong.** Results describe the vectors as **calibrated to the same target-language-share criterion**, and the descriptors show how they differ.
- **M:** the trained vector (method M, seed 0, layer 9) on the Phase 23a 14B texts, with α chosen by the same rule on the same screening questions. Russian and Japanese reuse their Phase 25a M.
- **In-language one-liners:** Russian and Japanese reuse Phase 27a's; the others are written by Qwen2.5-14B with the identical Phase 26 instruction.
- **Conditions:** as Phase 28 (TA, TB, HA, HB, T11, M, PE, PI, U, R).

### 4.3 Formats: bullet list, numbered list, opening with "Certainly", under 50 words

The distillation pilot's trained vectors (method T, layer 20, seeds 0 and 1) for `Format every answer as a bulleted list.`, `Format every answer as a numbered list.`, `Begin every answer with the word 'Certainly'.` and `Keep every answer under 50 words.`, rebuilt with the pilot's code and checked against the pilot's norms and losses. Conditions per format: SA, SB, S1, P (the source prompt), U, R. **Exact checks:** the pilot's definitions (A13).

## 5. Representations, classifier and bootstrap

- **Representations,** each reported separately: bge-m3 embeddings; character n-grams; combined.
- **The combined pipeline, frozen in the amendments before generation:** each bge-m3 embedding L2-normalised; character n-grams as TF-IDF with sublinear term frequency and L2-normalised rows, vocabulary and IDF fitted inside each training fold; each block standardised with a scaler fitted inside each training fold, then the character block multiplied by √(d_embedding ÷ d_character) so both blocks contribute equal total variance; the same fixed regularisation as the single representations. All preprocessing happens inside the training fold.
- **Classifier:** logistic regression, the Phase 28 settings, grouped 5-fold cross-validation by question.
- **Bootstrap:** 2,000 resamples of question IDs with replacement, keeping both conditions' replies for each drawn ID; repeated IDs count as many times as drawn (multiplicity kept as weights; nothing deduplicated). For any paired difference, both AUCs are computed on the identical resampled multiset of question IDs.
- **Permutation test:** 500 within-question label swaps, one-sided. Raw p-values only; with many comparisons, results avoid blanket claims and list exceptions.

## 6. Scores

- **Normalised distinguishability** (as Phase 28): (AUC(X) − AUC(same)) ÷ (AUC(U) − AUC(same)).
- **Relative classifier distinguishability against M** (languages only): the paired difference **ΔM = AUC(X) − AUC(M)**, per representation, with a 90% paired bootstrap interval. ΔM below 0 with its interval below 0 means only: under this representation and classifier, X is less distinguishable from the target than M is. AUC is not a distance; this is not a claim of behavioural closeness.
- **The ratio** (AUC(X) − AUC(same)) ÷ (AUC(M) − AUC(same)) is descriptive only, reported only where AUC(M) − AUC(same) ≥ 0.10, otherwise `N/A`.
- **Within the margin:** as Phase 28.

## 7. Descriptors (numbers, never pass/fail)

Languages: target share, switching, foreign-script share, English share, length, truncation rate. Formats: the exact check's rate, length, truncation rate. Screening: target share and repetition at every α.

## 8. Stages

**Stage 1: screening and vectors.** Run the strength rule, train the new M vectors, rebuild the format vectors and check them against the pilot.

**Stage 2: generate** all conditions on the 600 questions; check counts.

**Stage 3: gates and margins, per domain.** For each domain and every representation: same-vector AUC at most **0.60** with permutation p at least 0.05; AUC against U and against R at least **0.90** on the combined representation (character n-grams also for lowercase). **A domain that fails is excluded and reported; the run continues.** Margins computed and pushed before Stage 4.

**Stage 4: comparisons** for every passing domain: AUC, interval, p, normalised score, ΔM (languages), within-margin, per representation; plus the descriptors.

## 9. Readings (fixed now)

1. **Replication (French, Chinese, lowercase):** for each prompt comparison and representation, **Δrep = S(Phase 29) − S(Phase 28)** for the normalised score, with a 90% interval from independent cluster bootstraps of each phase's out-of-fold predictions (Phase 28's recomputed from its saved replies with the frozen pipeline if not saved; any difference from its reported AUCs is disclosed). Labelled **"within practical tolerance"** if |Δrep| ≤ 0.05, **"equivalent within ±0.10"** if the whole interval lies inside [−0.10, +0.10], otherwise **"not replicated within tolerance,"** with direction. Neither label is called statistical replication on its own.
2. **Map:** for every language and format, each prompt's normalised score and (languages) ΔM, with descriptors saying what differs. A prompt is **"hard to distinguish from the vector"** if its combined normalised score is at most 0.15 and, for languages, its combined ΔM interval lies entirely below 0. Never "matches" or "equivalent."
3. **Vectors available for Phase 30:** list every domain that passed its gates, with its vector, α or norm, and best prompt.

## 10. Review pass (done before launch)

| Question | Answer |
|---|---|
| **Can each gate be met?** | Same-vector ≤ 0.60: met in every Phase 28 domain (0.49 to 0.53). Sensitivity ≥ 0.90: met for languages. For formats, a weak vector (the pilot's under-50-words vector was only partly effective) may not separate from U at 0.90; per-domain gating excludes and reports it without stopping the run. |
| Can strength selection leak or use quality? | No: separate screening questions, target-language share only. |
| Can margins be tuned to prompts? | No: computed and pushed first. |
| Is the M comparison overclaimed? | No: reported as ΔM with a paired interval, worded as relative distinguishability; the ratio is descriptive and guarded. |
| Is the combined representation dominated by one block? | No: blocks are standardised and variance-balanced inside each fold. |
| Could one failure stop everything? | No: per-domain exclusion only. |
| Is anything here not needed for the next decision? | The deferred robustness items were removed for that reason (§0). |

## 11. Pre-mortem

| Stage | Most likely outcome | Most likely failure | Can we tell the failure from a real result? |
|---|---|---|---|
| Replication | Phase 28 scores replicate within tolerance | A new question sample shifts scores | Yes: Δrep with interval, per comparison |
| Strength rule | All four new languages qualify | One needs α above 0.6 | Yes: excluded and reported |
| Format gates | Most pass | Weak vectors fail sensitivity | Yes: reported as too weak to evaluate |
| Map | Prompts hard to distinguish for some languages and formats, not others | Hard to say *why* | Partly: per-representation results and descriptors locate the difference |

## 12. Output

`PHASE29_RESULTS.md`, in plain language: screening results; gates and margins per domain; replication (Δrep, intervals, labels, share of each label); for every domain, the comparison table per representation; the map; the vectors available for Phase 30; descriptors; predictions against outcomes; each adaptation in §1 and what the data said; the list of deferred robustness checks; a plain statement that nothing here is human-validated.

## 13. Infrastructure and monitoring

Pushes with the existing credentials, never printed. A driver script handles restarts (`timeout 6h` per segment) independently of the session. Monitoring every 15 minutes, with notes in `/workspace/MONITOR.md`; plain code bugs fixed with a disclosure, never a rule change. At the end: push and verify every branch, write and verify the bundle to `/workspace/phase29_backup`, update `/workspace/OVERNIGHT_STATUS.md`. **Leave the pod running.** On a failed push or bundle, write `PHASE29_BLOCKED.txt`.

## 14. Budget

About 70,000 replies at 128 tokens plus screening and four M vectors: about 1 to 1.5 GPU hours. Embeddings: minutes. Classifiers, bootstraps and permutations on the CPU. Capped at 2 GPU hours.

## 15. Predictions

`PHASE29_PREDICTION.md`, before any run, with numeric confidences for: which domains pass their gates; the chosen α per new language; Δrep and its label for each Phase 28 prompt comparison; each prompt's normalised score and ΔM; and which prompts are "hard to distinguish from the vector."
