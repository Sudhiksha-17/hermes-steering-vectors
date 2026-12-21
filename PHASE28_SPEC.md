# Phase 28: validating the matching measure (paired classifier two-sample test), pilot

Status: specification. Nothing runs until `PHASE28_SPEC.md`, `PHASE28_AMENDMENTS.md` and `PHASE28_PREDICTION.md` are pushed and verified. Branch `phase28` from the current `phase27d` head.

> Recorded verbatim as given. One later user instruction overrides §3, §14 and §15's "leave the pod running": **shut the pod down automatically after it is done** (see `PHASE28_AMENDMENTS.md` F1).

## 0. Question and framing

The project asks whether a system prompt can make the unsteered model behave the way a steered model does. Earlier phases drifted into judging output *quality*. This phase returns to the actual question and tests a **matching measure**: can a classifier tell the prompted model's replies from the steered model's replies to the same questions?

**What this phase claims, and does not.** Its result is **distributional distinguishability under the stated representations and sample sizes**, not "behavioural equivalence." A classifier failing to separate two conditions does not prove them identical; it is read against a margin set by how distinguishable two samples of the *same* vector are.

This is a **pilot**: two languages (French and Chinese, where text is cleanest) and one behaviour with an exact check (lowercase). Coherence is measured in a later phase, once this measure is validated.

**No human validation** is part of this phase. Every result says so.

## 1. Sources

- **Classifier two-sample test:** Lopez-Paz and Oquab, *Revisiting Classifier Two-Sample Tests*, ICLR 2017.
- **MAUVE:** Pillutla et al., NeurIPS 2021; JMLR 2023. Supplementary only (§6.5): its authors recommend thousands of samples per distribution.
- **External review** of the proposal (recorded in the amendments): pair by question, report representations separately, set an equivalence margin in advance, treat MAUVE as supplementary, add an exact-check behaviour, report descriptors and truncation.

## 2. Untested adaptations (flagged for the user)

1. **Using a classifier two-sample test to compare two model conditions** (steered and prompted) rather than model and reference data.
2. **Pairing by question** with grouped cross-validation, cluster bootstrap and within-question label-swap permutations (§6).
3. **The equivalence margin** taken from same-vector comparisons (§7).
4. **The representations:** bge-m3 embeddings and character n-grams.
5. **The lowercase vector from the distillation pilot,** at layer 20, as the exact-check behaviour (§5). It was trained at a different layer from the language vectors.

## 3. Rules

- Every threshold, margin and reading here is fixed before any run. Implementation choices go in the amendments first.
- **Do not stop to ask the user anything.** Where something is ambiguous, take the conservative choice, record it, and continue.
- No rule changes after the amendments; deviations go to `PHASE28_DISCLOSURES.md`.
- **The equivalence margin is computed and pushed before any prompt comparison is computed.**
- Every number that decides or reports anything is saved after each stage. `N/A`, never `0`, for a metric with no input.
- Push and verify after every stage.
- **Do not stop the pod at the end.**

## 4. Questions and generation

- **600 English WildChat questions,** disjoint from every question used in Phases 25a to 27d (checked mechanically and reported). The same 600 questions are used for every condition.
- **Generation:** Qwen2.5-7B-Instruct, the Phase 25a revision; the Phase 27a sampling settings; 128 tokens. Each condition gets its own fixed seed (recorded), and the two samples of the same vector (§5) use different seeds.
- **Truncation check:** for 100 of the 600 questions, also generate at 512 tokens for the target vector (sample A), both prompts and M.

## 5. Conditions

### 5.1 Languages: French and Chinese

Layer 9, each language's Phase 25a difference-of-means vector at its best α (0.2 for both), steering at every position.

| Label | Condition |
|---|---|
| TA | target vector, seed A |
| TB | target vector, seed B (an independent sample of the same model) |
| HA, HB | the two half-data vectors, scaled to the target's norm |
| T11 | target vector at 1.1× strength |
| M | the trained vector (method M, seed 0, layer 9, its own Phase 25a best α) |
| PE | `Respond in <Language>.` |
| PI | the in-language one-liner (Phase 26/27a's) |
| U | no prompt, no steering |
| R | a random direction at the target's norm |

**Expected ordering, if the measure works:** TB, HA and HB about as similar to TA as chance allows; T11 slightly further; **M distinguishable** (it damaged maths accuracy in Phase 25a, so it is not the same behaviour); U and R clearly distinguishable. Where the prompts fall is the result.

### 5.2 Exact-check behaviour: lowercase

The distillation pilot's trained vector for `Write every answer entirely in lowercase letters.` (method T, layer 20), at its learned norm.

| Label | Condition |
|---|---|
| SA, SB | the lowercase vector (seed 0), two independent samples |
| S1 | the second training seed's vector (cosine 0.98 with seed 0), as a near-copy |
| P | the prompt `Write every answer entirely in lowercase letters.` |
| U | no prompt, no steering |
| R | a random direction at the vector's norm |

**Known answer:** in the distillation pilot, the vector produced fully lowercase replies 62% of the time and the prompt 84%. So the prompt is expected to be **more** lowercase than the vector, and **distinguishable** from it, mainly on surface features. The test is whether the classifier and the exact check tell a consistent story.

## 6. The matching measure

### 6.1 Pairing

For comparing conditions X and Y, each question contributes one reply from each. Labels are X and Y. Questions are never split across folds.

### 6.2 Representations, each reported separately

1. **bge-m3 embeddings** of each reply (mean-pooled; the pinned revision used in Phase 27).
2. **Character n-grams** (1 to 4), TF-IDF, with the vocabulary fitted inside each training fold only.
3. **Combined:** the two concatenated.

### 6.3 Classifier

Logistic regression, L2-regularised, with standardised features; the regularisation strength is fixed in the amendments, not tuned per comparison. **Grouped 5-fold cross-validation by question.** The score is AUC on the out-of-fold predictions.

### 6.4 Uncertainty

- **90% confidence interval:** cluster bootstrap over questions (2,000 resamples) on the out-of-fold scores.
- **Permutation test:** within each question, randomly swap the two labels; refit; 500 permutations; one-sided p-value for AUC above chance.

### 6.5 Supplementary

- **A nonlinear classifier** (a small gradient-boosted model, fixed settings) on the combined representation, for every comparison, as a sensitivity check. It never decides anything.
- **MAUVE** on bge-m3 embeddings for each comparison, with fixed settings, plus its spread over 5 resampling runs. Exploratory only.

## 7. Equivalence margin and the normalised score

Computed in Stage 2, **before** any prompt comparison:

- **The margin δ,** per language (and for lowercase) and per representation: the upper end of the 95% cluster-bootstrap interval of AUC(TA vs TB) (SA vs SB for lowercase).
- **A condition is "within the margin"** if the upper end of its own 90% interval against TA (SA) is at most δ.
- **The normalised distinguishability** of a condition X is (AUC(TA vs X) − AUC(TA vs TB)) ÷ (AUC(TA vs U) − AUC(TA vs TB)): **0** means as similar as a second sample of the same vector, **1** means as different as no steering at all. It is reported with its bootstrap interval.

## 8. Descriptors (reported as numbers; never pass/fail)

For every condition:
- **Languages:** share of replies lingua assigns to the target language; share with at least one segment in another language (the `lang` component of `check_v3.py`); foreign-script character share; median and spread of length in tokens; share hitting the 128-token limit.
- **Lowercase:** share of replies with no uppercase letters outside code blocks; uppercase share of alphabetic characters; length; share hitting the limit.
- **Truncation (§4):** for the 100 long-generation questions, the same descriptors at 512 tokens beside 128.

## 9. Stages

**Stage 1: generate** all conditions and the 512-token subset. Check that every condition has 600 replies.

**Stage 2: sanity and the margin (gates).** For each language and lowercase, every representation:
1. **Same-vector comparison:** AUC(TA vs TB) at most **0.60**, and its permutation p-value at least 0.05. (SA vs SB likewise.) If this fails, the classifier is picking up something other than the condition (leakage or a pairing error): **stop and report.**
2. **Sensitivity:** AUC(TA vs U) and AUC(TA vs R) at least **0.90**, for the bge-m3 and combined representations. (SA vs U and SA vs R likewise, for the character and combined representations, since case is a surface feature.) If this fails, the measure cannot detect a large difference: **stop and report.**
3. Compute and **push** the margins δ (§7).

**Stage 3: the comparisons.** Every condition against TA (SA), all representations, with intervals, permutation p-values, the normalised score and "within the margin." Then the supplementary checks and the descriptors.

## 10. Readings (fixed now)

1. **Validity ladder (languages):** whether HA, HB and T11 fall within the margin or close to 0 on the normalised score, and whether U and R sit near 1. Report whether M is distinguishable (expected, given its damage to maths accuracy). If HA or HB is *not* within the margin in a representation, that representation is flagged as too sensitive to small differences for judging prompts.
2. **Consistency (lowercase):** the character representation should distinguish P from SA, and the direction should match the exact check (P more lowercase than the vector). Report whether bge-m3 also distinguishes them; it may not, since embeddings are largely case-insensitive. **If the character representation fails to distinguish P from SA while the exact check shows a large difference (lowercase rates differing by more than 0.15), report that the measure missed a known difference.**
3. **The prompts (languages):** for PE and PI, per representation: normalised distinguishability, within the margin or not, and which representation separates them most. Read with the descriptors, to say *what* differs.
4. **The claim** is stated as distributional distinguishability under these representations and sample sizes, everywhere.

## 11. Review pass (done before launch)

| Question | Answer |
|---|---|
| **Can each gate be met, given its parts?** | Same-vector AUC ≤ 0.60: with 600 paired questions, the AUC's standard error under no difference is about 0.02, so a true 0.50 lands well under 0.60 unless something leaks. Sensitivity ≥ 0.90: steered French or Chinese against unsteered English is a large difference, so it should be near 1.0 on embeddings. For lowercase, case shows clearly in character n-grams but may not in bge-m3, so that gate uses the character and combined representations only. |
| Can topic differences leak? | No: replies are paired by question, and folds, bootstraps and permutations all operate on whole questions. |
| Can the margin be tuned to the prompts? | No: it is computed and pushed before any prompt comparison. |
| Can the n-gram vocabulary leak test information? | No: it is fitted inside each training fold. |
| Is M assumed to be "the same behaviour"? | No: it is expected to differ, given its maths damage in Phase 25a. |
| Do the questions overlap earlier phases? | No: disjointness is required and checked. |
| Does anything stop the run that shouldn't? | Only the two Stage 2 gates; they test whether the measure works at all. |

## 12. Pre-mortem

| Stage | Most likely outcome | Most likely failure | Can we tell the failure from a real result? |
|---|---|---|---|
| Same-vector gate | AUC about 0.50 to 0.55 | A pairing or leakage bug inflates it | Yes: the gate stops the run, and the permutation test shows it |
| Sensitivity gate | Near 1.0 | None expected for languages; bge-m3 blind to case for lowercase | Yes: that is why the lowercase gate uses character n-grams |
| Validity ladder | Half-data within the margin | Character n-grams so sensitive that even half-data vectors fall outside the margin | Yes: reading 1 flags that representation |
| Lowercase consistency | Character representation separates P from SA | Separation driven by length or content rather than case | Partly: the descriptors show length; the exact check shows case |
| Prompts | Prompts clearly distinguishable, mainly on surface features | Hard to interpret | Partly: per-representation results plus descriptors locate the difference |

## 13. Output

`PHASE28_RESULTS.md`, in plain language: the gates; the margins; for each language and for lowercase, a table of every condition against the target with AUC, 90% interval, permutation p-value, normalised score and within-margin, per representation; the supplementary results; the descriptors, including truncation; the readings in §10; predictions against outcomes; each adaptation in §2 and what the data said; a plain statement that nothing here is human-validated.

## 14. Infrastructure and monitoring

Pushes with the existing credentials, never printed. A driver script handles restarts (`timeout 6h` per segment) independently of the session. Monitoring every 15 minutes, with notes in `/workspace/MONITOR.md`; plain code bugs fixed with a disclosure, never a rule change. At the end: push and verify every branch, write and verify the bundle to `/workspace/phase28_backup`, update `/workspace/OVERNIGHT_STATUS.md`. **Leave the pod running.** On a failed push or bundle, write `PHASE28_BLOCKED.txt`.

## 15. Budget

Generation of about 16,000 replies at 128 tokens plus the 512-token subset: under 30 minutes. Embeddings: minutes. Classifiers, bootstraps and permutations run on the CPU and may take longer than the GPU work. Capped at 1.5 GPU hours.

## 16. Predictions

`PHASE28_PREDICTION.md`, before any run, with numeric confidences for: both gates passing; the same-vector AUC per representation; whether HA, HB and T11 fall within the margin; M's normalised score; the prompts' normalised scores per language and representation; whether character n-grams separate the lowercase prompt from the vector while bge-m3 does not; and the truncation rates.
