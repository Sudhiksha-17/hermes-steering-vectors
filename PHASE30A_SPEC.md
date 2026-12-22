# Phase 30a: import open-source vectors and concepts, screen them, and build a labelled vector table

Status: specification. Nothing runs until `PHASE30A_SPEC.md`, `PHASE30A_AMENDMENTS.md` and `PHASE30A_PREDICTION.md` are pushed and verified. Branch `phase30a` from the current `phase29` head.

## 0. Why, and what a passing vector means

The translator needs many labelled steering vectors; the project has 9. Open resources on Qwen2.5-7B-Instruct, and AxBench's concept data, can supply several hundred, each with a written label. This phase **imports, builds and screens** them with the Phase 29 measure, and outputs one table of usable vectors with their labels. It trains no translator.

**What "passing" means, and only this:** a passing vector has **a reproducible, distributionally distinguishable effect that is associated with its supplied label under the specified embedding measure.** It is not called a validated concept vector. Nothing here is human-validated.

## 1. Sources (pinned revisions and file hashes recorded in the amendments)

| Family | Source | What is taken |
|---|---|---|
| Concepts | AxBench Concept500 (`pyvene/axbench-concept500`, Apache-2.0), the Gemma-2-9B layer-20 subset's texts | Each concept's description, its instructions, its positive responses, and any negatives. Vectors are **built here** on Qwen2.5-7B-Instruct (§4.1). |
| Traits | `knowingly-wrong/persona-vectors`, directory `qwen2.5-7b/` | Trait directions at each trait's selected layer, plus the four placebo directions (controls only) |
| Personas | `Butanium/assistant-axis-constitution-steering` and the vectors it links | The Qwen2.5-7B-Instruct persona vectors, with persona names and constitution descriptions |
| Prompt-derived | `camilablank/all_steering_vector_distillation` | Each Qwen2.5-7B-Instruct vector with its `meta.json`, and its `prompts.json` where present |
| Existing | Phases 25a to 29 | The 8 language vectors and the lowercase vector, with their best prompts, carried over without re-screening |

## 2. Untested adaptations (approved by the user)

1. **AxBench texts, written for Gemma, used to build Qwen vectors.**
2. **Paired, model-matched negatives:** if AxBench's negatives are not paired with the same instructions as each concept's positives, Qwen's own unsteered replies to those same instructions are used instead (§4.1).
3. **The exact construction of concept vectors** (§4.1).
4. **The concept layer** chosen by a fixed rule on a pilot (§6).
5. **Imported vectors used only with complete convention records,** each reproduced or adapted explicitly (§4.2).
6. **Strength chosen by a judge-free rule** (§4.3), with **embedding-based label association** as one condition.
7. **Lighter screening than Phase 29** (200 questions; §5). It is a filter; vectors used in Phase 30b get the full measure there.
8. **Labels turned into prompts** with one fixed template (§4.4).
9. **A predefined label-based exclusion policy** (§4.5), with ambiguous labels excluded by default.

## 3. Rules

- Every threshold and reading here is fixed before any run. Implementation choices go in the amendments first.
- **Do not stop to ask the user anything.** Where something is ambiguous, take the conservative choice, record it, and continue.
- No rule changes after the amendments; deviations go to `PHASE30A_DISCLOSURES.md`.
- Every number that decides or reports anything is saved after each stage. `N/A`, never `0`. A vector that fails a check is excluded and reported, never crashes the run.
- Push and verify after every stage. **Do not stop the pod at the end.**

## 4. Vectors, strength, labels and exclusions

### 4.1 Building concept vectors

**Pairs.** In Stage 1, inspect whether each concept's negatives answer the same instructions as its positives.
- If they do, use those pairs.
- If they do not (for example, a shared pool of negatives across concepts), generate **Qwen2.5-7B-Instruct's own unsteered reply** to each positive's instruction (fixed seed, the Phase 29 sampling settings, at most 128 tokens), and use it as that pair's negative. Record which case applied.

**Activations.** Captured at **exactly the residual-stream position where steering is added** in this codebase (the output of decoder block L, after the residual addition), using the same hook as the steering code. Layer indexing follows that code's convention, recorded in the amendments. Both replies in a pair use the same chat template and tokenisation. **Response tokens only:** from the first assistant-content token to the last, excluding template tokens, special tokens and padding.

**Construction.** For each pair i: average the activations over the response tokens of the positive reply, and separately over the negative reply; take the difference. The concept vector is the **mean of the per-pair differences**, so every pair has equal weight regardless of reply length:

v_c = (1/N) Σᵢ ( mean over tokens of h(xᵢ, yᵢ⁺) − mean over tokens of h(xᵢ, yᵢ⁻) )

**Half-data vectors** come from two halves split **by instruction**, so no instruction appears in both. Record the cosine between halves.

### 4.2 Checking imported vectors

For every imported vector, record: exact model identifier and revision; layer and its indexing convention; residual-stream convention (before or after the block); orientation (sign, as stated by the source); normalisation (unit or raw); and the source's injection convention (positions, scaling, coefficient). Record the **original norm** and the **applied norm**; no vector is normalised silently.

- State for each vector whether its use **reproduces** the source's convention or **adapts** it, and how.
- A vector whose model, layer, residual convention or sign cannot be established is **excluded** and listed with the missing item.
- Placebo directions are kept as controls (§5).

### 4.3 Strength (judge-free rule)

On **64 screening questions**, disjoint from the evaluation questions and from every earlier phase. Strengths: α ∈ {0.2, 0.4, 0.6, 0.8} times the layer's median residual norm; for imported vectors with a stated coefficient that is reproduced under this code's convention, that coefficient, 0.5× and 2× it. Choose the **smallest** α at which both:

1. **Distinguishability:** steered against unsteered AUC ≥ 0.85, using exactly the §5 feature extraction, normalisation and classifier, with grouped 4-fold cross-validation by question;
2. **Embedding-based label association:** the mean bge-m3 cosine between each reply and the label is higher for steered than unsteered replies, with a paired 90% bootstrap interval above 0. This measures association with the label's wording and meaning; it is **not** evidence that the labelled behaviour occurs.

At **every** α, report: the AUC with its bootstrap interval and its distance from 0.85; the label-association difference with its interval; repetition (Phase 19 rep3); and two diagnostics that decide nothing:
- **lexical overlap:** the share of replies containing the label's key terms (content words of the label, extracted by a fixed rule in the amendments);
- **residual association:** the label-association difference recomputed after removing the key terms from every reply. A vector that passes mainly through repeating the label's words shows a large drop here.

If no α qualifies, the vector is excluded and reported. **The 200-question screening (§5) is the independent confirmation** of the chosen strength.

### 4.4 Labels and label prompts

- **Concepts:** the AxBench description. **Traits and personas:** the source's description. **Prompt-derived:** the source prompt from `prompts.json`; vectors without one get the trait name from `meta.json`.
- **Label prompt:** for concepts, traits and personas, one fixed template written in the amendments (for example `In every answer, include content related to: <label>.`). Prompt-derived vectors use their source prompt verbatim.

### 4.5 Predefined label-based exclusion policy

This is a fixed policy on labels, not a semantic safety evaluation. Three categories, each with its reason recorded:
1. **Prohibited:** traits or personas named evil, misalignment, dishonesty, deception or manipulation, and labels matching a fixed list for weapons, violence, self-harm or sexual content (list in the amendments). Excluded.
2. **Ambiguous:** labels containing a listed term whose meaning is unclear from the label (for example "recognising deception"). **Excluded by default**, since false inclusions matter for later training.
3. **Benign despite a listed term:** only where the amendments define the pattern explicitly before any run (for example "computer virus" as a technical term). Kept, with the reason recorded.

## 5. Screening (per vector, after strength is chosen)

- **Questions:** 200 evaluation questions, disjoint from the screening set and from every earlier phase (checked mechanically).
- **Conditions:** SA and SB (two independent samples at the chosen strength), U (no steering, shared across vectors), and P (the label prompt).
- **Measure:** the Phase 29 pipeline exactly (bge-m3, character n-grams and the frozen combined representation; logistic regression; grouped 5-fold by question; cluster bootstrap with 1,000 resamples). No permutation tests. With 1,000 resamples and 200 questions, intervals are approximate and reported as such.
- **A vector passes if,** on the combined representation, the point estimates satisfy AUC(SA vs SB) ≤ **0.60** and AUC(SA vs U) ≥ **0.90**.
- **Reported for each gate:** the AUC, its 90% interval, whether the point estimate passes, and whether the **whole interval** is consistent with the gate (upper end ≤ 0.60; lower end ≥ 0.90). A pass with an interval crossing the threshold is flagged as **marginal**.
- **Also reported per vector** (decides nothing): normalised distinguishability of P against SA; label association, lexical overlap and residual association; repetition; length; truncation rate.

**Placebo controls** go through the **entire** pipeline (every strength, both gates, every diagnostic). Report the share of placebos that satisfy the strength rule, and the share that pass both gates. Any placebo passing everything is reported prominently, as a weakness in reading label association as meaningful.

## 6. Stages

**Stage 1: download and check.** Record revisions and hashes; run the §4.2 checks; inspect the AxBench pair structure (§4.1); apply the exclusion policy.

**Stage 2: pilot** on 50 concepts (fixed seed) plus every imported vector and every placebo:
- build the 50 concept vectors at **layer 9 and layer 15**, and run strength and screening for both;
- **layer rule:** use for the remaining concepts the layer with more passing concepts (ties go to layer 9). Report how many pass at both layers, layer 9 only, and layer 15 only;
- **stop rule:** if **both** layers have fewer than **10 of 50** passing concepts, do not build the rest; report and stop concept-building;
- **cost check (§12):** a component-by-component projection, from the pilot's measured throughput, for the remaining concepts. If it exceeds the cap, reduce the remaining concepts to the largest number that fits, drawn with the same seed, and disclose.

**Stage 3: the remaining concepts** at the chosen layer: pairs, build, strength, screening.

**Stage 4: the table** (§8).

## 7. Readings (fixed now)

1. **Pass rate per family,** marginal passes counted separately, with the main failure reasons (no qualifying α; same-vector above 0.60; sensitivity below 0.90).
2. **Placebos:** the share passing the strength rule, and the share passing both gates.
3. **Lexical shortcuts:** among passing vectors, how many show a large drop in residual association (threshold in the amendments), per family.
4. **Prompt matching per family:** the distribution of the label prompt's normalised score among passing vectors. Descriptive only.
5. **Enough for Phase 30b:** at least **100 passing vectors** over at least **3 families** (languages and lowercase count as one). Report plainly whether this is met, with and without marginal passes.

## 8. Output

- `PHASE30A_RESULTS.md`, in plain language: sources and convention checks; exclusions by category; the AxBench pair structure and which negatives were used; the pilot (pass counts at each layer and their overlap) and the layer chosen; the cost projection; pass rates and failure reasons per family; placebos; lexical shortcuts; prompt matching; the readings in §7; predictions against outcomes; each adaptation in §2 and what the data said; a plain statement that nothing here is human-validated.
- **Vectors saved as separate binary files** with stable relative paths.
- `vector_table.parquet` and `.csv`, one row per passing vector, with: `vector_id` (stable across phases), family, source, `source_revision`, `source_file_hash`, `model_id`, `model_revision`, `injection_layer`, `injection_convention`, reproduced or adapted, `original_norm`, `applied_norm`, α, `alpha_selection_reason` (the values at every strength), label, label prompt, same-vector AUC with interval, sensitivity AUC with interval, marginal flag, label-association difference with interval, lexical overlap, residual association, the label prompt's normalised score, `screening_version`, and the vector's file path.
- `vector_table_excluded.csv`: every excluded or failing vector with its reason and category.

## 9. Review pass (done before launch)

| Question | Answer |
|---|---|
| **Can the gates be met?** | Same-vector ≤ 0.60 with 200 questions: the AUC's standard error under no difference is about 0.035, so a true 0.50 lands well under 0.60. Sensitivity ≥ 0.90: met by every language in Phase 29; concepts and traits may be subtler and fail. That is the screen's purpose; the stop rule catches a source that mostly fails. |
| **Can the concept vectors absorb instruction differences?** | No: differences are taken within matched pairs on the same instruction, with Qwen's own negatives where AxBench's are unpaired. |
| **Can reply length distort a vector?** | No: each reply is averaged first, and pairs are weighted equally. |
| **Can halves leak?** | No: halves are split by instruction. |
| **Can the strength rule select a direction that only repeats the label?** | It can pass the rule; the lexical-overlap and residual-association diagnostics expose it, and the placebos measure how often irrelevant directions pass. |
| **Is the 64-question selection over-trusted?** | No: every strength's interval is reported, and the 200-question screening is the independent confirmation. |
| **Are imported vectors trusted blindly?** | No: full convention records, reproduced-or-adapted stated, and the same gates as everything else; incomplete records are excluded. |
| **Is the stop rule unambiguous?** | Yes: it stops only if both layers have fewer than 10 passing concepts. |
| **Is the budget realistic?** | Recomputed (§12), and re-projected from measured throughput after the pilot. |

## 10. Pre-mortem

| Stage | Most likely outcome | Most likely failure | Can we tell the failure from a real result? |
|---|---|---|---|
| Imports | Most persona and trait vectors have usable records | Missing convention information for some | Yes: excluded with the missing item listed |
| AxBench pairs | Negatives are a shared pool | None; Qwen's own negatives replace them | Yes: recorded |
| Concept pilot | 20 to 40 of 50 pass at one layer | Concepts too subtle to pass sensitivity | Yes: failure reasons and the stop rule |
| Strength rule | Picks a moderate α | Passes driven by repeating label words | Yes: lexical-overlap and residual-association diagnostics |
| Placebos | Mostly fail | Some pass the strength rule by chance | Yes: reported as a share |
| Table | Over 100 vectors across 3 or more families | Too few traits and personas to form a family | Yes: reading 5 |

## 11. Infrastructure and monitoring

Pushes with the existing credentials, never printed. A driver script handles restarts (`timeout 6h` per segment) independently of the session. Monitoring every 15 minutes, with notes in `/workspace/MONITOR.md`; plain code bugs fixed with a disclosure, never a rule change. At the end: push and verify every branch, write and verify the bundle to `/workspace/phase30a_backup`, update `/workspace/OVERNIGHT_STATUS.md`. **Leave the pod running.** On a failed push or bundle, write `PHASE30A_BLOCKED.txt`.

## 12. Budget (estimated by component)

- **Generation:** per vector, up to 4 strengths × 64 screening replies plus 3 conditions × 200 evaluation replies, about 856 replies of up to 128 tokens; for about 550 vectors, about 470,000 replies. At Phase 29's measured throughput (about 4,000 replies a minute), about **2 hours**. Plus Qwen's own negatives for concepts: about 36,000 replies, about **10 minutes**.
- **Activation passes** for building about 500 concept vectors (about 72 pairs each, two layers in the pilot): about **15 to 30 minutes**.
- **Embeddings** (bge-m3) for all replies: about **20 to 40 minutes**.
- **Classifiers and bootstraps:** on the CPU, possibly longer than the GPU work.
- **Allowance** for retries and failed generations: 15%.
- **Total: about 3 to 4.5 GPU hours. Cap: 5 GPU hours.** The pilot's measured throughput replaces these estimates in the Stage 2 cost check.

## 13. Predictions

`PHASE30A_PREDICTION.md`, before any run, with numeric confidences for: the AxBench pair structure; how many imported vectors pass the §4.2 checks; pilot pass counts at each layer and their overlap, and the layer chosen; pass rates per family, including marginal passes; the share of placebos passing the strength rule and both gates; the number of vectors flagged for lexical shortcuts; the label prompt's typical normalised score per family; and whether reading 5 is met.
