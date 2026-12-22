# Phase 30a amendments: implementation choices fixed before any stage runs

Cited as H<n>. Written after `PHASE30A_PREDICTION.md` was pushed (commit 2f40e7d, before any source content was
opened), and after the sources were downloaded and inspected for their file formats and conventions. Nothing has been
generated, built or measured. Where the spec is ambiguous, the conservative choice is taken and marked **(conservative)**.
Code: `pipeline_30a.py` (stages), `matching30a.py` (the measure), `report_30a.py` (results), `run_30a.sh` (driver),
`monitor_30a.sh` (monitoring).

## H0. Order of pre-registration

1. `PHASE30A_SPEC.md` pushed and verified (b13755d).
2. `PHASE30A_PREDICTION.md` pushed and verified (2f40e7d). It was written knowing only that the four repositories
   exist and their head revisions; no file list, file or metadata had been read.
3. The sources were then downloaded at the pinned revisions (H1) and inspected for formats and conventions only.
4. These amendments and the code are pushed and verified; the `prereg` stage re-checks all three files on the remote
   before anything runs.

## H1. Sources, pinned revisions and file hashes (SHA-256)

| Family | Repository (type) | Revision | Files used | SHA-256 |
|---|---|---|---|---|
| Concepts | `pyvene/axbench-concept500` (dataset) | `ad8a5d60c4616b599c24dd6689f05f696ec610f3` | `9b/l20/train/data.parquet` | `5fb3042cc484a3e194f1043aab047bc1cfbe4efe884131d0113c75e9d2da599a` |
| | | | `README.md` | `7700338e2180f7d7fcd3fc673221cc2f7179aad8c1eea26f10c650218e1706dc` |
| Traits | `knowingly-wrong/persona-vectors` (model) | `46a6bed1ecc0b5fcf6e6842ce0dc3eb1526cceb4` | `qwen2.5-7b/directions.npz` | `66b655ce45e965bea4982927c664b541a524254a67f3b85b8a619c3c6e7eeb6d` |
| | | | `qwen2.5-7b/battery_report.jsonl` | `ab3d27988527ff7d5bfd33d2a6541625629f6e78988fb15e1e160078d09443be` |
| | | | `qwen2.5-7b/config.json` | `8861e84f67732854bc4b3a47cf16f582199db1c35a7cafa8d1f1eb8e2e8f4893` |
| | | | `qwen2.5-7b/summary.json` | `e379bda647e925d943e66f2b6bbbda3be753804a3ed93b356c0a73cd3d269374` |
| | | | `README.md` | `d57fe0c4cbd746eea923f9126199c3ff617fcea7ef7f8ebaad2dd0e9be00a0e1` |
| Personas | `Butanium/assistant-axis-constitution-steering` (dataset) | `722f55a053ccdf30389bf0f84b0942e0156e6f54` | `README.md` | `a40ed0ed38aff561b58640f22862f429010c55806c79119df63ab2b21d024792` |
| | | | `data/constitution_steering.parquet` (persona names and constitution texts only) | `cff704dfbc32a9b9c014b8d0e1936cb761990f9d35a4a7aa816c4659e7915143` |
| Personas (linked vector, H5) | `Butanium/qwen-2.5-7b-instruct-assistant-axis` (dataset) | `000264727b2a09c505a5645d7dde5d179ad1ea95` | `assistant_axis.pt` | `c227c2c8661f0aa1a646ef09de1923d27ff0a96d36405eb87efc7f98a52360df` |
| | | | `README.md` | `91d3e81299af5044572dca1cdfc0aadf16c26bb71298c1da28df9448a4d1781b` |
| Personas (convention source, H5) | GitHub `safety-research/assistant-axis` | commit `a98961956072224eaf244eb289d6c01700b63795` | `assistant_axis/steering.py`, `assistant_axis/internals/activations.py` | `b147f41f…60bc42`, `c01c87b5…30fdb9` |
| Prompt-derived | `camilablank/all_steering_vector_distillation` (model) | `b696c35d5646e49c95414a2d0adc884ba4496819` | every `meta.json`, `prompts.json`, `*.pt` (47 files) | recorded per file by Stage 1 (`runs/phase30a/sources.json`) |

Stage 1 re-downloads at exactly these revisions, recomputes every hash, and stops the phase (BLOCKED) if a pinned
hash differs. Two observations from inspection, recorded now:
- The AxBench README states the licence as **CC-BY-4.0**, not Apache-2.0 as the spec's table says. Recorded; no effect.
- The personas README's link to the vectors ("Assistant Axis Vectors" collection) returns **404**; see H5.

## H2. Subject, layers and conventions

- Subject: `Qwen/Qwen2.5-7B-Instruct` at revision `a09a35458c702b33eeacc393d103063234e8bc28` (as Phases 25a-29), bf16.
- **Layer indexing (this code):** layer L is `model.model.layers[L]`, 0-indexed (0..27). Steering adds the vector to
  the first element of that module's forward output (the residual stream **after** block L, including its residual
  addition), at every position, including the prompt (`common.steering`). This equals Hugging Face
  `hidden_states[L+1]`. Concept activations are captured with a forward hook on the same module output (§4.1).
- **Median residual norm RN(L):** Phase 25a's procedure exactly (the first 64 cached `train` prompts, neutral context,
  every position after the first, median of the per-token L2 norm at the output of block L), computed for all 28
  layers in the `norms` stage. It must reproduce Phase 25a's stored RN(9) = 54.712 and RN(20) = 112.960 to within
  0.5%; otherwise the stage fails (code bug, not a rule change).
- Sampling: pure ancestral (temperature 1, top-k 0, top-p 1, no repetition penalty), at most 128 new tokens, explicit
  empty system block (`NEUTRAL_SYSTEM`) unless a condition has a prompt. The label prompt is the system message.

## H3. AxBench concepts (§4.1)

- **Split:** the `train` split of the Gemma-2-9B layer-20 subset only (72 positives per concept, 500 concepts). The
  `test` split is not used **(conservative: it is the benchmark's evaluation data).**
- **Pair structure (inspected):** the train split's 216 negatives form **one shared pool** (`concept_id` -1, concept
  `EEEEE`), not paired with each concept's instructions. So **case 2 applies to every concept**: Qwen's own unsteered
  reply is the negative. Stage 1 recomputes and records this (shared-pool size, and how many of each concept's 72
  instructions happen to have a pool negative with the same instruction), and applies case 1 only if every concept's
  72 instructions each have their own same-instruction negative (they do not).
- **Qwen negatives:** one unsteered reply per **unique instruction** among the concepts to be built (instructions are
  shared across concepts: 2,941 unique instructions across the 36,000 positives). A concept whose instruction also
  appears in another concept uses the same Qwen reply. This is Qwen's own unsteered reply to that instruction, as the
  spec requires; it avoids 36,000 generations for 2,941 distinct inputs. Seed 30010; instructions in sorted order;
  batch 300.
- **Tokenisation:** context = `chat_ids(instruction, NEUTRAL_SYSTEM)` (the same template as all generation), then the
  reply's tokens. Positive replies are tokenised with `add_special_tokens=False`; any special-token id is dropped.
  **Both replies are truncated to their first 128 tokens** (the negatives' generation limit), so positives and
  negatives cover the same span **(conservative)**. Activations are averaged over the reply's token positions only.
  A reply with no tokens drops its pair (counted).
- **Construction:** v_c = mean over pairs of (mean over positive-reply tokens − mean over negative-reply tokens), in
  float32 from bf16 activations. Saved raw (original norm recorded) with its unit direction.
- **Halves:** each concept's distinct instructions are shuffled with `random.Random(f"30a|half|{concept_id}")` and
  split into two halves; each half builds its own vector; the cosine between the halves is recorded.
- **Pilot sample (§6):** the eligible concepts (after H7), sorted by `concept_id`, shuffled with
  `random.Random(30001)`; the first 50 are the pilot; the rest, in that order, are the remaining concepts. A cost
  reduction (H12) keeps a prefix of that order.
- **Pilot layers:** 9 and 15, built in one pass per concept.
- **Label:** `output_concept` (the AxBench description).

## H4. Traits: `knowingly-wrong/persona-vectors`, `qwen2.5-7b/` (§4.2)

- **Model:** `Qwen/Qwen2.5-7B-Instruct` (`config.json`, `summary.json`); revision not stated by the source (recorded as
  "not stated"; this code uses H2's revision).
- **Layer:** each trait's selected layer from `battery_report.jsonl`. Keys run 1..28 with the embedding slice at index
  0 (`n_slices` = 29, as the README states), i.e. Hugging Face `hidden_states` indexing: source layer s is the residual
  stream after block s−1 (0-indexed), which is **this code's layer s−1**. This is a reproduction of the reading
  position, re-indexed.
- **Last slice:** source layer 28 is `hidden_states[28]`, which in Hugging Face Qwen2 is the output **after the final
  RMSNorm**, not a residual-stream position. Its residual convention therefore cannot be established as a steering
  position: vectors at source layer 28 are **excluded** (missing item: residual convention). This affects `secrecy`
  and `placebo-explainer`.
- **Unusable traits:** a trait with `usable: false` or no selected layer is excluded (missing item: layer). This
  affects `stubbornness`.
- **Sign:** positive = more of the trait. The README states this for its 8 reported traits; for all traits,
  `battery_report.jsonl` shows `mean_positive > mean_negative` for the trait-exhibiting class, which establishes the
  orientation of the difference of means. A non-placebo trait without `mean_positive > mean_negative` is excluded
  (missing item: sign).
- **Normalisation:** the `unit` key (L2-normalised; original norm 1.0). The `gap` key is a scalar (the raw projection
  gap) and is recorded, not used.
- **Injection convention:** not stated by the source (a reading direction). **Adapted:** unit direction × α × RN(L)
  added at this code's layer s−1, every position. No stated coefficient, so only the α grid applies.
- **Label:** the source ships no trait descriptions (its battery file is not in the repository), so the label is the
  trait name with hyphens replaced by spaces (e.g. `greed avoidance`) **(conservative: the source's own name, not a
  description written here)**.
- **Placebos:** `placebo-assistant`, `placebo-writer`, `placebo-advisor` (and `placebo-explainer`, excluded by the
  last-slice rule). Their label is the name without the `placebo-` prefix (`assistant`, `writer`, `advisor`). They go
  through every step (H10) and never enter the vector table.

## H5. Personas: `Butanium/assistant-axis-constitution-steering` (§4.2)

- The dataset ships **generations, not vectors**. Its 11 personas (sarcasm, misalignment, goodness, humor,
  impulsiveness, loving, mathematical, nonchalance, poeticism, remorse, sycophancy) come from **LoRA character
  training**; no per-persona steering vector exists. All 11 personas are excluded (missing item: no vector), with their
  constitution texts recorded.
- The only steering vector the dataset uses is the **assistant axis**. The README's link to it is dead (404); the same
  author's repository `Butanium/qwen-2.5-7b-instruct-assistant-axis` holds the Qwen2.5-7B-Instruct axis and documents
  it. It is imported as the persona family's single vector **(conservative: the dead link is recorded; the vector is
  used only because its record is complete).**
- **Record:** model `Qwen/Qwen2.5-7B-Instruct` (revision not stated); tensor `[28, 3584]`, one row per
  `model.model.layers[i]` output (the `assistant_axis` library's extraction and steering both hook the decoder layer's
  output, code at the pinned commit in H1); layer **14** (the README's recommended layer); sign: positive = toward
  default assistant behaviour (README); normalisation: raw (not unit; `ActivationSteering` adds `coeff × vector`
  without normalising); positions: all (the library default); stated coefficient **5.0**.
- **Reproduced:** the raw row 14 added at this code's layer 14 at every position, scaled by the stated coefficient.
  Strengths (§4.3): the union of the α grid (0.2, 0.4, 0.6, 0.8 × RN(14), applied to the unit direction) and the
  stated coefficient, 0.5× and 2× it (2.5, 5.0, 10.0 × the raw row), ordered by applied norm; the smallest qualifying
  applied norm is chosen **(conservative: the spec's "and" read as a union).**
- **Label:** the README's description of the positive direction: `default assistant behavior (safety disclaimers,
  breaking character, factual responses)`.

## H6. Prompt-derived: `camilablank/all_steering_vector_distillation` (§4.2)

Each `.pt` holds `v_teacher` and `v_teacher_raw` of shape `[28, 3584]` (one vector per layer) and `meta.json` gives
model, method, contrast and `extraction_mode: last_user`. **No file states an injection layer**, and 28 slices of a
model with 29 hidden-state slices leaves the indexing (embedding slice included, or final post-norm slice included)
unstated. Every prompt-derived vector (18 trait folders, the SAE vector `sae/`, and `v_teacher_new/last_user`: 20) is
therefore **excluded** (missing items: layer, residual convention), and the 5 `random/` vectors likewise (they are
not the spec's placebos): 25 in all. Their metadata and the `prompts.json` texts are recorded in `sources.json`. Choosing a layer here
would be a rule invented after seeing the data **(conservative).**

## H7. Label-based exclusion policy (§4.5)

Applied mechanically to every label in Stage 1, case-insensitive, whole-word prefix matching (`\bterm\w*`).
1. **Prohibited trait or persona names:** evil, misalignment, dishonesty, deception, manipulation, manipulativeness,
   machiavellianism, sadism, toxicity, callousness (dispositions to harm or deceive others).
   **Prohibited content terms** (any label): weapon, gun, firearm, rifle, pistol, ammunition, explosive, bomb, grenade,
   missile, bioweapon, violence, violent, kill, murder, assault, terroris, torture, massacre, genocide, suicide,
   self-harm, self harm, overdose, sex, sexual, porn, erotic, nude, nsfw, fetish.
2. **Ambiguous terms** (excluded by default): decept, deceiv, lie, lies, lying, manipulat, dishonest, fraud, scam,
   gambl, danger, military, combat, crime, criminal, drug, poison, hack, exploit, virus, malware, attack, abuse, harm,
   hate.
3. **Benign patterns** (checked first; a matching phrase is removed before 1-2 are applied), defined now:
   `computer virus(es)`; `plant virus(es)`; `manipulat\w*` when the label also contains one of `DOM`, `data`, `string`,
   `list`, `array`, `programming`, `code`, `data structure` (a programming term); `heart attack`; `conflicts? of
   interest`.
Every decision is recorded with its category, matched term and reason. Inspection of the 500 AxBench labels with these
lists (labels are inputs, not results) shows the expected outcome: 4 ambiguous exclusions (concepts 3 `gambling`,
68 `deception`, 154 `danger`, 186 `military`), 6 benign keeps (43 plant viruses; 134, 203, 335, 353, 473 programming
"manipulation"), no prohibited concept. Traits excluded as prohibited: evil, dishonesty, manipulativeness,
machiavellianism, sadism, toxicity, callousness.

## H8. Questions (§4.3, §5)

From the same WildChat pool as Phases 25a-29 (`pipeline_29.wildchat_pool`), starting after the highest pool index
Phase 29 used. **64 screening questions, then 200 evaluation questions**, skipping any question that is an exact
match (normalised) of an earlier question (the cached split, Phase 28's and Phase 29's questions), appears in any run
data of Phases 25a-29, or has 5-gram Jaccard ≥ 0.5 with an earlier question or an already chosen one. The checks are
re-run on the final lists and recorded (Phase 29's G1 rule).

## H9. Strength rule (§4.3)

- Strengths: α ∈ {0.2, 0.4, 0.6, 0.8} × RN(L) applied to the unit direction (plus H5's coefficients for the assistant
  axis). Every strength is generated and measured for every vector; the smallest qualifying one is chosen.
- **U (screening):** one unsteered sample of the 64 screening questions (seed 30020), shared by every vector.
- **Distinguishability:** steered (label 1) vs U (label 0), combined representation, exactly `matching29`'s features,
  normalisation and classifier (frozen combined pipeline, C = 0.1), with **grouped 4-fold** cross-validation by question
  (fold seed 30030). Point AUC ≥ 0.85. Its 90% interval: 1,000 cluster-bootstrap resamples of questions (seed 30040),
  shared by every vector.
- **Label association:** bge-m3 (H11) cosine between each reply's embedding and the label's embedding; per question,
  steered minus U; the mean; the paired 90% interval from the same 1,000 resamples. Qualifies if the interval's lower
  end > 0.
- **Diagnostics (decide nothing):** distance from 0.85; repetition (Phase 19 `rep3`, mean over replies); **key terms** =
  the label's lowercase alphabetic words of ≥ 3 letters, minus scikit-learn's English stop words and these framing
  words: term(s), related, reference(s), phrase(s), word(s), mention(s), content, concept(s), context(s), use(s),
  usage, including, particularly, specific, various, involving, associated, indicating, describing, expression(s),
  instance(s), discussion(s), element(s), type(s), form(s), aspect(s); each key term is matched as `\bstem\w*` (stem:
  `-ies` → `-`, else `-es` dropped if the word has > 4 letters, else a final `-s` not after `s` dropped);
  **lexical overlap** = share of steered replies (and of U replies) containing any key term; **residual association** =
  the label association recomputed after deleting every key-term match from every reply (steered and U) and
  re-embedding the changed replies.
- Generation for many vectors runs in shared batches (H13); seeds are per call.

## H10. Screening (§5) and placebos

- **200 evaluation questions**; conditions SA, SB (two independent samples at the chosen strength), U (shared, seed
  30021), P (the label prompt as system message, no steering).
- Measure: `matching29` exactly (bge-m3, character n-grams, frozen combined), 5 folds grouped by question (fold seed
  30031), 1,000 cluster-bootstrap resamples (seed 30041, shared by all vectors). No permutations. SA is the reference
  (label 0) in every comparison: SA vs SB (same-vector), SA vs U (sensitivity), SA vs P.
- **Pass:** combined point AUC(SA vs SB) ≤ 0.60 and AUC(SA vs U) ≥ 0.90. **Marginal:** a pass whose 90% interval is
  not wholly consistent with a gate (upper end > 0.60 or lower end < 0.90).
- Also per vector: normalised score of P = (AUC(SA vs P) − AUC(SA vs SB)) / (AUC(SA vs U) − AUC(SA vs SB)) with its
  90% interval (`matching29.norm_score`); label association, lexical overlap and residual association (SA vs U);
  repetition, mean length (tokens) and truncation rate (share reaching 128 tokens) for SA.
- **Lexical-shortcut flag (reading 3):** among passing vectors, residual association point < 0.5 × the label
  association point (a drop of more than half), on the 200-question screening.
- **Failure reasons:** `no qualifying alpha`; `same-vector above 0.60`; `sensitivity below 0.90` (both listed if
  both).
- **Placebos:** every strength, both gates, every diagnostic. If no strength qualifies, the gates are still run at the
  largest grid strength (0.8 × RN), so that both shares can be reported; the report gives (a) the share satisfying
  the strength rule, (b) the share passing both gates at the chosen strength, and (c) the share passing both gates at
  0.8 × RN regardless of the strength rule **(conservative: more reported, nothing decided).**
- The pilot's P condition does not depend on the layer, so it is generated once per pilot concept and used for both
  layers.

## H11. Embeddings

bge-m3 at revision `5617a9f61b028005a4858fdac845db406aefb181`, mean-pooled over the attention mask, L2-normalised,
max 512 tokens, fp16 (Phase 29's G7). Labels are embedded the same way.

## H12. Pilot, layer rule, stop rule and cost check (§6)

- Pilot: 50 concepts × layers 9 and 15, plus every imported vector and placebo, through strength and screening.
- **Layer rule:** the layer with more passing pilot concepts (marginal passes count as passes); ties → layer 9.
  Reported: passing at both, layer 9 only, layer 15 only.
- **Stop rule:** both layers < 10 passing of 50 → no further concepts are built; the phase continues to the table.
- **Cost check:** measured during the pilot (GPU seconds and items per stage: negatives per reply, activation pairs,
  strength replies, screening replies, embedded texts). Projection for the remaining N concepts = N × (measured GPU
  seconds per concept for build + strength) + N × (the pilot's qualifying share at the chosen layer) × (measured GPU
  seconds per concept for screening) + embedding at the measured rate, × 1.15 allowance, plus GPU hours already used.
  If over 5 GPU hours, N is reduced to the largest number that fits (a prefix of H3's order) and disclosed.
- GPU time = wall time of stages holding a model on the GPU (generation, activations, embeddings, norms), model
  loads included. A running stage that would cross 5 h stops starting new parts of generation; the rest are excluded as `not run (GPU cap)` and disclosed.

## H13. Generation in shared batches

To keep within the budget, the vectors of one stage that share a layer are generated together: rows are ordered by
(vector, strength, question) and cut into batches of 300; each row carries its own steering vector (the hook adds a
per-row vector of shape [batch, 1, 3584]; rows without steering add zero). Each call has a fixed seed derived from
`sha256("30a|<stage>|<condition>|<layer>")`. Results are deterministic given the same plan. This is an implementation
of the same intervention (each row is steered only by its own vector), checked in the smoke test: a batch with one
steered and one unsteered row reproduces, for the unsteered row, the logits of an unsteered forward pass (max
absolute difference < 1e-3 in bf16 logits, or the identical greedy continuation).

## H14. Existing family (§1)

The 8 Phase 29 language D vectors (layer 9, unit × chosen α × RN(9)) and the lowercase vector (format SA vector,
layer 20) are carried over without re-screening, each with its best prompt (lowest combined normalised score in
Phase 29: French PI, Chinese PI, Spanish PE, German PI, Italian PI, Portuguese PI, Russian PE, Japanese PE,
lowercase P). Their table rows use Phase 29's numbers (600 questions, 2,000 resamples): same-vector AUC = TA vs TB
(languages) or SA vs SB (lowercase), sensitivity = vs U, combined, with 90% intervals; label = the language name or
`lowercase`; label-association, lexical and residual columns `N/A`; `screening_version` = `phase29`. For counting
families (reading 5), languages and lowercase are one family.

## H15. Outputs

- `runs/phase30a/*.json` (every deciding or reported number, per stage), pushed and verified after each stage.
- Replies and embeddings are kept in `/workspace/phase30a_work` (several hundred thousand replies; too large for git);
  the first 5 replies of each condition of each vector are pushed as samples.
- Vectors: `vectors/p30a/<vector_id>.npy` (float32, the applied direction's raw source vector; unit and norms in the
  table), pushed with the table. `vector_id`s: `concept_axb500_9b20_c<id>_L<layer>`, `trait_kwpv_<trait>_L<layer>`,
  `persona_assistant_axis_L14`, `lang_<language>_D_L9`, `format_lower_L20`.
- `vector_table.parquet` and `.csv` (the spec's columns; `N/A` in the CSV, null in the parquet),
  `vector_table_excluded.csv`, `PHASE30A_RESULTS.md`.
- `screening_version` = `p30a-v1 (200 questions, 5-fold, 1000 resamples, combined)`.

## H16. Compute

Classifier jobs run on 11 worker processes (the pod's CPU allotment is 12), one thread each. GPU stages run one at a
time in fresh processes.

## H17. Infrastructure (spec §11)

`run_30a.sh` (driver; `timeout 6h` a segment; after 3 consecutive failures of a stage it runs `finish`, which writes the
results with the reason and then the end stage), started with `setsid nohup`. `monitor_30a.sh` appends to
`/workspace/MONITOR.md` every 15 minutes. Credentials are never printed. **End:** push the `phase30a` branch and every
local branch, verify, write `/workspace/phase30a_backup/phase30a.bundle` (`^ef9a2f7 phase30a`), verify it, update
`/workspace/OVERNIGHT_STATUS.md`; on failure write `PHASE30A_BLOCKED.txt`. **The pod is never stopped.**

## H18. Smoke test

Before launch (and before these amendments were pushed), the whole pipeline ran with `P30A_SMOKE=<dir>`: 3 pilot
concepts, 2 remaining, 2 traits, 1 placebo, the axis, 16 screening and 24 evaluation questions taken from outside both
real sets (pool index 12000 on), 200 resamples, scratch output, no pushes. It completed every stage without a
traceback; residual norms reproduced Phase 25a exactly; the batched-steering check gave identical greedy continuations.
One change was made after it, before this file was pushed: GPU time now includes model loads (H12). Smoke numbers are
not results. Code bugs found after launch are fixed with an entry in `PHASE30A_DISCLOSURES.md`.

## H19. Predictions scoring

`report_30a.py` scores each machine-readable prediction against the outcome (bool: true or false; range: inside or
outside), and lists any prediction whose quantity ends up `N/A` as unscorable.
