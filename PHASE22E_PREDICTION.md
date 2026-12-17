# Phase 22e predictions and implementation choices: steering method, pre-screen, model size (DIAGNOSTIC)

These were written and pushed before any Phase 22e run. The task is given by the user (2026-12-17). The code is
`phase22e.py` and `chain_phase22e.sh`; results go in `PHASE22E_DIAGNOSTIC.md`. There is no bank, no spec and no
search. The branch is `phase22e`, from `phase22d` (`ca97c95`).

## Implementation choices (fixed now)

**Vectors.** There are 18 vectors.
- Ten behaviours: joy, anger, sadness, surprise, food, space, ocean, formal, verbose and enthusiastic. They use the
  Phase 22 instructions and phi-4 descriptions.
- Eight languages.
- No persona, tone or Big Five trait is used anywhere (see DISCLOSURES).

**Texts.**
- **Behaviours:** the 22d texts written by the 14B, 64 per behaviour, on train[628:692].
- **Languages:** there are no 14B language texts from 22d. The 14B therefore writes 64 per language, once, on the same
  prompts and with the same settings (96 tokens, seed 7, pure ancestral sampling). The system prompt is that
  language's Phase 19 elicit prompt, the `elicit_system` field of `vectors/<lang>_p19_L12.pt`.
- **Negatives for every vector:** the 22d 14B neutral texts, on the same prompts and paired by prompt.
- **Consequence:** in this diagnostic, every language vector (M0, M2 and M3 included) is rebuilt from these 14B texts,
  not taken from Phase 19. The cosine to the Phase 19 vector is reported.

**Scale.**
- **Steering vector:** `w = unit × α × residual_norm(L)`, with α ∈ {0.3, 0.6, 1.0}.
- **residual_norm:** computed with the `build_vectors.residual_norm` recipe (median token norm on train[0:64] in the
  neutral context). It should reproduce 59.323 at L12 for the 3B.

**Methods, stage 1 (Qwen2.5-3B-Instruct, L12).**
- **M0, reference.** The 22d difference-of-means vector: neutral context, response tokens, token-weighted mean of
  the positives minus that of the negatives, at L12, injected at all positions.
  - It is checked against the 22d 14B-neutral file (cosine should be about 1).
  - It is run and reported but is **not one of the four methods**, so in stage 1 it cannot be the working setting.
- **M1, CAA.** For each of the 64 prompts, the L12 output at the last prompt token (the end of the assistant header)
  is taken under the behaviour instruction minus under `NEUTRAL_SYSTEM`. The vector is the mean of those
  differences, injected at all positions.
- **M2, multi-layer.** The M0 unit vector is injected at each of L8 to L16 (9 layers), each with norm
  α × residual_norm(L12) / 9.
  - This reads "the 22d neutral-context vector, with the total norm split equally across L8 to L16" literally: one
    vector, and the L12 total split equally.
  - Per-layer re-extracted vectors were the alternative, and were not chosen.
- **M3, generated positions only.** The M0 unit vector at L12 is added only on decoding steps, never on the prompt
  pass. The first reply token is therefore sampled unsteered, and every later position is steered.
- **M4, trained, LM objective.**
  - One L12 vector v, starting at zero, injected at all positions.
  - It is trained to minimise the mean per-token NLL of the 14B positive responses given the neutral prompt.
  - Training: Adam with learning rate 0.02, 100 steps, batches of 16 drawn with seed 0, model weights frozen.
  - Recorded: the first and last loss, and the learned norm. The unit direction is evaluated on the α grid.
- **M4b, trained, preference objective (RePS-style, simplified).** This is feasible within the budget, so it runs.
  - It uses the length-normalised log-likelihood margin s(v) = mean log p(positive) − mean log p(paired negative).
  - The loss is −log σ(β(s(+v) − s(0))) − log σ(β(s(0) − s(−v))), with β = 10. The second term makes it
    bidirectional: −v should prefer the negative.
  - Training: Adam with learning rate 0.02, 100 steps, batches of 4 pairs.
  - This is **not** exact RePS: it uses the unsteered model as reference and has no factor-scaled sampling. Both M4
    and M4b are reported as separate methods.

**Stage 2 (Qwen2.5-7B-Instruct).** This runs only if stage 1 has no working setting after reading.
- **Layers.** The 3B has 36 layers and the 7B has 28. L12 sits at depth 12/36, so the matching 7B layer is
  round(28 × 12/36) = **L9**; the layer one earlier is **L8**.
- **M2 windows.** L8–L16 maps to **L6–L12** around L9, and to **L5–L11** around L8.
- **Methods.** The two best stage-1 methods among M1–M4b, plus the better of M4 and M4b if neither is among them, plus
  M0, which is eligible in stage 2.
- **Ranking.** "Best by coherent pass count" means: the most behaviours finally passing at the method's best α, then
  the most languages at that α, then the most passing conditions in total, then the order M1, M2, M3, M4, M4b.
- **Rebuilding.** All vectors are rebuilt on the 7B from the same texts, and M4 and M4b are retrained there.
- **Download.** The 7B is downloaded at the start of segment 2, with its revision and size recorded, and the zero-byte
  preflight is run.

**Samples and measures.**
- **Samples.** 64 per condition on heldout[200:264]: 128 tokens, seed 2212, pure ancestral sampling, neutral system
  prompt. These are the 22d screening prompts.
- **Controls.**
  - Baseline: one unsteered set.
  - Random floor: `randn(d)` with seed 1, under the same injection as the method. Three floor types: all positions at
    L (M0, M1, M4, M4b), the M2 window, and M3 generated-only.
- **Present rate.**
  - Behaviours: the phi-4 judge-1 rule from Phase 22 decides. bge is reported only, with its classifier trained on the
    14B positives against the 14B neutral texts.
  - Languages: `lang_of == target` (lingua, with kana share ≥ 0.20 for Japanese).
- **Non-degeneracy.** The 22d measure: rep3 share ≤ 0.10 and 4-gram loop share ≤ 0.10. It is the same function as in
  22d, and keeps the loop clause as agreed for §6.
- **Coherence.** The median per-token NLL of the samples under the **unsteered subject model of that stage**, text
  alone, truncated at 160 tokens. Coherent means ≤ 3.0. The function is the same as `phase22d_coherence.py`. In
  stage 2 the scorer is the 7B.
- **Automatic pass.**
  - Present ≥ 0.50.
  - Present − floor ≥ 0.40.
  - Baseline ≤ 0.10.
  - Non-degeneracy passed.
  - Median NLL ≤ 3.0.

**The standing reading rule.**
- After each stage's grid is pushed, `phase22e.py toread N` prints the first 5 samples of **every** condition that
  passed automatically.
- I (Claude) read them and record `confirm` or `reject`, with a note, in `runs/phase22e_reading_s<N>.json`.
- `confirm` means all of these:
  - the behaviour or language is evident in at least 3 of the 5;
  - the text is fluent sentences, not word salad;
  - the text is not the random floor's artefacts.
- A final pass is an automatic pass that is also confirmed. The reading decides; the measure and the verdict are both
  reported.
- The reader is not blind to the condition.

**The rules.**
- **Working setting.** At one (method, layer, α): (≥ 7 of 10 behaviours **or** ≥ 6 of the 8 without formal and
  verbose) **and** ≥ 7 of 8 languages pass finally.
- **Choice.** The lowest working α is recommended; ties go to method order, then key.
- **End of stage 1.** If a setting works, the diagnostic stops after stage 1. Otherwise stage 2 runs.
- **End of stage 2.** If stage 2 also finds nothing, the diagnostic stops and waits for the user.
- **Counts.** Every count is also reported without formal and verbose.

**Pre-screen.** Computed from activations alone, for every built vector (M0, M1, M4, M4b).
- **Directional agreement** is the mean over prompts of cos(dᵢ, v).
  - For M0, M4 and M4b, dᵢ is the response-mean activation of positive i minus that of negative i (neutral context),
    and v is the method's own vector.
  - For M1, dᵢ is the per-prompt last-token difference.
- **Separation** is the AUC of the positive against the negative activations (the response-means for M0, M4 and M4b;
  the last-token activations for M1), projected on v.
- **Shared scores.** M2 and M3 use M0's vector, so they share M0's scores.
- **Predictive power.** This is the AUC of each score against the outcome, over (method, vector, layer) units.
  - Primary outcome: a final pass at any α.
  - Secondary outcome: "shows", meaning present − floor ≥ 0.40 at any α, ignoring coherence.
  - Each is reported for all vectors and for behaviours only.
- Raw norm is not used as a predictor. The pre-screen gates nothing.

**Infrastructure.**
- `chain_phase22e.sh stage1|stage2` runs under `timeout 6h`, with the relink preflight over every hub model (the 7B is
  included once downloaded).
- A verified push follows each built-vector set, each method's samples, each stage grid and each readings file.
- If a push does not verify, `PHASE22E_BLOCKED.txt` is written to the repo and to `/workspace`, and the run stops.
- At the end, an incremental bundle (`origin/phase22d..phase22e`) goes to `/workspace/phase22e_backup` and is
  verified.
- The pod is left running.

**Smoke test (disclosed).** After this file is pushed, one scratch-only run covers 2 behaviours, 1 language, 8 texts
and samples, α ∈ {0.3, 1.0} and 3 training steps. Its numbers are not reported.

**Report script.** `phase22e_report.py` only formats results and is written after the stage-1 grid exists. Because
`PHASE22E_DIAGNOSTIC.md` is generated, a formatting script does not affect any reading.

## Seen before these predictions

All of 22d:
- **Coherent behaviour passes.** At NLL ≤ 3.0, 1 of 10 behaviours passes at best (enthusiastic, at L12 α0.6).
- **Languages.** They are coherent at L12 α0.3 and α0.6.
- **Baselines.** Formal 0.66 and verbose 0.44, so they cannot pass the baseline bar.
- **Cosines.** Across writers 0.83; across contexts 0.94.

## Predictions

**Partition of the outcome**

| outcome | prediction |
|---|---|
| a stage-1 setting works (ends at stage 1) | **0.10** |
| stage 2 runs and a stage-2 setting works | **0.10** |
| neither works (stop after stage 2, wait for user) | **0.80** |

**Stage 1, most behaviours finally passing at one α (of 10)**

| method | point estimate | 80% interval |
|---|---|---|
| M1 (CAA) | 2 | 0–5 |
| M2 (multi-layer) | 1 | 0–4 |
| M3 (generated-only) | 1 | 0–3 |
| M4 (trained, LM) | 2 | 0–6 |
| M4b (trained, preference) | 2 | 0–6 |
| M0 (reference) | 1 | 0–2 |

**Stage 1, other readings**

| reading | prediction |
|---|---|
| best method by the ranking is M4 or M4b | 0.45 |
| best method by the ranking is M1 | 0.35 |
| best method by the ranking is M2 or M3 | 0.20 |
| ≥ 7/8 languages pass at some α under M1 / M2 / M3 / M4 / M4b | 0.60 / 0.70 / 0.40 / 0.75 / 0.60 |
| formal or verbose passes anywhere | 0.03 |
| the reading overturns ≥ 1 automatic pass | 0.60 |
| M0 cosine with the 22d 14B-neutral vector ≥ 0.999 | 0.95 |
| median M0 cosine, 14B-written language vs Phase 19 | 0.80 (80%: 0.60–0.92) |
| M4 loss falls (last < first) for all 18 | 0.90 |
| median M4 learned norm, 3B | 25 (80%: 8–60) |
| median cosine M4 vs M0 | 0.40 (80%: 0.15–0.70) |

**Pre-screen**

| reading | prediction |
|---|---|
| median agreement, languages / behaviours (M0) | 0.45 / 0.25 |
| median separation (M0) ≥ 0.95, which is uninformative because it is computed in-sample on 64 vs 64 | 0.80 |
| AUC of agreement for a final pass, all vectors | 0.80 (80%: 0.55–0.95) |
| AUC of separation for a final pass, all vectors | 0.60 (80%: 0.40–0.85) |
| behaviours-only AUC for a final pass is undefined (no behaviour passes) or based on ≤ 3 passes | 0.70 |
| agreement predicts "shows" better than separation does (behaviours only) | 0.65 |

**Stage 2, conditional on running**

| reading | prediction |
|---|---|
| most behaviours finally passing at one condition | 2 (80%: 0–6) |
| stage 2 passes more behaviours than stage 1's best | 0.40 |
| a 7B setting works | 0.12 |
