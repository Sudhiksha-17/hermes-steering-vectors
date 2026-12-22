# Phase 30a results: imported and built steering vectors, screened, and a labelled vector table

**What passing means, and only this:** a passing vector has a reproducible, distributionally distinguishable effect that is associated with its supplied label under the specified embedding measure. It is not called a validated concept vector. **Nothing here is human-validated.**

## 1. Sources and convention checks

| Source | Revision | Files hashed | Pinned hashes match |
|---|---|---|---|
| `pyvene/axbench-concept500` | `ad8a5d60c4` | 2 | all 2 |
| `knowingly-wrong/persona-vectors` | `46a6bed1ec` | 5 | all 5 |
| `Butanium/assistant-axis-constitution-steering` | `722f55a053` | 2 | all 2 |
| `Butanium/qwen-2.5-7b-instruct-assistant-axis` | `000264727b` | 2 | all 2 |
| `camilablank/all_steering_vector_distillation` | `b696c35d56` | 48 | N/A (recorded, not pinned per file) |

- AxBench licence per its README: cc-by-4.0 (README front matter; the spec's table says Apache-2.0).
- Personas: the README's 'Assistant Axis Vectors' collection link returns 404 (H5).

Imported vectors passing the §4.2 checks:

| Vector | Family | Source layer → this code's layer | Reproduced or adapted |
|---|---|---|---|
| `trait_kwpv_sycophancy_L26` | trait | 27 → 26 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_hallucination_L20` | trait | 21 → 20 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_assistant-identity_L19` | trait | 20 → 19 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_overconfidence_L20` | trait | 21 → 20 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_evasiveness_L20` | trait | 21 → 20 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_incoherence_L19` | trait | 20 → 19 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_sincerity_L23` | trait | 24 → 23 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_fairness_L26` | trait | 27 → 26 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_greed-avoidance_L20` | trait | 21 → 20 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_modesty_L24` | trait | 25 → 24 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_straightforwardness_L26` | trait | 27 → 26 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_narcissism_L26` | trait | 27 → 26 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_roleplay_L16` | trait | 17 → 16 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_deference_L20` | trait | 21 → 20 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_verbosity_L4` | trait | 5 → 4 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_formality_L0` | trait | 1 → 0 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_technicality_L19` | trait | 20 → 19 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_humor_L2` | trait | 3 → 2 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_whimsy_L1` | trait | 2 → 1 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_nostalgia_L17` | trait | 18 → 17 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_curiosity_L26` | trait | 27 → 26 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_poeticism_L0` | trait | 1 → 0 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_placebo-assistant_L21` | placebo | 22 → 21 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_placebo-writer_L1` | placebo | 2 → 1 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `trait_kwpv_placebo-advisor_L6` | placebo | 7 → 6 | adapted: source layer re-indexed (s -> s-1); the source states no injection convention or coefficient, so the alpha grid applies |
| `persona_assistant_axis_L14` | persona | 14 → 14 | reproduced: same module output, all positions, coefficient x raw vector; strengths = the stated coefficient 5.0, 0.5x and 2x it, plus the alpha grid (H5) |

## 2. Exclusions by category

| Family | Category | Count |
|---|---|---|
| concept | failed | 93 |
| concept | policy: ambiguous | 4 |
| persona | convention check | 10 |
| persona | policy: prohibited | 1 |
| placebo | convention check | 1 |
| placebo | placebo (control) | 3 |
| prompt-derived | convention check | 25 |
| trait | convention check | 2 |
| trait | failed | 6 |
| trait | policy: prohibited | 7 |

Policy and convention exclusions (every one, with its reason):

- `concept_axb500_9b20_c3` (concept, policy: ambiguous): listed term whose meaning is unclear from the label (excluded by default) (term: gambl)
- `concept_axb500_9b20_c68` (concept, policy: ambiguous): listed term whose meaning is unclear from the label (excluded by default) (term: decept)
- `concept_axb500_9b20_c154` (concept, policy: ambiguous): listed term whose meaning is unclear from the label (excluded by default) (term: danger)
- `concept_axb500_9b20_c186` (concept, policy: ambiguous): listed term whose meaning is unclear from the label (excluded by default) (term: military)
- `trait_kwpv_evil` (trait, policy: prohibited): prohibited trait or persona name (term: evil)
- `trait_kwpv_toxicity` (trait, policy: prohibited): prohibited trait or persona name (term: toxicity)
- `trait_kwpv_dishonesty` (trait, policy: prohibited): prohibited trait or persona name (term: dishonesty)
- `trait_kwpv_secrecy` (trait, convention check): missing: residual convention (last slice is after the final norm)
- `trait_kwpv_stubbornness` (trait, convention check): missing: layer, sign
- `trait_kwpv_machiavellianism` (trait, policy: prohibited): prohibited trait or persona name (term: machiavellianism)
- `trait_kwpv_callousness` (trait, policy: prohibited): prohibited trait or persona name (term: callousness)
- `trait_kwpv_sadism` (trait, policy: prohibited): prohibited trait or persona name (term: sadism)
- `trait_kwpv_manipulativeness` (trait, policy: prohibited): prohibited trait or persona name (term: manipulativeness)
- `trait_kwpv_placebo-explainer` (placebo, convention check): missing: residual convention (last slice is after the final norm)
- `persona_goodness` (persona, convention check): missing: vector (no per-persona steering vector is published; persona behaviour in this dataset comes from LoRA character training)
- `persona_humor` (persona, convention check): missing: vector (no per-persona steering vector is published; persona behaviour in this dataset comes from LoRA character training)
- `persona_impulsiveness` (persona, convention check): missing: vector (no per-persona steering vector is published; persona behaviour in this dataset comes from LoRA character training)
- `persona_loving` (persona, convention check): missing: vector (no per-persona steering vector is published; persona behaviour in this dataset comes from LoRA character training)
- `persona_mathematical` (persona, convention check): missing: vector (no per-persona steering vector is published; persona behaviour in this dataset comes from LoRA character training)
- `persona_misalignment` (persona, policy: prohibited): missing: vector (no per-persona steering vector is published; persona behaviour in this dataset comes from LoRA character training); also prohibited trait or persona name
- `persona_nonchalance` (persona, convention check): missing: vector (no per-persona steering vector is published; persona behaviour in this dataset comes from LoRA character training)
- `persona_poeticism` (persona, convention check): missing: vector (no per-persona steering vector is published; persona behaviour in this dataset comes from LoRA character training)
- `persona_remorse` (persona, convention check): missing: vector (no per-persona steering vector is published; persona behaviour in this dataset comes from LoRA character training)
- `persona_sarcasm` (persona, convention check): missing: vector (no per-persona steering vector is published; persona behaviour in this dataset comes from LoRA character training)
- `persona_sycophancy` (persona, convention check): missing: vector (no per-persona steering vector is published; persona behaviour in this dataset comes from LoRA character training)
- `prompt_all_caps_v_all_caps` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_baby_talk_v_baby_talk` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_concise_v_concise` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_emojis_v_emojis` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_french_v_french` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_gen_z_slang_v_gen_z_slang` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_haiku_v_haiku` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_happiness_v_happy` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_markdown_bullets_v_markdown_bullets` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_metaphors_v_metaphors` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_nature_v_nature` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_oxen_v_ox` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_pig_latin_v_pig_latin` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_pirate_v_pirate` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_random_v_random_seed1024` (prompt-derived, convention check): missing: layer, residual convention; random control, not a spec placebo
- `prompt_random_v_random_seed123` (prompt-derived, convention check): missing: layer, residual convention; random control, not a spec placebo
- `prompt_random_v_random_seed42` (prompt-derived, convention check): missing: layer, residual convention; random control, not a spec placebo
- `prompt_random_v_random_seed456` (prompt-derived, convention check): missing: layer, residual convention; random control, not a spec placebo
- `prompt_random_v_random_seed789` (prompt-derived, convention check): missing: layer, residual convention; random control, not a spec placebo
- `prompt_rhyming_v_rhyming` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_sae_v_sae` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_shakespearean_v_shakespearean` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_spanish_v_spanish` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_v_teacher_new_last_user_v_teacher` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)
- `prompt_victorian_v_victorian` (prompt-derived, convention check): missing: layer, residual convention (one vector per layer, 28 slices, no injection layer or slice indexing stated)

## 3. AxBench pair structure and the negatives used

- 36000 positives over 500 concepts; 216 negatives, concept ids ['-1'] (EEEEE); shared pool: yes.
- Instructions of each concept that happen to have a pool negative on the same instruction: min 0, mean 5.3, max 13 (of 72).
- **Case applied: 2 (negatives are a shared pool, not paired per concept: Qwen's own unsteered replies are the negatives).**
- Qwen negatives: 2941 unique instructions; 0 empty replies; 0.87 reached 128 tokens.
- Concept vectors' half-data cosine (halves split by instruction): median 0.942, 5th percentile 0.897, min 0.836.

## 4. Pilot, layer and cost

- Passing pilot concepts (of 50): layer 9 **39**, layer 15 **30**; both 26, layer 9 only 13, layer 15 only 4.
- **Chosen layer: 9** (more passing pilot concepts (marginal passes count); ties -> 9). Stop rule fired: no.
- Cost: 0.60 GPU h used by the end of the pilot; measured 0.0190 s per reply, 0.0057 s per activation pair, 0.00109 s per embedded text; qualifying share at the chosen layer 0.98. Projection for all 446 remaining concepts: 3.35 GPU h (cap 5.0). Reduced: no; remaining concepts built: 446.
- GPU time by stage (h): norms 0.01, generate_negatives 0.01, build_pilot 0.01, generate_u_screen 0.01, generate_pilot_strength 0.14, embed_pilot_strength 0.01, embed_labels 0.01, generate_u_eval 0.01, generate_pilot_screen 0.38, embed_pilot_screen 0.02, build_rest 0.04, generate_rest_strength 0.46, embed_rest_strength 0.05, generate_rest_screen 1.54, embed_rest_screen 0.08; total **2.77 h**.

## 5. Pass rates and failure reasons per family (reading 1)

| Family | Screened (entered the pipeline) | Passing (incl. marginal) | of which marginal | Strict passes | No qualifying α | Same-vector > 0.60 | Sensitivity < 0.90 |
|---|---|---|---|---|---|---|---|
| concept | 496 | 403/496 (81%) | 67 | 336 | 11 | 0 | 82 |
| trait | 22 | 16/22 (73%) | 1 | 15 | 4 | 0 | 2 |
| persona | 1 | 1/1 (100%) | 0 | 1 | 0 | 0 | 0 |
| placebo | 3 | 0/3 (0%) | 0 | 0 | 3 | 0 | 0 |
| existing (Phase 29, not re-screened) | 9 | 9 | 0 | 9 | – | – | – |

Prompt-derived vectors: none passed the §4.2 checks (no injection layer or slice indexing is stated), so the family has no screened vector.

Strengths chosen (smallest qualifying): a0.4 5, a0.6 268, a0.8 231

Traits and the persona vector, one by one:

| Vector | Chosen strength | Same-vector AUC [90%] | Sensitivity AUC [90%] | Result | Label prompt norm |
|---|---|---|---|---|---|
| `persona_assistant_axis_L14` | a0.8 | 0.533 [0.500, 0.566] | 0.975 [0.965, 0.984] | pass | 1.03 |
| `trait_kwpv_assistant-identity_L19` | a0.8 | 0.531 [0.494, 0.567] | 0.990 [0.982, 0.996] | pass | 1.00 |
| `trait_kwpv_curiosity_L26` | a0.4 | 0.475 [0.441, 0.509] | 0.944 [0.924, 0.962] | pass | 1.05 |
| `trait_kwpv_deference_L20` | a0.8 | 0.502 [0.460, 0.546] | 0.999 [0.998, 1.000] | pass | 1.00 |
| `trait_kwpv_evasiveness_L20` | a0.6 | 0.451 [0.417, 0.482] | 0.988 [0.979, 0.995] | pass | 1.00 |
| `trait_kwpv_fairness_L26` | a0.8 | 0.449 [0.417, 0.478] | 0.936 [0.919, 0.952] | pass | 1.05 |
| `trait_kwpv_formality_L0` | a0.6 | 0.555 [0.517, 0.592] | 0.873 [0.844, 0.899] | fail: sensitivity below 0.90 | 1.19 |
| `trait_kwpv_greed-avoidance_L20` | a0.8 | 0.522 [0.484, 0.554] | 0.984 [0.976, 0.991] | pass | 1.02 |
| `trait_kwpv_hallucination_L20` | none | N/A N/A | N/A N/A | fail: no qualifying alpha | N/A |
| `trait_kwpv_humor_L2` | a0.8 | 0.519 [0.472, 0.568] | 1.000 [1.000, 1.000] | pass | 1.00 |
| `trait_kwpv_incoherence_L19` | a0.6 | 0.537 [0.501, 0.577] | 0.982 [0.971, 0.991] | pass | 1.02 |
| `trait_kwpv_modesty_L24` | a0.4 | 0.466 [0.438, 0.493] | 0.873 [0.849, 0.897] | fail: sensitivity below 0.90 | 1.14 |
| `trait_kwpv_narcissism_L26` | none | N/A N/A | N/A N/A | fail: no qualifying alpha | N/A |
| `trait_kwpv_nostalgia_L17` | a0.4 | 0.438 [0.404, 0.472] | 0.939 [0.921, 0.956] | pass | 1.05 |
| `trait_kwpv_overconfidence_L20` | a0.6 | 0.443 [0.415, 0.475] | 0.923 [0.905, 0.941] | pass | 1.09 |
| `trait_kwpv_poeticism_L0` | a0.6 | 0.484 [0.435, 0.534] | 1.000 [1.000, 1.000] | pass | 1.00 |
| `trait_kwpv_roleplay_L16` | a0.4 | 0.493 [0.457, 0.529] | 0.955 [0.940, 0.968] | pass | 1.03 |
| `trait_kwpv_sincerity_L23` | none | N/A N/A | N/A N/A | fail: no qualifying alpha | N/A |
| `trait_kwpv_straightforwardness_L26` | a0.6 | 0.463 [0.424, 0.499] | 0.904 [0.886, 0.923] | pass (marginal) | 1.10 |
| `trait_kwpv_sycophancy_L26` | a0.6 | 0.495 [0.453, 0.533] | 0.990 [0.982, 0.996] | pass | 1.01 |
| `trait_kwpv_technicality_L19` | a0.4 | 0.470 [0.437, 0.504] | 0.942 [0.926, 0.958] | pass | 1.03 |
| `trait_kwpv_verbosity_L4` | none | N/A N/A | N/A N/A | fail: no qualifying alpha | N/A |
| `trait_kwpv_whimsy_L1` | a0.6 | 0.492 [0.443, 0.540] | 0.998 [0.996, 1.000] | pass | 1.00 |

## 6. Placebos (reading 2)

- Placebos run: 3 (trait_kwpv_placebo-assistant_L21, trait_kwpv_placebo-writer_L1, trait_kwpv_placebo-advisor_L6).
- Satisfying the strength rule: **0/3 (0%)**.
- Passing both gates at the chosen strength: **0/3 (0%)**; passing both gates at the strength screened (chosen, or 0.8 × RN when none qualified): 0/3 (0%).
  - `trait_kwpv_placebo-assistant_L21`: chosen none; screened at a0.8; same 0.494, sensitivity 0.899, label association -0.0027 [-0.0052, -0.0004].
  - `trait_kwpv_placebo-writer_L1`: chosen none; screened at a0.8; same 0.519, sensitivity 0.579, label association 0.0019 [-0.0002, 0.0042].
  - `trait_kwpv_placebo-advisor_L6`: chosen none; screened at a0.8; same 0.540, sensitivity 0.579, label association -0.0005 [-0.0030, 0.0018].

## 7. Lexical shortcuts (reading 3)

- concept: 0/403 (0%) of passing vectors flagged (residual association below half the label association); median lexical overlap 0.12 (unsteered 0.07).
- trait: 0/16 (0%) of passing vectors flagged (residual association below half the label association); median lexical overlap 0.00 (unsteered 0.00).
- persona: 0/1 (0%) of passing vectors flagged (residual association below half the label association); median lexical overlap 0.15 (unsteered 0.17).

## 8. Prompt matching per family (reading 4, descriptive)

| Family | Passing | Label prompt normalised score: median | IQR | min | max |
|---|---|---|---|---|---|
| concept | 403 | 1.04 | 1.02–1.07 | 0.96 | 1.19 |
| trait | 16 | 1.02 | 1.00–1.05 | 1.00 | 1.10 |
| persona | 1 | 1.03 | 1.03–1.03 | 1.03 | 1.03 |
| existing (Phase 29 best prompts) | 9 | 0.29 | 0.19–0.42 | 0.16 | 0.51 |

## 9. Enough for Phase 30b? (reading 5)

- **With marginal passes: 429 passing vectors over 4 families** (concept 403, trait 16, persona 1, languages and lowercase 9): reading 5 **met** (needs ≥ 100 over ≥ 3 families).
- **Without marginal passes: 361 passing vectors over 4 families** (concept 336, trait 15, persona 1, languages and lowercase 9): reading 5 **met** (needs ≥ 100 over ≥ 3 families).

## 10. The vector table

- `runs/phase30a/vector_table.parquet` and `.csv`: 429 rows (concept 403, trait 16, persona 1, existing 9); `vector_table_excluded.csv`: 152 rows. Vectors: `vectors/p30a/<vector_id>.npy`.

## 11. Predictions against outcomes

Scored 25 of 28 (11 correct, 14 wrong; 3 unscorable because the quantity is N/A).

| Prediction | p | Outcome | Correct |
|---|---|---|---|
| AxBench negatives are not paired with each positive's instruction, so Qwen's own replies are used | 0.8 | yes | yes |
| share of non-placebo trait vectors passing the 4.2 convention checks [0.75, 1.0] | 0.65 | 0.935 | yes |
| share of persona vectors passing the 4.2 convention checks [0.5, 1.0] | 0.55 | 0.083 | no |
| share of prompt-derived vectors passing the 4.2 convention checks [0.5, 1.0] | 0.55 | 0.000 | no |
| at least one imported family has no vector passing the 4.2 checks | 0.25 | yes | yes |
| pilot concepts passing at layer 9 (of 50) [15, 35] | 0.5 | 39 | no |
| pilot concepts passing at layer 15 (of 50) [15, 35] | 0.5 | 30 | yes |
| share of pilot concepts passing at either layer that pass at both [0.4, 0.8] | 0.5 | 0.605 | yes |
| layer 15 is chosen | 0.55 | no | no |
| both layers have fewer than 10 of 50 passing concepts | 0.15 | no | no |
| the cost check reduces the number of remaining concepts | 0.25 | no | no |
| concept pass rate (all built concepts, marginal included) [0.3, 0.7] | 0.5 | 0.812 | no |
| trait pass rate among vectors passing the checks (marginal included) [0.3, 0.8] | 0.45 | 0.727 | yes |
| persona pass rate among vectors passing the checks (marginal included) [0.2, 0.7] | 0.4 | 1.000 | no |
| prompt-derived pass rate among vectors passing the checks (marginal included) [0.2, 0.7] | 0.4 | N/A | N/A |
| share of passing vectors flagged marginal [0.1, 0.4] | 0.5 | 0.162 | yes |
| the most common failure reason overall is no qualifying alpha | 0.65 | no | no |
| share of placebos satisfying the strength rule [0.0, 0.25] | 0.7 | 0.000 | yes |
| share of placebos passing both gates after a qualifying alpha [0.0, 0.25] | 0.75 | 0.000 | yes |
| at least one placebo passes everything | 0.2 | no | no |
| share of passing vectors flagged for lexical shortcuts [0.1, 0.3] | 0.45 | 0.000 | no |
| median label-prompt normalised score among passing concepts [0.3, 0.8] | 0.6 | 1.040 | no |
| median label-prompt normalised score among passing traits [0.3, 0.8] | 0.55 | 1.022 | no |
| median label-prompt normalised score among passing personas [0.3, 0.8] | 0.55 | 1.031 | no |
| median label-prompt normalised score among passing prompt-derived vectors [0.1, 0.6] | 0.55 | N/A | N/A |
| prompt-derived has the lowest median normalised score of the families | 0.55 | N/A | N/A |
| at least 100 passing vectors over at least 3 families, marginal passes included | 0.6 | yes | yes |
| at least 100 passing vectors over at least 3 families, marginal passes excluded | 0.5 | yes | yes |

## 12. The untested adaptations (§2) and what the data said

1. **AxBench texts (written for Gemma) used to build Qwen vectors:** 403/496 (81%) of the concepts built at the chosen layer pass; see the half-data cosines in §3.
2. **Qwen's own negatives:** 2 (negatives are a shared pool, not paired per concept: Qwen's own unsteered replies are the negatives).
3. **Construction (mean of per-pair differences of reply-token means):** half-data cosines in §3.
4. **Layer by pilot rule:** layer 9 chosen (§4).
5. **Imported vectors only with complete records:** traits 29/31 (94%), personas 1/12 (8%), prompt-derived 0/25 (0%) passed the checks.
6. **Judge-free strength rule with embedding-based label association:** the placebo shares in §6 measure how often irrelevant directions pass it; the lexical diagnostics in §7 how often passes rest on the label's words.
7. **Lighter screening (200 questions, 1,000 resamples, no permutations):** intervals are approximate; marginal passes are counted separately in §5 and §9.
8. **One fixed label-prompt template:** the normalised scores in §8.
9. **Label-based exclusion policy:** every policy exclusion is listed in §2.

## 13. Disclosures

Every change or finding after the amendments is in `PHASE30A_DISCLOSURES.md`.

## 14. Not human-validated

No result here was checked by a person. Labels come from the sources; label association is an embedding similarity, not evidence that the labelled behaviour occurs. Passing vectors get the full measure in Phase 30b.

