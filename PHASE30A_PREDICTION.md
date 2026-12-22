# Phase 30a predictions

Written **before any source content was opened**. The only information used about the sources was that the four
repositories exist (repository type and head revision: `pyvene/axbench-concept500` dataset `ad8a5d6`,
`knowingly-wrong/persona-vectors` model `46a6bed`, `Butanium/assistant-axis-constitution-steering` dataset `722f55a`,
`camilablank/all_steering_vector_distillation` model `b696c35`). File lists, file counts, formats and metadata had not
been read. These predictions are therefore stated partly as shares rather than counts. They are pushed and verified
before the amendments, which need the file formats, and before any stage runs.

Everything below is a forecast; nothing here is a result. Probabilities are my honest confidence.

## Narrative

- **AxBench pairs.** I expect the negatives are a shared pool (genre-matched replies without the concept, not answering
  each positive's instruction), so Qwen's own unsteered replies become the negatives. Confidence 0.80.
- **Imports.** I expect most trait vectors to have complete convention records (they come from a persona-vectors style
  pipeline that states model, layer and sign). Persona and prompt-derived records are less certain; some will be
  excluded for a missing layer or residual convention.
- **Pilot.** Concept steering at up to 0.8 × the layer's median residual norm is strong, so I expect sensitivity to be
  met often at the top strengths; the binding conditions will be the label association and the 0.90 sensitivity gate
  at the chosen (smallest qualifying) strength. I expect 15 to 35 of 50 to pass at each layer, slightly more at
  layer 15, which is then chosen. The stop rule is unlikely to fire.
- **Placebos.** Random-like directions at high α are distinguishable, but they should rarely raise similarity to an
  unrelated label, so I expect most to fail the strength rule.
- **Lexical shortcuts.** Some concept passes will rest on the steered model writing the label's words; I expect a
  minority (roughly 10 to 30% of passing concepts) to be flagged.
- **Prompt matching.** Label prompts will reproduce the steered distribution poorly: normalised scores mostly 0.3 to
  0.8, best for prompt-derived vectors (whose prompt is the source of the vector).
- **Reading 5.** I expect at least 100 passing vectors over at least 3 families, with confidence about 0.60, mostly from
  concepts.

## Machine-readable predictions

`p` is the probability that the statement is true. Ranges are inclusive.

```json
[
 {"id": "axbench|negatives_unpaired", "type": "bool", "statement": "AxBench negatives are not paired with each positive's instruction, so Qwen's own replies are used", "p": 0.80},
 {"id": "imports|traits_share_pass_checks", "type": "range", "statement": "share of non-placebo trait vectors passing the 4.2 convention checks", "lo": 0.75, "hi": 1.0, "p": 0.65},
 {"id": "imports|personas_share_pass_checks", "type": "range", "statement": "share of persona vectors passing the 4.2 convention checks", "lo": 0.5, "hi": 1.0, "p": 0.55},
 {"id": "imports|prompt_derived_share_pass_checks", "type": "range", "statement": "share of prompt-derived vectors passing the 4.2 convention checks", "lo": 0.5, "hi": 1.0, "p": 0.55},
 {"id": "imports|any_family_wholly_excluded", "type": "bool", "statement": "at least one imported family has no vector passing the 4.2 checks", "p": 0.25},
 {"id": "pilot|pass_L9", "type": "range", "statement": "pilot concepts passing at layer 9 (of 50)", "lo": 15, "hi": 35, "p": 0.50},
 {"id": "pilot|pass_L15", "type": "range", "statement": "pilot concepts passing at layer 15 (of 50)", "lo": 15, "hi": 35, "p": 0.50},
 {"id": "pilot|both_layers_share", "type": "range", "statement": "share of pilot concepts passing at either layer that pass at both", "lo": 0.4, "hi": 0.8, "p": 0.50},
 {"id": "pilot|layer15_chosen", "type": "bool", "statement": "layer 15 is chosen", "p": 0.55},
 {"id": "pilot|stop_rule_fires", "type": "bool", "statement": "both layers have fewer than 10 of 50 passing concepts", "p": 0.15},
 {"id": "pilot|cost_reduction", "type": "bool", "statement": "the cost check reduces the number of remaining concepts", "p": 0.25},
 {"id": "rate|concepts", "type": "range", "statement": "concept pass rate (all built concepts, marginal included)", "lo": 0.3, "hi": 0.7, "p": 0.50},
 {"id": "rate|traits", "type": "range", "statement": "trait pass rate among vectors passing the checks (marginal included)", "lo": 0.3, "hi": 0.8, "p": 0.45},
 {"id": "rate|personas", "type": "range", "statement": "persona pass rate among vectors passing the checks (marginal included)", "lo": 0.2, "hi": 0.7, "p": 0.40},
 {"id": "rate|prompt_derived", "type": "range", "statement": "prompt-derived pass rate among vectors passing the checks (marginal included)", "lo": 0.2, "hi": 0.7, "p": 0.40},
 {"id": "rate|marginal_share", "type": "range", "statement": "share of passing vectors flagged marginal", "lo": 0.1, "hi": 0.4, "p": 0.50},
 {"id": "fail|main_reason_no_alpha", "type": "bool", "statement": "the most common failure reason overall is no qualifying alpha", "p": 0.65},
 {"id": "placebo|strength_share", "type": "range", "statement": "share of placebos satisfying the strength rule", "lo": 0.0, "hi": 0.25, "p": 0.70},
 {"id": "placebo|both_gates_share", "type": "range", "statement": "share of placebos passing both gates after a qualifying alpha", "lo": 0.0, "hi": 0.25, "p": 0.75},
 {"id": "placebo|any_passes_everything", "type": "bool", "statement": "at least one placebo passes everything", "p": 0.20},
 {"id": "lexical|flagged_share", "type": "range", "statement": "share of passing vectors flagged for lexical shortcuts", "lo": 0.1, "hi": 0.3, "p": 0.45},
 {"id": "prompt|concepts_median", "type": "range", "statement": "median label-prompt normalised score among passing concepts", "lo": 0.3, "hi": 0.8, "p": 0.60},
 {"id": "prompt|traits_median", "type": "range", "statement": "median label-prompt normalised score among passing traits", "lo": 0.3, "hi": 0.8, "p": 0.55},
 {"id": "prompt|personas_median", "type": "range", "statement": "median label-prompt normalised score among passing personas", "lo": 0.3, "hi": 0.8, "p": 0.55},
 {"id": "prompt|prompt_derived_median", "type": "range", "statement": "median label-prompt normalised score among passing prompt-derived vectors", "lo": 0.1, "hi": 0.6, "p": 0.55},
 {"id": "prompt|prompt_derived_lowest", "type": "bool", "statement": "prompt-derived has the lowest median normalised score of the families", "p": 0.55},
 {"id": "reading5|met_with_marginal", "type": "bool", "statement": "at least 100 passing vectors over at least 3 families, marginal passes included", "p": 0.60},
 {"id": "reading5|met_without_marginal", "type": "bool", "statement": "at least 100 passing vectors over at least 3 families, marginal passes excluded", "p": 0.50}
]
```
