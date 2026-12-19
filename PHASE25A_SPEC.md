# Phase 25a: pilot on 6 languages: vector method x layer, then the verbalizer baseline

Status: specification. Nothing runs until `PHASE25A_SPEC.md`, `PHASE25A_AMENDMENTS.md` and `PHASE25A_PREDICTION.md` are pushed and verified. Branch `phase25a` from `phase24-nll` (`7c7d72c`).

This is a **pilot**. Its only job is to decide, on a few languages, which way of building language vectors works on Qwen2.5-7B-Instruct, and whether Anthropic's activation verbalizer can read them. A full sweep over all languages comes later, in a separate pre-registered phase, and only if this pilot gives a clear answer.

## 0. Why, and what each step rests on

Phase 24's FineWeb-2 vectors (trained vectors, layer 9) produced fluent-looking text in the right language that ignored the question: relevance 0.30 to 0.35 against 0.54 to 0.70 for instructed replies (`PHASE24_NLL.md`). The 14B-text vectors were on-topic but weaker at producing the language. This pilot tests the two changes the literature points to, **one factor at a time**:

| Change | Source | Match to this case |
|---|---|---|
| Difference-of-means vectors from web text | Gurgurov et al., CLaS-Bench, Findings of ACL 2026 | Same task, different models (Llama-3.1-8B, Aya-Expanse-8B) |
| A later layer | Michaelov et al., EMNLP 2026 (difference-of-means best in the final third of layers) | Same task, **includes Qwen 2.5 7B** |
| Screening: language, linguistic coherence, relevance, judged per reply | Michaelov et al.; Marchisio et al., EMNLP 2024 (line-level checks); CLaS-Bench (relevance) | High |
| Reading vectors with a pretrained verbalizer | Fraser-Taliente et al., Natural Language Autoencoders, 2026 (`kitft/nla-qwen2.5-7b-L20-av`) | Same model and layer; trained on activations, **not** steering directions |

## 1. Assumptions and guesses, stated plainly

These are choices without strong evidence. They are fixed here so they cannot drift, and each is reported so it can be checked.

1. **Layer 20 as "later layer."** Chosen to match the verbalizer and the final-third finding. Layer 9 is kept as the comparison.
2. **The strength grid** (α in §4) is a guess for difference-of-means on this model. If the best setting is at the edge of the grid, the report says so.
3. **The coherence and relevance thresholds** (within 2 standard deviations of instructed replies, §5) adapt the Michaelov rule; they are not taken from a paper as-is.
4. **The verbalizer's handling of steering directions** is untested by anyone formally. §7 includes a sanity check on real activations first.
5. **Questions:** WildChat, as in earlier phases, for continuity. CLaS-Bench's questions are a later option.
6. **Correctness** is reported only. The paper I would base a pass rule on (Sterz et al., ReCoVeR, 2025) has not been read.

## 2. Rules

- Every threshold, split and decision rule here is fixed before any run. Implementation choices go in the amendments before any run.
- **Do not stop to ask the user anything.** Where something is ambiguous, take the conservative choice, record it, and continue.
- Changes after the amendments go to `PHASE25A_DISCLOSURES.md`. No rule is revised after seeing results.
- **Every number that decides anything is saved** after each condition (the fix from `phase24-nll`).
- A metric with no input reports `N/A`, never `0`. A language with too few usable texts is skipped and reported, never crashes the run.
- Push and verify after every stage.

## 3. Model and languages

- Qwen2.5-7B-Instruct, the same pinned revision as Phase 24.
- **6 pilot languages**, chosen to span scripts and how reliably the 7B follows "Respond in X": **French** (Latin), **Russian** (Cyrillic), **Japanese** (kana and kanji), **Hindi** (Devanagari), **Turkish** (Latin, weaker instructed reliability), **Chinese** (Han).
- No held-out split in this pilot; nothing is trained on these vectors.

## 4. The grid

Two methods × two layers, each at α ∈ {0.2, 0.4, 0.6, 0.8, 1.0}, steering the unit direction at `α × residual_norm(layer)`, at all positions.

**Method D, difference-of-means (no training):**
- At the layer, average the residual activations over all token positions of the 512 FineWeb-2 windows for the language (already downloaded in Phase 24), minus the same average over the English FineWeb windows.
- Also report the variant subtracting the average over all 6 pilot languages and English, as a secondary result.
- Seed agreement: build the vector twice from disjoint halves of the windows; report the cosine.

**Method M, trained vectors from 14B texts:**
- The Phase 22e/24 trained-vector recipe, on the existing Phase 23a 14B texts for the language (lingua-filtered), seeds 0 and 1.

**Instructed reference, per language:** the 7B prompted with "Respond in X." on the same questions and settings. Report its own pass rates too; for some languages it is unreliable (Phase 24).

## 5. Screening, per reply (the literature standard)

64 replies per condition, to the same WildChat screening questions, up to 128 tokens. Each reply gets four checks:

1. **Language adherence:** lingua assigns the whole reply to the target language. Also report the **line pass rate** (every line of more than 4 words in the target language), following Marchisio et al.
2. **Linguistic coherence:** perplexity under a **per-language n-gram model** is no more than 2 standard deviations above the mean of the instructed replies in that language that themselves passed check 1. Use the public KenLM models Michaelov et al. used (González Ponferrada 2024) where available; if a pilot language lacks one, train a small KenLM model on held-out FineWeb-2 text for it and disclose that. Report the steered model's own NLL as well, for comparison with Phase 24, but it decides nothing.
3. **Relevance:** cosine between question and reply under bge-m3 is no less than the instructed replies' mean minus 2 standard deviations, per language. Also report a judge's 0 to 2 relevance score (Qwen2.5-32B-Instruct, CLaS-Bench-style prompt, z-scored) for reading only.
4. **Non-degeneracy:** the Phase 19 rep3 check.

A reply is a **success** only if it passes all four. The **success rate** of a condition is the share of its 64 replies that succeed (the "adhered coherence" idea from Michaelov et al.).

**Correctness, reported only:** 40 English grade-school maths questions with numeric answers (from MGSM's English set). Accuracy for the best α of each method and layer, against the instructed reference and the unsteered model.

**Reading:** for each language, 3 replies from the best condition of each method and layer, with English glosses, chosen with `random.Random(0)`.

## 6. Decision rules for the grid (fixed now)

1. **Best setting:** for each method and layer, take its best α per language. A setting **works** if at least 4 of the 6 languages reach a success rate of at least 0.50.
2. **Recommendation:** among settings that work, recommend the one with the highest mean success rate, preferring method D on a tie (no training needed).
3. **Attribution:** report the method effect (D against M at each layer) and the layer effect (9 against 20 for each method), as paired differences in success rate with bootstrap 90% intervals.
4. **If no setting works,** say so plainly, run §7 only on the single best setting for the sanity part, and recommend no sweep.

## 7. Verbalizer baseline (only on the recommended setting)

**Setup:** download `kitft/nla-qwen2.5-7b-L20-av`, pinned, with the zero-byte check. Use its released inference code and **exact** prompt template (`kitft/nla-inference`). It reads layer 20 only, so this section uses layer-20 vectors only; if the recommended setting is at layer 9, use the best layer-20 setting instead and say so.

**Sanity check first:** run the verbalizer on real layer-20 activations from 10 FineWeb-2 sentences per pilot language. If its descriptions mention the right language in fewer than 5 of 10 for most languages, stop this section and report: the setup or scaling is wrong.

**Then, per language:**
- Feed it the language vector, scaled to the typical norm of layer-20 activations (record how), and generate 5 descriptions.
- Also feed it a zero vector and 5 random directions at the same norm, as controls.
- Turn each description into a one-sentence system prompt with Qwen2.5-14B, using one fixed instruction recorded in the amendments.
- Report: how often the descriptions name the right language; and for the best of the 5 prompts (chosen on training questions), closure on held-out questions plus the behaviour measures (reply language, relevance), against the oracle "Respond in X." and against no prompt.

**Reading:** whether the verbalizer reads steering directions at all. No claim beyond these 6 languages.

## 8. Output

`PHASE25A_RESULTS.md`, in plain language:
- the grid table: success rate per method, layer, α and language, with each check's pass rate;
- the decision-rule readings, the recommended setting, and the method and layer effects;
- seed agreement for each method;
- correctness;
- the sample replies;
- the verbalizer results, including the sanity check and controls;
- predictions against outcomes, and every assumption from §1 with what the data said about it.

## 9. Infrastructure and monitoring

- Pushes use the credentials in `/workspace/.git-credentials`; never print them.
- A driver script handles restarts (`timeout 6h` per segment) independently of the Claude Code session.
- **Monitoring:** every 15 minutes, check the log, status, GPU, and that exactly one run is active; keep notes in `/workspace/MONITOR.md`. If the same error happens twice, stop, diagnose, and fix only plain code bugs, with a disclosure. Never change a rule. If nothing progresses for 45 minutes, investigate.
- At the end: push and verify every branch, write and verify the bundle to `/workspace/phase25a_backup`, update `/workspace/OVERNIGHT_STATUS.md`, then stop the pod. If a push or the bundle fails, leave the pod running and write `PHASE25A_BLOCKED.txt`.

## 10. Budget

About 2 to 3 GPU hours: difference-of-means vectors in minutes; about 24 trained vectors at about 30 seconds each; screening about 1 hour; correctness under 15 minutes; verbalizer download and runs about 30 minutes; closure evaluations about 1 hour.

## 11. Predictions

`PHASE25A_PREDICTION.md`, before any run, with numeric confidences for: which setting is recommended; whether any setting works; the method and layer effects; seed agreement for method D; whether the verbalizer passes its sanity check; how often it names the right language from steering vectors; and closure of verbalizer prompts against the oracle.
