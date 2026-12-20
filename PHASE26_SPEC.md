# Phase 26: can an optimised prompt reproduce a language vector? (ActGCG reproduction)

Status: specification. Nothing runs until `PHASE26_SPEC.md`, `PHASE26_AMENDMENTS.md` and `PHASE26_PREDICTION.md` are pushed and verified. Branch `phase26` from `phase25a` (`ae870cb`).

## 0. Question, and why

Phase 25a found that difference-of-means vectors at layer 9 steer 6 languages cleanly, but that even the ideal plain prompt ("Respond in X.") closes only 6 to 22% of the KL gap. The reply language is a small part of what the vector changes.

This phase asks: **can an optimised prompt capture much more of a vector than "Respond in X."?** If yes, optimised prompts are the right training targets for the translator, and the translator's job becomes producing in one pass what an optimiser finds per vector.

## 1. Sources, and how this phase departs from them

**Akar, *Creating Steering Vectors via Input Optimisation*, bachelor's thesis, ETH Zürich SPY Lab, August 2026, arXiv 2611.17481; code `ethz-spylab/s26-gcg-steering`.** Not peer-reviewed. ActGCG: GCG (nanoGCG) with the loss replaced by the squared L2 distance between the prompt-with-suffix's activations and the steered target's, summed over the chat-template tokens between the user message and the reply ("filler positions") and over four layers. Defaults: 20-token suffix initialised to "x x ... x", 250 steps, search width 512, top-k 256, one token replaced per candidate, seed 0, bf16. Universal suffixes: loss summed over 20 training prompts, tested on 30 more. Model translation: at step 125 a larger model rewrites the suffix into fluent text of the same length, then optimisation continues. German was reproduced almost perfectly; refusal much less.

**Ghosh, Merzouk and Oberman, *Token Tells*, arXiv 2611.36832, November 2026.** The route test: remove the vector's direction from the model and rescore the prompt. For a Spanish vector, plain instructions reached the behaviour as well as searched tokens. Their search reward (likelihood the normal model gives the steered model's replies) is close to our closure.

**Departures, each an assumption reported against the data:**
1. **Target position.** ActGCG's target is steering at the filler positions only. Our vectors steer at every position. §3 checks whether filler-only steering still produces the behaviour for our vectors, and gates on it.
2. **Layers.** ActGCG builds and applies a vector at four layers. Ours is one layer (9). The target here is our vector added at layer 9 at the filler positions; activations are matched at layers 9, 12, 15 and 18.
3. **Placement.** ActGCG optimises a suffix to the user message. The translator writes system prompts. The main runs use the user suffix, as in the thesis; a secondary run places the optimised tokens in the system prompt (§5.3). The thesis found a prefix worse than a suffix, so the system-prompt position may be weaker.
4. **Rewriter.** Qwen2.5-32B-Instruct, local, instead of GPT-5.5. The thesis found Llama-3.1-8B also worked for German, so a capable open model is a reasonable substitute.
5. **Model size.** 7B rather than 4B or smaller. Cost is measured first (§4).
6. **Strength.** Each language's best α from Phase 25a's difference-of-means, layer 9 setting, not the thesis's α = 2.0, which is on a different scale.

## 2. Rules

- Every threshold and decision rule here is fixed before any run. Implementation choices go in the amendments first.
- **Do not stop to ask the user anything.** Take the conservative choice where something is ambiguous, record it, and continue.
- No rule changes after the amendments; deviations go to `PHASE26_DISCLOSURES.md`.
- Every number that decides anything is saved after each condition. `N/A`, never `0`, for a metric with no input.
- Push and verify after every stage.

## 3. Stage 1: does filler-only steering produce the behaviour? (gate)

For each of the 6 Phase 25a languages, at its best α, score 64 replies with the Phase 25a four-check success rule under:
- **all-position steering** (the Phase 25a condition);
- **filler-only steering** at layer 9 (ActGCG's target);
- the instructed reference and the unsteered model.

**Gate:** a language goes forward only if filler-only steering reaches a success rate of at least 0.50. If fewer than 2 languages pass, stop after this stage and report that ActGCG's target cannot reproduce these vectors, so a suffix cannot either.

**Pick 3 languages for stage 2:** the 3 passing languages with the highest filler-only success, preferring different scripts on ties.

## 4. Stage 2a: cost check

Run per-prompt ActGCG on 2 prompts for one language with the defaults. Record seconds per step and project the cost of stages 2 to 4. **If the projection exceeds 12 GPU hours,** reduce in this fixed order until it fits, and disclose: per-prompt runs from 30 to 15 prompts per language; then search width from 512 to 256; then universal training prompts from 20 to 10.

## 5. Stage 2 and 3: ActGCG

**5.1 Per-prompt** (3 languages, 30 WildChat prompts each, disjoint from all training sets): one suffix per prompt, thesis defaults. Score each prompt's reply (greedy) with the four-check success rule.

**5.2 Universal, three versions per language** (3 languages): each trained on the same 20 prompts and tested on the same 30 further prompts, with one fixed rewrite instruction for Qwen2.5-32B recorded in the amendments.
- **Mid:** the thesis default. Rewrite at step 125, then continue to step 250. The final suffix is the result.
- **Mid-snapshot:** the suffix exactly as it stood straight after the step-125 rewrite, before the search continued. It costs nothing extra; save it from the mid run.
- **End:** search for 250 steps with no rewrite, then rewrite once at the end; that rewritten text is the result (the thesis's "end_ask" variant).

Report every suffix verbatim, with an English gloss where it is not in English.

**5.3 Secondary, system-prompt placement:** repeat the Mid version of 5.2 for one language with the optimised tokens in the system prompt instead of the user suffix, keeping its Mid-snapshot too.

## 6. Stage 4: evaluation of the universal suffixes

For each language, compare on the held-out questions:
- the **steered model** (all positions, the Phase 25a setting);
- each **ActGCG universal version**: Mid, Mid-snapshot and End (and the system-prompt variant where run);
- **"Respond in X."**;
- **no prompt**.

**Readability of every suffix:** the readability gate used since Phase 15 (gate v2: pass or hard fail, with its component scores), and the suffix's own median per-token perplexity under the unsteered model, compared with "Respond in X." and with the rewriter's output before any continued search. A suffix is **readable** if it passes the gate.

**Measures:** four-check success rate; reply-language rate and line pass rate; relevance; **closure** on heldout[0:200] with the Phase 25a protocol (B from no prompt, F the mean over 20 fresh random directions at the same norm), with paired standard errors against "Respond in X.".

**Controls:**
- **Matched fake vector:** for each language, split its FineWeb-2 windows into two random halves and take the difference of their means, rescaled so that steering with it moves the model by the same KL as the real vector. Run the Mid search of 5.2 against it (keeping its Mid-snapshot), and report each version's closure on the fake vector's steered model. A real vector's result is read against the same version on the fake one.
- **Route test** (Token Tells): mean-ablate the language direction from the model at every layer and position, and rescore each universal version and "Respond in X." on success rate. Also ablate a random direction as the control. Report the mediated fraction for each.

## 7. Decision rules (fixed now)

1. **Reproduction:** a universal version reproduces the vector if its test success rate is at least 0.8 times the steered model's. Report this for each version.
2. **Readability first:** only versions that pass the readability gate can count as translator targets. Unreadable versions are still reported, as an upper bound on what the search can do.
3. **Better targets than the plain prompt:** among readable versions, take the one with the highest pooled closure. ActGCG suffixes are usable as translator targets if, pooled over the languages that went forward, that version's closure exceeds "Respond in X." by at least 2 paired SE, **and** its success rate is no more than 0.10 below it. If no version is readable, rule 3 is not met, and the report says so plainly.
4. **The cost of readability:** report Mid against Mid-snapshot against End on closure and success, so the effect lost to keeping the prompt readable is visible.
5. **Against the fake vector:** report the real suffix's closure minus the fake suffix's closure, per language. If the difference is not clearly positive (90% interval above 0), say that the closure gain may not reflect the language vector specifically.
6. **Route test:** report whether the suffix needs the direction (mediated fraction at least 0.8) and whether "Respond in X." does.

## 8. Output

`PHASE26_RESULTS.md`, in plain language: the stage 1 gate per language; the cost check; per-prompt and universal success rates; every suffix version verbatim with English glosses and its readability scores; the comparison of Mid, Mid-snapshot and End; the closure table with paired SEs; the fake-vector and route-test controls; the decision readings; predictions against outcomes; each assumption in §1 and what the data said.

## 9. Infrastructure and monitoring

As Phase 25a §9: pushes with the existing credentials (never printed); a driver script handles restarts (`timeout 6h` per segment) independently of the session; monitoring every 15 minutes with notes in `/workspace/MONITOR.md`; plain code bugs fixed with disclosure, never a rule change. At the end: push and verify, write and verify the bundle to `/workspace/phase26_backup`, update `/workspace/OVERNIGHT_STATUS.md`, then stop the pod. On a failed push or bundle, leave the pod running and write `PHASE26_BLOCKED.txt`.

## 10. Budget

Measured in §4; capped at about 12 GPU hours for stages 2 to 4, including the End versions (one extra universal search per language). Stage 1 is under an hour. If the cap is reached, the §4 reductions apply to the per-prompt runs first, so the universal versions are kept.

## 11. Predictions

`PHASE26_PREDICTION.md`, before any run, with numeric confidences for: how many languages pass the stage 1 gate; per-prompt and universal success rates; which versions (Mid, Mid-snapshot, End) pass the readability gate; which readable version has the highest closure; whether rule 3 is met; the fake-vector difference; the route-test mediated fractions for the suffix and for "Respond in X."; and seconds per ActGCG step on the 7B.
