# Phase 27a: how much closure is achievable at all? (noise-ceiling check)

Status: specification. Nothing runs until `PHASE27A_SPEC.md`, `PHASE27A_AMENDMENTS.md` and `PHASE27A_PREDICTION.md` are pushed and verified. Branch `phase27a` from the current `phase26` head.

## 0. Question

Phases 25a and 26 found that the best prompts (plain instructions, ideally in the target language) reproduce a language vector's behaviour about as often as the vector does (success 71 to 94% against 84 to 94%), yet reach only 28 to 55% closure. We cannot read that number without knowing **how much closure any intervention can reach**, even one carrying the same behaviour. This phase measures that ceiling, so closure becomes interpretable before the translator is trained.

## 1. Approved untested adaptations

These are not taken from a paper. Each was approved by the user before this spec was finalised, and each is reported against what the data shows.

1. **Half-data vectors as "the same behaviour."** For each language, the two difference-of-means vectors built from disjoint halves of its FineWeb-2 windows (cosine 0.98 to 0.997 in Phase 25a). Risk: they share their construction, so the ceiling may be optimistic.
2. **A different construction of the same language,** as a second, more realistic ceiling: the Phase 25a trained vector (method M, seed 0) and the secondary difference-of-means variant (D2, language mean minus the mean of all pilot languages and English), both at layer 9. Risk: they may differ in real behaviour, so this ceiling may be pessimistic. Their behaviour is reported alongside so this can be judged.
3. **The same vector at ±10% strength,** as an almost identical intervention. Risk: low; some languages sit at the edge of their usable strength window.
4. **Another intervention used as the "prompt" in the closure formula,** with the usual baseline and random floor. The reading changes from "how close can a prompt get" to "how close can any intervention get."
5. **Pass bars set from a separate set of instructed replies** (never the replies being scored), with the bar from natural FineWeb-2 text reported alongside for perplexity, and relevance also compared with the unsteered model's.

## 2. Rules

- Every threshold and reading here is fixed before any run. Implementation choices go in the amendments first.
- **Do not stop to ask the user anything.** Where something is ambiguous, take the conservative choice, record it, and continue.
- No rule changes after the amendments; deviations go to `PHASE27A_DISCLOSURES.md`.
- Every number that decides or reports anything is saved after each condition. `N/A`, never `0`, for a metric with no input.
- Push and verify after every stage.

## 3. Setup

- Qwen2.5-7B-Instruct, the Phase 25a revision. Layer 9.
- **Languages:** the 6 Phase 25a pilot languages: French, Russian, Japanese, Hindi, Turkish, Chinese.
- **Target:** each language's Phase 25a difference-of-means vector (method D, layer 9) at its best α, steering at every position. This is the distribution every condition is compared with.
- **Closure protocol:** as Phase 26: heldout[0:200], SEED_P = 101, 128 tokens; B = no prompt; F = the mean over 20 fresh random directions at the target's norm; paired standard errors on the same 200 questions. Report raw KL in nats next to every closure.

## 4. Conditions, per language

| Group | Conditions |
|---|---|
| **Ceilings (interventions)** | half-data vector A; half-data vector B; the target at 0.9× and 1.1× strength; the trained vector M (seed 0, layer 9, its own Phase 25a best α); D2 (layer 9, at the target's α) |
| **Prompts** | `Respond in <Language>.`; the in-language one-liner (Phase 26's for French, Chinese and Russian; for Japanese, Hindi and Turkish, written by Qwen2.5-14B with the identical Phase 26 instruction) |
| **References** | no prompt; one random direction at the target's norm |

Each half-data vector and D2 is scaled to the target's norm before steering.

## 5. Stage 0: sanity checks (can stop the run)

Before anything else, for every language:
1. **The target scored against itself** must give closure 100 (within 0.5 points). This checks the closure code with interventions as conditions.
2. **One random direction** scored as a condition must give closure at most 10.
3. **`Respond in <Language>.`** for French, Chinese and Russian must reproduce its Phase 26 closure within 2 paired standard errors.

**If any check fails, stop.** Report which, with the numbers, and run nothing else.

## 6. Measures, per condition

1. **Closure and raw KL,** with paired standard errors against the in-language one-liner.
2. **Behaviour,** on 200 sampled replies (seed 101): the four-check success rate, language rate, line pass rate, relevance.
3. **Pass bars (adaptation 5):**
   - **main:** per language, from instructed replies (`Respond in <Language>.`) to a **separate** set of 64 questions, disjoint from heldout[0:200]: perplexity under the per-language KenLM model at most the mean plus 2 standard deviations, relevance at least the mean minus 2 standard deviations;
   - **also reported:** success with the perplexity bar set from held-out FineWeb-2 passages in that language (same rule), and each condition's mean relevance next to the unsteered model's.

## 7. Reading checks (automatic; no manual labelling)

1. **Blind reading:** for each language, 8 replies from each of: the target, half-data vector A, M, the in-language one-liner and `Respond in <Language>.`, shuffled with condition labels hidden (seed fixed in the amendments). For each reply, Claude Code records: in the target language (yes/no), coherent (yes/no), addresses the question (yes/partly/no). Report agreement between this reading and the automatic checks, per condition.
2. **Disagreement flags:** flag any condition whose closure and success disagree. Specifically: closure above the in-language one-liner's but success more than 0.10 below it, or the reverse. Show 3 replies from each flagged condition, with English glosses.
3. **Outliers:** for each condition, the 2 highest and 2 lowest per-question KL replies, with English glosses.

## 8. Readings (fixed now)

For each language:

- **Ceiling:** the mean closure of the two half-data vectors (the optimistic ceiling); M's and D2's closure (the realistic ceilings); and the ±10% closures.
- **Prompt share of ceiling** = in-language one-liner's closure divided by the optimistic ceiling, and divided by each realistic ceiling.
  - **At least 0.80:** the prompt is near the ceiling; the remaining closure gap is mostly not prompt-specific.
  - **0.50 to 0.80:** partial.
  - **Below 0.50:** a large gap that is specific to prompts.
- **Behaviour parity:** in-language success minus the target's success.

Report pooled over the 6 languages, and per language.

## 9. Pre-mortem (written before the run)

| Stage | Most likely outcome | Most likely failure | Can we tell the failure from a real result? |
|---|---|---|---|
| Sanity | Passes | Closure code mishandles interventions as conditions | Yes: check 1 fails directly |
| Half-data ceiling | Close to 100 | Uninformative, because the vectors are nearly identical | Partly: that is why the realistic ceilings and ±10% are included to bracket it |
| Realistic ceilings | Well below 100 | M or D2 differs in real behaviour, making the ceiling too pessimistic | Yes: their success and blind reading are reported next to their closure |
| ±10% | Between the two | Chinese and French sit at the low edge of their strength window, so 0.9× may lose the behaviour | Yes: success at 0.9× shows it |
| Bars | Main bar behaves sensibly | The natural-text bar rejects normal chat replies (web text differs from replies) | Yes: it is secondary, and the two bars are reported side by side |
| Reading | Agrees with the metrics | Claude Code's reading is not human judgement | Partly: reported as a consistency check, not ground truth |

## 10. Output

`PHASE27A_RESULTS.md`, in plain language: the sanity checks; a per-language table of every condition with closure, raw KL, paired SE, success and its components (main and secondary bars), relevance against the unsteered model; the readings in §8; the reading checks with flags and examples; predictions against outcomes; each adaptation in §1 and what the data said.

## 11. Infrastructure and monitoring

Pushes with the existing credentials, never printed. A driver script handles restarts (`timeout 6h` per segment) independently of the session. Monitoring every 15 minutes, with notes in `/workspace/MONITOR.md`; plain code bugs fixed with a disclosure, never a rule change. At the end: push and verify, write and verify the bundle to `/workspace/phase27a_backup`, update `/workspace/OVERNIGHT_STATUS.md`, then stop the pod. On a failed push or bundle, leave the pod running and write `PHASE27A_BLOCKED.txt`.

## 12. Budget

About 1 to 1.5 GPU hours (closure scoring for about 11 conditions per language, and behaviour sampling); capped at 2 hours. If the projection after the first language exceeds the cap, drop the D2 condition first, then the ±10% conditions, and disclose it.

## 13. Predictions

`PHASE27A_PREDICTION.md`, before any run, with numeric confidences for: the sanity checks passing; the optimistic ceiling (pooled); the realistic ceilings (pooled); the prompt share of each ceiling (pooled), and which band it falls in; behaviour parity; and how often the blind reading disagrees with the automatic checks.
