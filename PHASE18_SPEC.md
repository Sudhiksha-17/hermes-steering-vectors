# Phase 18 — Seed the search instead of widening it

Status: not started. Follows Phase 16's C2 result.

## What Phase 16 established

| arm | naming | note |
|---|---|---|
| G = 8 (base), 3 seeds | 0 of 3 | |
| G = 24 (C3), 3 seeds | **1 of 3** | seed 0 only; level with the hand-built ceiling |
| G = 24 + opening-diversity penalty (C2), 3 seeds | 0 of 3 | and closure fell below G = 8 at α0.3 |

**C2 is the informative failure.** The penalty did its mechanical job: opening
mode over steps 150–199 was 0.57 / 0.57 / 0.35 against C3's ~0.98, so collapse
never completed. Diversity was maintained and naming still did not appear.

That separates two things:

- the naming opening is not being **killed** by collapse;
- it has to **win** a contest it usually loses, and keeping it alive does not
  make it competitive.

C2 also measured the cost of trying: keeping many openings alive meant none got
polished, and polish is where G = 24's closure gain came from.

## The question this phase asks

Generic exploration pressure has been tried twice and failed twice. But two
facts say the naming route is reachable:

- the **ablation** showed naming is KL-optimal when combined with the disclaimer
  content (+3.0 ± 1.4 at α0.2, +5.9 ± 1.8 at α0.3);
- **C3 seed 0 found it unaided** and landed level with the hand-built ceiling.

So the problem may be *where the search starts*, not how wide it is.

**Does seeding the policy toward the naming opening let GRPO polish it rather
than discover it?**

This is not another exploration arm. It changes the initialisation, leaving the
objective, the group size and the reward untouched.

## W. The warm-start arm (Japanese first)

**Initialise from a short supervised fine-tune on naming prompts, then run GRPO
exactly as C3 does.**

- **SFT data.** A small set of system prompts that name the output language, in
  the style the task produces. Generate them from the subject model under an
  explicit instruction, or hand-write them; either way **state how they were
  produced and commit the exact set before training**.
  - **Do not include the hand-built `D_ja + N_en` prompt or C3 seed 0's emitted
    prompt.** Those are the targets being tested against. Seeding with them
    would make the result circular, and the writeup would have to say so.
  - Keep the set small (tens, not hundreds) and short. The point is to move the
    opening distribution, not to teach the task.
- **SFT length.** Few steps, stopped by a pre-specified criterion on the sampled
  naming rate at initialisation, not by closure. Record the rate before and
  after.
- **Then GRPO**, identical to C3: G = 24, fixed α0.2, gate v1, 200 steps.
- **Three seeds from the start.** Seed 0 alone has misled this project twice.

### The confound that has to be controlled

A warm start that names the language will produce prompts that name the
language. That is not the finding.

**The finding is whether GRPO keeps and polishes it.** So report:

1. the **naming rate at step 0** (after SFT, before any GRPO), and
2. the **naming rate at step 200**, and
3. **closure at step 200** against C3's seeds, the hand-built target (58.0 /
   76.6), arm A (56.1 / 73.8) and the search (51.5 / 65.1).

**The four outcomes, fixed before the run:**

| naming at step 0 | naming at step 200 | closure | reading |
|---|---|---|---|
| high | high | ≥ C3 mean | **the fix**: the search needed a starting point, not more width |
| high | **falls to ~0** | any | **strong negative**: GRPO actively removes naming even when handed it. The disclaimer route wins on the objective as optimised, not merely as explored |
| high | high | **below C3 mean** | naming survives but costs closure. Report the trade, as C2's rule did |
| low | — | — | the SFT did not move the opening distribution; fix the SFT, not the conclusion |

**Row 2 is the most interesting outcome and should be stated as such in
advance.** If GRPO is handed the naming opening and discards it, that is a
sharper result than any of the exploration arms produced, and it contradicts the
ablation in a way worth understanding.

## L. Italian and Spanish

Everything above is Japanese. Phase 13 showed the in-style failure on Italian and
Spanish too (T wrote prompts *in* those languages, naming neither, losing to the
search by 13.2 and 4.7 at clean cells), so the question generalises.

**Run the best Japanese configuration on Italian and Spanish**, per-direction,
whichever of C3 or W wins on Japanese.

Cells, from the Phase 11 steering run:

| vector | cell | target purity | coherence |
|---|---|---|---|
| Italian | L12 α0.3 | 92% | 0.49 |
| Spanish | L12 α0.3 | 97% | 0.699 |

Both PASS, neither PASS+coh, as with every language in this project. Flag it
rather than treating it as disqualifying.

**Three seeds each**, for the same reason as above. Compare against each
vector's own fresh rung-4 search at the same cell, and against the Phase 13
numbers (Italian −13.2, Spanish −4.7 against their searches).

**This is what turns a Japanese result into a claim.** One language and one
lucky seed is an anecdote; three languages with seed counts is a finding.

## Order

1. **W on Japanese, three seeds.** Decides whether the warm start works at all.
2. **L on Italian and Spanish**, three seeds each, with whichever configuration
   won step 1.

If W fails on Japanese, run L with C3's configuration instead and report the
naming rate per seed per language. Nine runs is a real seed count across three
languages, and that is reportable whatever the naming rate turns out to be.

## Pre-register

`PHASE18_PREDICTION.md`, pushed before the first run, with the SFT set committed
alongside it. Fix:

1. Primary outcome per run: naming of the step-200 greedy prompt, by reading.
2. The four-row decision table above, including which row counts as success.
3. A closure rule, as C2 had. C2's midpoint rule worked: it was calibrated so
   C3's own numbers passed and G = 8's failed. Build the equivalent here.
4. The naming rate at step 0 after SFT, with a minimum below which the SFT is
   judged not to have worked (row 4).
5. A per-arm prediction with a confidence.

## What this does not change

Whatever Phase 18 returns, these stand and belong in the writeup:

- a 3B LoRA beat a 14B model's 48-candidate search by **+8.7 ± 2.3** on a
  held-out vector (z 3.8, Bonferroni-surviving, pre-specified checkpoint);
- the ablation: the KL objective **does** reward naming on top of the
  disclaimer, so the objective was never the obstacle;
- the mechanism: the collapse is over **openings**, by step ~50, and GRPO
  credits the whole sequence, so a good token attached to a losing opening dies
  with it;
- generic exploration pressure does not fix it, shown two ways (larger G: 1 of
  3; diversity penalty: 0 of 3, with a closure cost).

## Infrastructure

Unchanged, and all of these have bitten before: the `copytree` permission error
on `/workspace` (use the plain-walk copy), zero-byte model snapshots (relink
before every run, now four occurrences), bootstrap installing an outdated Claude
Code, and the git push preflight. Commit every checkpoint as written. Use
`HF_HUB_OFFLINE=1`.

**Revoke the chat-pasted token.** It is still world-readable at
`/workspace/.git-credentials`, which the volume will not chmod.
