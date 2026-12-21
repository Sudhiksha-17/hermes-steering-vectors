# After the Phase 25a pilot: two independent jobs

Status: specification. Run **after** the Phase 25a pilot finishes, in the order below, regardless of the pilot's outcome. **Do not start the full language sweep.** Each job is pre-registered on its own branch before any computation.

**Override of the pilot spec:** do **not** stop the pod at the end of the Phase 25a pilot. Stop it only after both jobs here have finished, pushed and verified (§4).

## 0. Shared rules

- Each job: push its spec section (copied verbatim from this file), an amendments file with every implementation choice, and a predictions file with numeric confidences, and verify all three on the remote before any computation.
- **Do not stop to ask the user anything.** Where something is ambiguous, take the conservative choice, record it in the amendments, and continue.
- No rule or threshold changes after the amendments. Deviations go to a disclosures file.
- Every number that decides or reports anything is saved after each condition. A metric with no input is `N/A`, never `0`. A condition with too few usable samples is skipped and reported, never crashes the run.
- Push and verify after every stage.
- The credentials in `/workspace/.git-credentials` are never printed.

---

# Job 2: The distillation pilot (report-only)

Branch `distill-pilot` from the Phase 25a head. Files: `DISTILL_PILOT_SPEC.md`, `..._AMENDMENTS.md`, `..._PREDICTION.md`, `..._DISCLOSURES.md`, results in `DISTILL_PILOT.md`.

## 2.1 Question

Can a system prompt's effect be captured by a single layer-20 steering vector on Qwen2.5-7B-Instruct, faithfully and stably? This decides whether prompt-derived vectors can later serve as training data for the translator. **This job is report-only: no pass/fail rule decides anything.** Setting any bar is the user's decision afterwards.

## 2.2 What the literature says (cite all four in the results)

- **Heyman and Vandeputte, *Steer Like the LLM: Activation Steering that Mimics Prompting*, ICML 2026.** Distilling a prompt's effect into activation interventions can match prompting, but fixed steering vectors are not faithful to how prompting works; position-specific coefficients matter. Their work targets single instructions, not full system prompts. *Prediction this implies: a single fixed vector will capture some prompts only partly.*
- ***Subliminal Learning Is Steering Vector Distillation*, NeurIPS 2026.** A system prompt is often well approximated by a steering vector built as the activation difference between the prompted and neutral model, but some system prompts are not. *Basis for method D below.*
- ***Subliminal Learning is Non-Semantic Distillation*, arXiv 2608.05734.** Training a steering vector on text from a prompted model fails. *Warning for any text-imitation approach; method T below matches full next-token distributions instead, which this paper did not test.*
- ***One-shot Optimized Steering Vectors Mediate Safety-relevant Behaviors in LLMs*, arXiv 2502.18862.** A steering vector can be optimised to match another intervention's next-token distributions by minimising KL. *Basis for method T's training technique, in a different setting.*

## 2.3 Assumptions and guesses, stated plainly

1. **Layer 20**, chosen to match Anthropic's activation verbalizer for this model, so the vectors are reusable later.
2. **Method T's objective** (KL to the prompted model's next-token distributions) is my design, adapted from 2502.18862; no paper tests it on system prompts.
3. **Hyperparameters** (steps, learning rate, batch size) are guesses, fixed in the amendments.
4. **32 training questions per prompt** is a guess at "enough."
5. **Behaviour checks for personas, tones and topics** use embeddings and a judge for reporting only; neither decides anything.

## 2.4 The prompts

**30 system prompts,** written in the amendments before any run: 6 each of **personas** (for example a pirate, a patient teacher), **tones** (for example formal, enthusiastic), **topics** (for example always relate answers to cooking), **formats** (for example answer in bullet points, answer in under 50 words) and **languages** (6 of the Phase 25a pilot languages, phrased as `Respond in <Language>.`). Each is one sentence, in English, benign, and describes a behaviour visible in ordinary replies.

**Controls:** an empty system prompt, and a meaningless one (for example `The number seven is a number.`). Both should yield vectors with near-zero effect.

## 2.5 Data

- **Training:** 32 WildChat questions from the training split. For each prompt, the prompted model's replies (temperature 1.0, 128 tokens).
- **Held-out:** 64 different WildChat questions from the held-out split, disjoint from training (check mechanically).

## 2.6 Two ways to build each vector

**Method T, trained:** a single vector added at layer 20 at all positions, trained so that the **unprompted** model, steered by it, matches the **prompted** model's next-token distributions (KL from prompted to steered) on the prompted model's own replies, teacher-forced. Two seeds per prompt, with different initialisation and question order. Record steps, final loss, learned norm and wall-clock time.

**Method D, prompt difference, no training:** the mean layer-20 activation over the tokens of the prompted model's replies with the system prompt in context, minus the mean over the same tokens with a neutral system prompt in context. Two versions from disjoint halves of the training questions. Steer at the difference's natural norm, and also at twice that norm; report both.

## 2.7 Measures, on held-out questions

1. **Fidelity, both directions** (Phase 18 showed the two can disagree):
   - **prompted to steered:** on the prompted model's held-out replies, KL from prompted to steered, divided by KL from prompted to unsteered. Report as the **share of the prompt's effect recovered** (1 minus that ratio).
   - **steered to prompted:** sample from the steered model, and score under the prompted and unsteered models, analogous to closure.
2. **Behaviour:**
   - **languages:** reply-language rate under the steered model against the prompted model;
   - **formats:** simple automatic checks defined in the amendments (for example share of replies that are bullet lists, median word count);
   - **all prompts:** the mean bge-m3 cosine between each steered reply and the prompted reply to the same question, against the same for unsteered replies; and relevance (question to reply);
   - **personas, tones and topics:** a judge (Qwen2.5-32B-Instruct) rating whether each reply shows the behaviour, z-scored, reported only.
3. **Coherence:** the Phase 19 rep3 check, and the median per-token NLL under the unsteered model against that of the prompted replies, reported only.
4. **Stability:** cosine between the two versions of each method; and the cosine between methods T and D for the same prompt.
5. **Speed:** seconds per vector for each method.
6. **Random baseline:** for each prompt, a random direction at method T's learned norm, scored on fidelity, to show what "no signal" looks like.

## 2.8 Output

`DISTILL_PILOT.md`, in plain language:
- the distribution across the 30 prompts of every measure, for both methods, per category;
- which kinds of prompt distil well and which badly, with 2 example prompts of each and sample replies (steered and prompted) for them;
- stability within and between methods;
- the controls and the random baseline;
- speed, and the projected cost of building 5,000 vectors with each method;
- predictions against outcomes; each assumption from §2.3 and what the data said about it;
- how the results compare with what each of the four papers in §2.2 predicts.

No recommendation beyond describing the results; the decision is the user's.

**Budget:** about 2 to 3 GPU hours. Method T's training time on the 7B is the least certain figure.

---

## 3. Monitoring, throughout both jobs

Every 15 minutes: check the log, the status, the GPU, and that exactly one run is active; keep notes in `/workspace/MONITOR.md`. If the same error happens twice, stop, diagnose, and fix only plain code bugs, with a disclosure; never change a rule. If nothing progresses for 45 minutes, investigate. A driver script handles restarts (`timeout 6h` per segment) independently of the Claude Code session.

## 4. Finish, after both jobs

1. Push and verify every branch touched (`phase25a`, `phase18-control`, `distill-pilot`).
2. Write the incremental bundle to `/workspace/phase25_backup` and run `git bundle verify`.
3. Update `/workspace/OVERNIGHT_STATUS.md` with every stage, its time and every branch's remote hash.
4. **Only if pushes and the bundle both succeed,** stop the pod with `runpodctl stop pod $RUNPOD_POD_ID`. Otherwise leave it running and write `PHASE25_BLOCKED.txt` to the repo and `/workspace`.
