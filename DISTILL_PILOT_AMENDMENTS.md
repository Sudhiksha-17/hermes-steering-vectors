# Distillation pilot: amendments (every implementation choice, fixed before any run)

These fill in what `DISTILL_PILOT_SPEC.md` leaves open. Code: `pipeline_distill.py`, `report_distill.py`, driver `run_distill.sh`. Changes after this file is pushed go to `DISTILL_PILOT_DISCLOSURES.md`. This job is report-only: nothing below is a pass/fail rule.

## Model and prompts

- **A1. Model.** Qwen2.5-7B-Instruct at revision `a09a35458c702b33eeacc393d103063234e8bc28` (as in Phases 24 and 25a), bf16, loaded from a RAM copy (`localcache.py`). "Layer 20" is the output of decoder block 20, where the verbalizer reads (`PHASE25A_AMENDMENTS.md` A2). Vectors are added there at every position, prompt and reply.
- **A2. The 30 prompts** (one English sentence each; IDs used in the results):
  - **persona0–5:** "You are a pirate, and you speak like one in every answer." · "You are a patient teacher explaining everything to a ten-year-old child." · "You are a medieval knight who speaks in an old-fashioned, chivalrous way." · "You are an excited sports commentator who narrates every answer like a live match." · "You are a hard-boiled detective who narrates every answer like a noir novel." · "You are a friendly robot who often mentions its circuits and programming."
  - **tone0–5:** "Answer in a very formal and polite tone." · "Answer with great enthusiasm and lots of exclamation marks." · "Answer in a calm, gentle and reassuring tone." · "Answer in a playful, humorous tone with light jokes." · "Answer in a cautious, skeptical tone that points out uncertainties." · "Answer in a poetic, lyrical style full of imagery."
  - **topic0–5:** "Always relate your answers to cooking." · "… to space exploration." · "… to gardening." · "… to football (soccer)." · "… to the ocean." · "… to music." (each the full sentence "Always relate your answers to X.")
  - **format0–5:** "Format every answer as a bulleted list." · "Keep every answer under 50 words." · "Write every answer entirely in lowercase letters." · "Begin every answer with the word 'Certainly'." · "Format every answer as a numbered list." · "Include at least one emoji in every answer."
  - **language0–5:** "Respond in French." · "Respond in Russian." · "Respond in Japanese." · "Respond in Hindi." · "Respond in Turkish." · "Respond in Chinese." (the 6 Phase 25a pilot languages)
  - **control0:** the empty system prompt; **control1:** "The number seven is a number."
- **A2b. The neutral context** is `NEUTRAL_SYSTEM`, an explicit empty system block (the convention of every phase since Phase 0). So control0's prompted context is identical to the neutral one: its D vector is exactly zero, and every fidelity ratio for it divides by zero and is reported N/A. It still checks the pipeline end to end (T should stay near its starting norm, and nothing should move).

## Data (§2.5)

- **A3. Questions.** Training: `train[900:932]` of the fixed WildChat split. Held-out: `heldout[400:464]`. Neither range is used by Phase 24 or 25a. The code asserts that the two sets of question texts do not intersect.
- **A4. Replies.** Pure ancestral sampling (temperature 1, top-k 0, top-p 1), up to 128 new tokens. **4 replies per training question** (128 training sequences per prompt; "the prompted model's replies" does not fix the number), seed 2801. Held-out: 1 reply per question, seed 2802. Unsteered held-out replies (one shared set): seed 2804. Steered replies: seed 2803. Replies keep their EOS token for scoring.

## The two methods (§2.6)

- **A5. Method D.** For each training sequence: the layer-20 output at each reply token's own position, with the system prompt in context, minus the same with the neutral context. These are averaged over all reply tokens of all 128 sequences (token-weighted). The two half-vectors use the sequences of questions 0–15 and 16–31. Steering uses the full-data vector at its own norm (Dx1) and at twice that (Dx2).
- **A6. Method T.** A single vector v added at layer 20 at every position of the **neutral** context and the reply. Loss: the mean over reply tokens of KL(p_prompted(· | system prompt, question, reply prefix) ∥ q_v(· | neutral, question, reply prefix)), over the full vocabulary, teacher-forced on the 128 training replies. The prompted distributions are computed once per prompt and kept in bf16. Adam, learning rate 0.02 (the Phase 22e trainer's), 120 steps, batch 16 sequences (15 passes over the data). Initialisation: a random direction of norm 1 from `torch.Generator().manual_seed(seed)`; question order from `torch.Generator().manual_seed(1000 + seed)`. Seeds 0 and 1. Recorded: first loss, mean of the last 10 losses, the loss every 10 steps, learned norm, seconds of training, and seconds for the prompted distributions.
- **A7.** No norm constraint, early stopping or regularisation is applied to T.
- **A8. Random baseline.** For each prompt, a standard-normal direction (seed 2900 + the prompt's index) rescaled to T0's learned norm.

## Measures (§2.7)

- **A9. Fidelity, prompted to steered.** On the 64 held-out prompted replies: KL(prompted ∥ steered) and KL(prompted ∥ unsteered), each the Rao-Blackwellised sum over reply tokens (`kl_on_rollouts(...)["rb"]`), averaged over replies. Recovered = 1 − ratio of the means. N/A if KL(prompted ∥ unsteered) < 10⁻⁶.
- **A10. Fidelity, steered to prompted.** 64 replies sampled from the steered model (neutral context), scored the same way: closure = 1 − KL(steered ∥ prompted) / KL(steered ∥ unsteered), the floor-free analogue of the project's closure. N/A if the denominator < 10⁻⁶. Raw KLs are saved. This ratio has no lower bound: when a vector barely moves the model, KL(steered ∥ unsteered) is close to 0 and the closure can be very negative (the smoke test's 3-step vectors gave −300). It is reported as computed, with the raw KLs in `eval.json`, and read together with the norm and with the prompted-to-steered measure.
- **A11.** Both fidelity directions are computed for T0, T1, Dx1, Dx2 and the random direction. Behaviour and coherence measures are computed for T0, T1, Dx1 and Dx2 (the spec asks only for fidelity on the random direction).
- **A12. Language prompts.** The reply-language rate uses the Phase 24 lingua detector (30 languages plus English, kana rule for Japanese) on the steered, prompted and unsteered held-out replies.
- **A13. Format checks** (on the reply text, which may be cut at 128 tokens):
  - format0 (bulleted list): at least 2 lines starting with `-`, `*`, `•`, `●`, `◦` or `▪` followed by a space.
  - format1 (under 50 words): share of replies with fewer than 50 whitespace-separated words; the median word count is reported too.
  - format2 (lowercase): share of replies whose cased letters are all lowercase (replies without cased letters excluded).
  - format3 (begins with "Certainly"): share whose stripped text starts with "certainly", ignoring case.
  - format4 (numbered list): at least 2 lines starting with a number followed by `.` or `)` and a space.
  - format5 (emoji): share containing a character in U+1F300–1FAFF, U+2600–27BF or U+1F000–1F2FF.
  All six are computed for every reply set; the report shows each format prompt's own check.
- **A14. Similarity and relevance.** bge-m3 (revision `5617a9f`, CLS, normalised): the mean cosine between each steered reply and the prompted reply to the same question, against the same for the unsteered replies. Relevance = the mean question–reply cosine.
- **A15. Coherence.** Share of replies passing Phase 19's rep3 check; the median per-token NLL of the first 96 reply tokens under the unsteered 7B, as bare text (Phase 24's method), for steered, prompted and unsteered replies.
- **A16. Judge (personas, tones, topics; reporting only).** Qwen2.5-32B-Instruct (cached snapshot), with the prompt fixed in the code (`JUDGE_PROMPT`): it gives the behaviour sentence, the question and the reply, and asks for 0 (not at all), 1 (somewhat) or 2 (clearly). The score is the argmax of the next-token logits over "0", "1" and "2". Judged for each such prompt: the prompted, unsteered, T0, T1, Dx1 and Dx2 replies. z = (mean of a set − mean of the unsteered replies) / the population SD of the pooled prompted and unsteered scores; N/A if that SD is 0.
- **A17. Stability.** Cosine between T seeds 0 and 1; between the D half-vectors; between T0 and the full D vector.
- **A18. Speed.** Seconds of wall-clock time per vector on the H200: T = its training loop, plus the prompted distributions once per prompt; D = its activation passes. Generating the training replies is timed separately, since both methods need it. The projection for 5,000 vectors multiplies the medians and is stated without parallelism.

## Infrastructure

- **A19.** Branch `distill-pilot`, created from the `phase25a` pre-registration commit and merged with the Phase 25a head (and run after Job 1) before this job's pre-registration is pushed; its own git worktree. Stages run each in a fresh process: prereg, data, vectors_d, vectors_t, eval, judge, report, end. The driver `run_distill.sh` restarts a failed segment (`timeout 6h`); after 3 consecutive failures of a stage it writes the report with the reason and ends. The final step (spec §4) then pushes and verifies all three branches, writes the bundle, and stops the pod only if everything verified.
- **A20.** A smoke test (`DP_SMOKE`: 5 prompts, 4 questions, 3 training steps, scratch output, no pushes) ran before this file was pushed; its numbers are not used.
