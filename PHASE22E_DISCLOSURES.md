# Phase 22e disclosures

- **Off-limits families.** No persona or tone behaviour and no personality trait (Big Five) is used anywhere in this
  diagnostic: not in vectors, methods, layers, scales, reading or recommendations. One of those two families will be
  the held-out test family in the next Phase 22, and neither may influence method, layer or scale choices. The 22
  segment-1 persona results (pirate and others) are not used.
- **Seen before the predictions:** all of Phase 22d, listed in `PHASE22E_PREDICTION.md`.
- **The reader is the agent (Claude), not blind to the condition.**
- **Reading (stage 1).** All 93 measure passes were read, 5 samples each. 4 were rejected and the reading decided; all
  verdicts and notes are in `runs/phase22e_reading_s1.json`. Several confirmations are marked borderline in their
  notes (mostly 3 of 5 in the target language, or partial overlap between surprise and enthusiasm).
- **Post-hoc checks (after the stage-1 readings).** `phase22e_posthoc.py` computed cosines between methods, pre-screen
  AUCs within each method (the pre-registered AUC pools methods) and a specificity matrix for the working setting.
  None of these change a rule reading. They inform only the recommendation.
- **The report script was written after the stage-1 grid existed,** as disclosed in the predictions. It only formats.
- **Stage 2 was not run,** because stage 1 found a working setting. The 7B was not downloaded.
