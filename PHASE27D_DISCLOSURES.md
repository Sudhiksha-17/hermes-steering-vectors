# Phase 27d disclosures

1. **Smoke test (E17), 2026-12-21 04:10 to 04:21 UTC, after the pre-registration push (46caea4) and before
   launch.** It ran every stage on substitute replies outside every evaluation set: French, Hindi and Japanese;
   Phase 27a half-data B and ×0.9; 2 α values on 8 questions; labels written by the code; output in scratch; no
   pushes. Every stage completed and no code was changed. The bias check was N/A there, because the substitute
   conditions are neither steered nor prompted. Its code was tested separately on 300 synthetic items (point +0.136,
   interval [0.047, 0.228], flagged), and that output was checked by hand. The smoke used a few minutes of GPU
   (judge, 7B, 14B), which this phase's GPU accounting does not count.
2. **The reading procedure as it ran (E4).** There were 18 fresh subagents: six for the development set, six for
   the test set and six for the stage 5 sheet. Each made exactly two tool calls: it read its own sheet and wrote its
   labels file. None opened any other file. The main session merged each set of six files with a small script that
   checks ids and values and changes no label. The test labels were committed and pushed (9bec24f) before the rules
   or the judge ran on any test reply.
3. **No code changes during the run.** The driver ran once from 04:21 to the end, without restarts. The frozen
   hashes were verified before every stage.
