# Phase 27d disclosures

1. **Smoke test (E17), 2026-12-21 04:10 to 04:21 UTC, after the pre-registration push (46caea4) and before
   launch.** It ran every stage on substitute replies outside every evaluation set: French, Hindi and Japanese;
   Phase 27a half-data B and ×0.9; 2 α values on 8 questions; labels written by the code; output in scratch; no
   pushes. Every stage completed and no code was changed. The bias check was N/A there, because the substitute
   conditions are neither steered nor prompted. Its code was tested separately on 300 synthetic items (point +0.136,
   interval [0.047, 0.228], flagged), and that output was checked by hand. The smoke used a few minutes of GPU
   (judge, 7B, 14B), which this phase's GPU accounting does not count.
