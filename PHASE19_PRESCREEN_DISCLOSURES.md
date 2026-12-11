- **The grid was generated before any coherence instrument was settled.** All four attempts (A0, A1, B, C;
  `PHASE19_PRESCREEN_PREDICTION.md` section 3) were run on the Phase 4 anchors before the push, and none separates
  coherent from broken. Coherence is therefore unscored, and no cell is selected (spec Appendix B item 6). Any
  instrument adopted later must be fixed on the anchors alone. A0 and A1 first failed the original bar test, and
  were then re-scored under the separation rule.
- **Smoke tests before the push, outputs in the session scratchpad (not committed):**
  - S1 on Wjas0 with 8 samples (numbers in the prediction, section 0). The first S1 smoke crashed because it sampled
    through the PEFT wrapper. Fixed to sample through the base module, which carries the active adapter in place, as
    `phase3_eval` does.
  - S2 on Japanese L18 at alpha 0.2 and 0.3, 8 prompts.
- **Built before the push:**
  - the Phase 19 vectors (deterministic rebuild; Portuguese positives generated);
  - the calibration references: behavior-prompted and "Respond in English." replies on the anchor pool, seed 101.
  These shared the GPU with the running Phase 18 chain.
- **Control C** was added to S1 by me. It is reported only and is not in the decision rule (prediction, section 1).
- **The Portuguese ladder prompts and elicit prompt** were written by me, mirroring the Spanish and Italian ones.
- **S2 seeds:** every cell and reference is sampled with seed 0, so cells share the same random stream.
- **Fixed seeds not exercised:** the floor-direction seed 1 and proposer seed 2 are fixed in `phase19_common.py`,
  but S3 and S4 did not run.
- **Sandbox test of the chain before the push** (scratch clone, local bare remote, stub runpodctl, smoke-sized S1/S2).
  It found two bugs:
  - `/workspace/env.sh` exports `REPO`, which overwrote the chain's own variable. The preflight looked for the snapshot
    script in the main checkout and blocked. The chain now uses `HERE`.
  - The backup bundle held the whole 3.6 GB history. It is now incremental from the phase18 branch point.
