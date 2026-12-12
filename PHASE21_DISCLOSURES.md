# Phase 21 disclosures

## Before the predictions (2026-12-12)

- **Push token: the spec's blocker was waived by the user.** The spec header and §9 require a fine-grained token
  scoped to this repo before Phase 21 starts. The pod still has the broad classic (`ghp_`) token in
  `/workspace/.git-credentials`, which is world-readable because the volume rejects chmod. On 2026-12-12 the user
  wrote: "let go of the fine grained, use the classic". All Phase 21 pushes use the classic token. This is
  against spec §9 and against the Phase 20 note ("swap it for a repo-scoped fine-grained token before the next
  phase"). `RUNPOD_API_KEY` has also not been rotated. Both remain open security items, and the token value has not
  been printed or committed.
- **Seen before the predictions, from the vector files only, with no model call.**
  - Each `vectors/<lang>_p19_L12.pt` has `alpha = None`, and the raw norms differ by language. This finding led to
    amendment 1.
  - The `residual_norm` at L12 is 59.323, and the unit vectors are 2048-dimensional.
  - The held-out nearest-neighbour cosines: German → Italian 0.739, Russian 0.732, French 0.717. Korean → Japanese
    0.908.
- **Seen before the predictions, from existing records.**
  - The Phase 11 Korean cell at L12 α0.3 had coherence 0.234. Its record is
    `runs/phase11_steer_20261204/phase3b_cell_korean.json`.
  - The only rung-4 records are japanese L18 (P14J), it/es L12 α0.3, german L18 α0.2, and french L18. There is none
    for Korean.
- **The spec contradicts itself on B's seeds.** §1 says seeds 1 and 2 are for A only; §5's rule pools over 3 seeds.
  Amendment 9 follows §5.
- **Spec wording.** The Phase 11 figure of 65–79% is a range across layers, from a post-hoc analysis. See
  amendment 11.
- **No smoke tests, model runs, target generation or training have happened.**
