# Phase 22 disclosures

## Before the predictions (2026-12-16)

- **Spec problems found while writing the code, both decided by the user on 2026-12-16 (amendments 1 and 8).**
  - §6 applied gate v2, a system-prompt readability gate, to steered *replies*, which would have dropped every
    candidate. It is replaced by the Phase 19/20 rep3 measure.
  - §5 measured the kappa bar "on screening samples" inside a gate that runs "before any screening". Kappa is now
    computed on the pooled 384 screening samples.
- **Contradictions I resolved without asking (amendment 10).**
  - Rung 2 against the target filters: rung 2 is exempt.
  - §9 "16 targets with closures" against §8: §8 governs.
- **Seen before the predictions.** Phase 21b's results, and the language-vector cosines, which mean §7 will cut the
  language family to about 5. Both are listed in `PHASE22_PREDICTION.md`.
- **Downloaded before the predictions, not run.**
  - `Qwen/Qwen2.5-32B-Instruct` at `5ede1c97…`: 65.53 GB of safetensors, 62 GB on the volume.
  - `BAAI/bge-base-en-v1.5` at `a5beb1e3…`.
  - Both snapshots passed the zero-byte check.
- **Setup.** The pod was restored by hand from bundles on 2026-12-16. Part 0 of `/workspace/a.md` records the
  relinked snapshots and the reinstalled `/root/.pylib`.
