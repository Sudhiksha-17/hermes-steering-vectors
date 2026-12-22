# Phase 29 disclosures: changes and findings after the amendments were pushed

- 2026-12-22 01:15 UTC: infrastructure (no rule or data change). In the smoke test (G23), the questions stage could
  not read the cached WildChat shard: the snapshot entry `datasets--allenai--WildChat-1M/snapshots/f12f35c…/data/
  train-00000-of-00014.parquet` on the `/workspace` FUSE mount had become a symbolic link with an empty target. The
  blob it points to was intact: its SHA-256 equals its content-addressed name
  (`26f20268b34238aa38fe898eed618232c1f6be52371ea398e1bbd983f15c1882`, 230,174,129 bytes). The link was replaced by a
  plain copy of that blob, so the content is byte-identical to the file Phase 28 read. The `questions` stage still
  asserts that the rebuilt pool reproduces the cached split.
- 2026-12-22 01:45 UTC: code fixes found by the smoke test (G23), made before launch. No rule changes.
  1. **Portuguese M check.** G4 compares each retrained M vector with Phase 24's stored vector of the same recipe.
     Phase 24 trained none for Portuguese, which was a held-out language there (`HELD_EASY`), so its check is recorded
     as `N/A` ("no stored Phase 24 vector") instead of crashing. The Portuguese M vector is still trained exactly as
     G4 says.
  2. **Restart robustness.** `mtrain` and `fmtvec` now skip a language or format only if its vector file exists, not
     merely if it is recorded in their JSON.
  3. **Smoke only.** The smoke test had truncated the window sums to 12 windows, which made the French code check
     meaningless. The truncation was removed, so the smoke test runs the real check: French rebuilt with the same code
     has cosine 1.00000 with its stored Phase 25a vector.
  4. **Report wording.** One sentence explains that `N/A` in the "hard to distinguish" column means ΔM is unavailable,
     so the prompt is not labelled (G19).
- 2026-12-22 01:45 UTC: environment check (G0), from the smoke test's Phase 28 recompute (G17). Recomputing Phase 28's
  comparisons from its saved replies and embeddings (SHA-256 verified) reproduces its reported AUCs exactly for bge-m3
  and character n-grams (largest difference 0.0). The frozen balanced combined representation moves Phase 28's
  combined AUCs by up to 0.022, as G8 anticipates. The smoke numbers are not results.
- 2026-12-22 02:44 UTC: domains failing their Stage 3 gates and excluded from Stage 4 (spec §8): ['bullets', 'numbered', 'certainly', 'under50']
- 2026-12-22 04:39 UTC: replication recompute (G17): largest |recomputed − reported| Phase 28 AUC per representation: emb 0.000000, char 0.000000, comb 0.022172 (the combined representation differs by construction: Phase 29 balances its blocks, G8)
