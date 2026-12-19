# Phase 25a disclosures: changes after the amendments were pushed

Each entry is a plain code fix. No rule, threshold or decision changed.

## D1. KenLM training moved off the FUSE mount (stage `kenlm`, 2026-12-19 16:50 UTC)

- **What happened:** the first `kenlm` stage crashed. `lmplz` segfaulted (exit 139) while building the Russian model. The smoke test had built Japanese without trouble, but there its temporary and output files were on the local disk, under the scratch directory. In the real run they were under `/workspace/phase25a_kenlm`, the geesefs FUSE mount (see A35b). The command also asked for `-S 20%` of memory, about 400 GB on this 2 TB machine.
- **Fix:** `lmplz` and `build_binary` now write their temporary and output files to the local disk (`/root/phase25a_kenlm_tmp/<lang>`), with sort memory capped at 8 GB (`-S 8G`). Only the finished `.arpa.bin` is copied to `/workspace/phase25a_kenlm`. Tested by hand on the Russian text the crashed run had written: `lmplz` finished in 43 seconds, peaking at about 2 GB.
- **Effect on results:** none. The same data, tokenizer, order and discounting are used. The `-S` memory setting changes only how `lmplz` sorts, not the model it builds.
