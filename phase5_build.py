"""Phase 5 (scoped) vector set: the 6 Phase 2 vectors as saved, plus casual L22 a0.3 and concise L22 a0.35
(PHASE5_SPEC_v2.md; cells from PHASE5_PRECHECK.md). The L22 directions are the re-screen rebuilds
(vectors/<b>_rs_L22.pt, verified to 5 d.p. in the precheck). residual_norm(L22) is the calib train[0:64] median
already computed by phase6_screen.py (vectors/joy_L22.pt), the same definition train_T uses. Contrast texts copied from
vectors/<b>_L8.pt so the window stage can compute criterion B. No GPU."""
import torch

ADD = [("casual", 22, 0.3), ("concise", 22, 0.35)]
RN_SOURCE = "vectors/joy_L22.pt"

rn = torch.load(RN_SOURCE)["residual_norm"]
for name, L, a in ADD:
    d = torch.load(f"vectors/{name}_rs_L{L}.pt")
    src = torch.load(f"vectors/{name}_L8.pt")
    d.update(name=name, layer=L, alpha=a, residual_norm=rn, pos_responses=src["pos_responses"],
             neg_responses=src["neg_responses"], contrast_prompts=src["contrast_prompts"],
             config=dict(source="phase5_build.py", direction=f"{name}_rs_L{L}.pt", residual_norm_from=RN_SOURCE,
                         contrast_texts_from=f"{name}_L8.pt"))
    torch.save(d, f"vectors/{name}_L{L}.pt")
    print(name, L, a, round(rn, 2), round(float(d["unit"].norm()), 4))
