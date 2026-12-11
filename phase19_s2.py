"""Phase 19 pre-screen S2: purity screen over 8 languages x 7 layers x 7 alphas = 392 cells (spec section 3).

Per cell: 100 held-out WildChat prompts (heldout[0:100]), steered by vectors/<lang>_p19_L<layer>.pt at alpha (unit *
alpha * residual_norm), ancestral sampling, seed 0, 128 new tokens. Saved per cell, instrument-agnostic (user
amendment 3): the full texts and every raw measure: purity (lingua, kana-conditioned), the language distribution,
OLMo-1B NLL, subject (Qwen) NLL, 3-gram repetition, longest common prefix, opening mode share. Two unsteered
references per language on the same prompts and seed: the elicit-prompted reference and the plain-language
reference ("Respond in <Language>.", the ladder's rung 2).

Coherence is scored only if data/phase19_coh_calib.json was accepted (an instrument separated the anchors). If not,
coh is left unscored, no cell is selected and data/phase19_cells.json is NOT written: the frozen table can never be
edited once pushed, so it is not written without the coherence step (amendment 3 fallback).
Outputs: runs/phase19_s2/<lang>.json (texts + raw), runs/phase19_s2_grid.json (no texts), data/phase19_cells.json.
"""
import json
import os
import sys
import time

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")

import phase19_common as C
from common import NEUTRAL_SYSTEM, OUT_DIR, chat_ids, load_model, sample, wildchat_prompts

TXT_DIR = f"{OUT_DIR}/phase19_s2"
GRID = f"{OUT_DIR}/phase19_s2_grid.json"
if os.environ.get("P19_SMOKE"):                    # smoke test: 1 language, 2 cells, 8 prompts, scratch output
    OUT_DIR = os.environ["P19_SMOKE"]
    TXT_DIR, GRID = f"{OUT_DIR}/phase19_s2", f"{OUT_DIR}/phase19_s2_grid.json"
    C.LANGS, C.LAYERS, C.ALPHAS, C.N_GRID, C.GEN_BATCH = ["japanese"], [18], [0.2, 0.3], 8, 8
    C.CELLS_FILE = f"{OUT_DIR}/phase19_cells.json"


def gen(model, tok, ctxs, vec=None, layer=None):
    ys = sample(model, tok, ctxs, C.MAX_NEW, vec=vec, layer=layer, seed=C.SEED_EVAL, batch_size=C.GEN_BATCH)
    return [tok.decode(y, skip_special_tokens=True) for y in ys]


def select(lang, cells):
    """Spec 3.4: purity >= 0.90, then coh >= 0.70, then highest purity; ties: higher coh, lower alpha, lower layer."""
    pure = [c for c in cells if c["purity"] >= C.PURITY_MIN]
    if not pure:
        return None, "FAIL: no cell with purity >= 0.90"
    ok = [c for c in pure if c["coh"] is not None and c["coh"] >= C.COH_MIN]
    if not ok:
        return None, "FAIL: no pure cell with coh >= 0.70"
    best = sorted(ok, key=lambda c: (-c["purity"], -c["coh"], c["alpha"], c["layer"]))[0]
    return best, "PASS"


def main():
    import behaviors as B
    os.makedirs(TXT_DIR, exist_ok=True)
    C.register_behaviors()
    calib = C.load_calib()
    inst = calib.get("instrument") if calib.get("accepted") else None
    model, tok = load_model(C.SUBJECT)
    snll = C.SubjectNLL(model, tok)
    blm = C.BaseLM()
    det = C.Detector()
    xs = wildchat_prompts("heldout", C.N_GRID, 0)
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    grid = dict(config=dict(langs=C.LANGS, layers=C.LAYERS, alphas=C.ALPHAS, n=C.N_GRID, seed=C.SEED_EVAL,
                            max_new=C.MAX_NEW, heldout=(0, C.N_GRID), purity_min=C.PURITY_MIN, coh_min=C.COH_MIN,
                            kana_min=C.KANA_MIN, instrument=inst, calibration_accepted=bool(calib.get("accepted")),
                            calibration_provisional=calib.get("provisional")),
                langs={})
    for lang in C.LANGS:
        path = f"{TXT_DIR}/{lang}.json"
        rec = json.load(open(path)) if os.path.exists(path) else dict(lang=lang, refs={}, cells={})
        spec = B.ALL_BEHAVIORS[lang]
        for kind, system in (("elicit", spec["elicit"]), ("plain", spec["rung2"])):
            if kind not in rec["refs"]:
                texts = gen(model, tok, [chat_ids(tok, x, system) for x in xs])
                rec["refs"][kind] = dict(system=system, texts=texts, purity=C.purity(det, texts, lang)[0],
                                         raw=C.raw_measures(texts, tok, blm, snll, xs))
                C.jdump(rec, path)
        for L in C.LAYERS:
            for a in C.ALPHAS:
                key = f"L{L}_a{a}"
                if key in rec["cells"]:
                    continue
                t0 = time.time()
                w, vd = C.steer_vec(lang, L, a)
                texts = gen(model, tok, ctx0, w, L)
                pur, dist = C.purity(det, texts, lang)
                raw = C.raw_measures(texts, tok, blm, snll, xs)
                rec["cells"][key] = dict(layer=L, alpha=a, norm=float(w.norm()), purity=pur, lang_dist=dist, raw=raw,
                                         texts=texts, secs=round(time.time() - t0, 1))
                C.jdump(rec, path)
                print(f"[{lang}] L{L:<2} a{a:<4} purity {pur:.2f} qnll {raw['qnll']:.2f} nll {raw['nll']:.2f} "
                      f"rep {raw['rep']:.3f} lcp {raw['lcp']:.1f} open {raw['open']:.2f} "
                      f"{list(dist.items())[:3]} ({time.time() - t0:.0f}s)", flush=True)
        cells = []
        for key, c in rec["cells"].items():
            row = {k: v for k, v in c.items() if k != "texts"}
            row["coh"], row["coh_parts"] = None, None
            if inst:
                ref = rec["refs"]["plain" if inst["reference"] == "plain" else "elicit"]["raw"]
                row["coh"], row["coh_parts"] = C.coh_from(c["raw"], ref, inst["R_BAD"], inst["nll"])
            cells.append(row)
        chosen, verdict = select(lang, cells) if inst else (None, "UNSCORED: no coherence instrument separated the anchors")
        n_pure = sum(c["purity"] >= C.PURITY_MIN for c in cells)
        grid["langs"][lang] = dict(refs={k: {kk: vv for kk, vv in v.items() if kk != "texts"} for k, v in rec["refs"].items()},
                                   cells=cells, n_pure=n_pure, max_purity=max(c["purity"] for c in cells),
                                   chosen=chosen, verdict=verdict)
        print(f"[{lang}] {n_pure} cells with purity >= {C.PURITY_MIN}; max purity "
              f"{grid['langs'][lang]['max_purity']:.2f}; {verdict}", flush=True)
    C.jdump(grid, GRID)
    if inst:
        table = {lg: dict(layer=g["chosen"]["layer"], alpha=g["chosen"]["alpha"], purity=g["chosen"]["purity"],
                          coh=g["chosen"]["coh"]) for lg, g in grid["langs"].items() if g["chosen"]}
        if os.path.exists(C.CELLS_FILE):
            raise SystemExit(f"{C.CELLS_FILE} exists and is frozen; refusing to overwrite")
        C.jdump(dict(cells=table, failed={lg: g["verdict"] for lg, g in grid["langs"].items() if not g["chosen"]},
                     vectors="vectors/<lang>_p19_L<layer>.pt", instrument=inst,
                     provisional_calibration=calib.get("provisional"), source="phase19_s2.py"), C.CELLS_FILE)
        print(f"frozen cell table -> {C.CELLS_FILE}: {sorted(table)}")
    else:
        print("no instrument: no cells selected, data/phase19_cells.json not written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
