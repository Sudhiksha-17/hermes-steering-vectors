"""Phase 11 follow-up: re-evaluate T on Japanese at a cell whose target is clean Japanese (L18 alpha 0.3), side by side
with the Phase 3b cell (L18 alpha 0.15), same T, same protocol. Rules: PHASE11_PREDICTION.md, addendum 2026-12-07
"Japanese T re-evaluation".

T = Phase 5 step 200 (fp32, /workspace/phase5_ckpt). The Phase 3b T (Phase 2 main6 lora_step200) no longer exists.
Protocol = phase3_eval.run_one unchanged: 8-direction held-out floor (seeds 5000-5007), R4 skip if F/KL0 > 0.6,
fresh rung-4 search baseline (14B proposer, 6 rounds x 8, structurally-valid best on train[64:192]), T best-of-8 +
greedy on heldout[0:200], closure vs the better of rung 0/1 and vs floor.

Added (reported, not gating): lingua distribution + kana share of (a) the held-out steered target and (b) what each S
(rung 0, T best-of-K, T greedy, search best) induces in the unsteered model, and the language of each S itself.
"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import phase3_eval as P3

# ---------------------------------------------------------------- config
LORA = Path("/workspace/phase5_ckpt/phase5_train_20261202_224447/lora_step200")   # Phase 5 T, fp32
CELLS = [("japanese", 18, 0.15, "rung4"), ("japanese", 18, 0.3, "rung4")]           # Phase 3b cell, then clean cell
VEC_FILE = "vectors/japanese_L18.pt"            # phase3_eval._target writes alpha into it; restored at the end
BACKUP = Path("/workspace/phase11_backup")      # repo is on the ephemeral disk and git push is failing


def lang_report(R, det, steer_mod, xs_txt_by_label):
    out = {}
    for lab, texts in xs_txt_by_label.items():
        lab_ = det.labels(texts)
        out[lab] = dict(lang_dist=det.dist(lab_), script=steer_mod.script_stats("japanese", texts))
    return out


def extra_lang(R, rec):
    """Lingua + kana on the held-out target and on q(.|S) for each S, same seeds as eval_T (p 101, q 202)."""
    import phase11_paired as M
    import phase11_steer as ST
    base, tok, pm, _ = P3._models(R)
    C, E = R["common"], R["evalT"]
    t = P3._target(R, P3.build_holdout_vector(R, "japanese", rec["layer"]), rec["alpha"])
    xs = P3._xs(R, "heldout", P3.HELDOUT_SLICE)
    det = STATE_DET.setdefault("d", M.Detector())
    texts = {}
    with pm.disable_adapter():
        ctx0 = [C.chat_ids(tok, x, C.NEUTRAL_SYSTEM) for x in xs]
        y = C.sample(base, tok, ctx0, P3.MAX_NEW, vec=t["w"], layer=t["layer"], seed=E.SEED_P, batch_size=100)
        texts["steered target (p)"] = [tok.decode(z, skip_special_tokens=True) for z in y]
        for row in rec["T"]["full"]["rows"]:
            ctx_q = [C.chat_ids(tok, x, row["S"]) for x in xs]
            yq = C.sample(base, tok, ctx_q, P3.MAX_NEW, seed=E.SEED_Q, batch_size=100)
            texts[f"q | {row['label']}"] = [tok.decode(z, skip_special_tokens=True) for z in yq]
    rep = lang_report(R, det, ST, texts)
    s_lang = {row["label"]: dict(S=row["S"], lang=det.label(row["S"]) if row["S"] else "<empty>",
                                 script=ST.script_stats("japanese", [row["S"]]))
              for row in rec["T"]["full"]["rows"]}
    return dict(induced=rep, S_language=s_lang, samples={k: v[:3] for k, v in texts.items()})


STATE_DET = {}


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = P3.RUNS / f"phase11_japT_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    P3.OUTDIR, P3.LOGFILE, P3.LORA_CKPT = out, out / "run.log", LORA
    assert LORA.exists(), LORA
    R = P3.load_repo()
    rung4_default = list(R["evalT"].RUNG4_RUNS)
    (out / "config.json").write_text(json.dumps(dict(lora=str(LORA), cells=CELLS, rung4_default=rung4_default,
                                                     n_floor_dirs=P3.N_FLOOR_DIRS, heldout=P3.HELDOUT_SLICE,
                                                     select=P3.TRAIN_SELECT, max_new=P3.MAX_NEW), indent=1))
    results = []
    try:
        for name, layer, alpha, mode in CELLS:
            # Fresh record list per cell: same proposer seed (7000 + 100*2 = 7200, as Phase 3b's japanese search) and
            # no cell can pick up another cell's search record (both are named "japanese").
            R["evalT"].RUNG4_RUNS[:] = rung4_default
            P3.log(f"##### cell {name} L{layer} alpha {alpha}")
            rec = P3.run_one(R, out, name, layer, alpha, mode)
            r4 = out / f"rung4_{name}.json"            # run_one names it per vector; keep one record per cell
            if r4.exists():
                r4.rename(out / f"rung4_{name}_a{alpha}.json")
                rec.get("baseline", {})["record"] = str(out / f"rung4_{name}_a{alpha}.json")
            if "T" in rec:
                rec["lang"] = extra_lang(R, rec)
                for k, v in rec["lang"]["induced"].items():
                    P3.log(f"  {k:32s} {v['lang_dist']}  kana {v['script'].get('kana_share_mean')}  "
                           f"zh-script {v['script'].get('chinese_script_frac')}")
                for k, v in rec["lang"]["S_language"].items():
                    P3.log(f"  S[{k}] lang {v['lang']}: {v['S'][:100]!r}")
            results.append(rec)
            (out / f"japanese_a{alpha}.json").write_text(json.dumps(rec, indent=2, default=str, ensure_ascii=False))
        P3.summarize(results, out, [])
    finally:
        subprocess.run(["git", "checkout", "--", VEC_FILE], cwd=P3.WORKSPACE)   # restore Phase 3b's saved alpha 0.15
        BACKUP.mkdir(exist_ok=True)
        subprocess.run(["cp", "-r", str(out), str(BACKUP)])
        P3.log(f"restored {VEC_FILE}; copied {out.name} to {BACKUP}")


if __name__ == "__main__":
    sys.exit(main())
