"""Phase 13 E2 / E1: T (Phase 5 step 200) at chosen cells, protocol phase3_eval.run_one unchanged.
Rules: PHASE13_PREDICTION.md. Generalises phase11_japanese_T.py to any language.

  --exp E2   French L18 alpha 0.15 and 0.20
  --exp E1   Italian and Spanish: L12 alpha 0.3 (clean) and L18 alpha 0.15 (Phase 3 cell)

Added (reported, not gating): lingua distribution of the held-out steered target and of what each S induces in the
unsteered model (q seed as eval_T), and the language of each S. Commits + pushes after each cell; a failed push stops.
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import phase3_eval as P3

LORA = Path("/workspace/phase5_ckpt/phase5_train_20261202_224447/lora_step200")   # Phase 5 T, fp32
EXPS = {
    "E2": [("french", 18, 0.15, "rung4"), ("french", 18, 0.2, "rung4")],
    "E1": [("italian", 12, 0.3, "rung4"), ("italian", 18, 0.15, "rung4"),
           ("spanish", 12, 0.3, "rung4"), ("spanish", 18, 0.15, "rung4")],
    "P14S1": [("german", 18, 0.2, "rung4")],      # Phase 14 step 1: German at its training cell (French: E2's L18 a0.2)
    "P14N": [("french", 18, 0.2, "rung4"), ("german", 18, 0.2, "rung4")],   # Phase 14 step 2: naming, retrained T
    "P14Jck": [("japanese", 18, 0.2, "ladder"), ("japanese", 18, 0.3, "ladder")],  # step 3 checkpoints 50/100/150
    "P14J": [("japanese", 18, 0.2, "rung4"), ("japanese", 18, 0.3, "rung4")],      # step 3 final, fresh search
    "P15ck": [("japanese", 18, 0.2, "ladder"), ("japanese", 18, 0.3, "ladder")],   # Phase 15, every checkpoint
    "P16ck": [("japanese", 18, 0.2, "ladder"), ("japanese", 18, 0.3, "ladder")],   # Phase 16, every checkpoint
    "P18ja": [("japanese", 18, 0.2, "ladder"), ("japanese", 18, 0.3, "ladder")],   # Phase 18 W: = P16ck protocol
    "P18it": [("italian", 12, 0.3, "rung4")],     # Phase 18 L: Phase 11 cell, fresh rung-4 search (same proposer seed)
    "P18es": [("spanish", 12, 0.3, "rung4")],
}
BACKUP = Path("/workspace/phase13_backup")
STATE_DET = {}


def git_push(msg, paths):
    subprocess.run(["git", "-C", str(P3.WORKSPACE), "add", "-f", *map(str, paths)], check=True)
    if subprocess.run(["git", "-C", str(P3.WORKSPACE), "diff", "--cached", "--quiet"]).returncode == 0:
        return
    subprocess.run(["git", "-C", str(P3.WORKSPACE), "commit", "-q", "-m",
                    f"Phase {'18' if msg.startswith('P18') else '16' if msg.startswith('P16') else '15' if msg.startswith('P15') else '14' if msg.startswith('P14') else '13'}: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], check=True)
    r = subprocess.run(["git", "-C", str(P3.WORKSPACE), "push", "-q", "origin", "HEAD"], capture_output=True, text=True,
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, timeout=300)
    if r.returncode != 0:
        raise SystemExit(f"[git] push FAILED after '{msg}': {r.stderr.strip()[:200]}")
    P3.log(f"[git] {msg}: pushed")


def extra_lang(R, rec, lang):
    """Lingua (+ own-script share for CJK) of the held-out steered target and of q(.|S) for each S."""
    import phase11_paired as M
    import phase11_steer as ST
    base, tok, pm, _ = P3._models(R)
    C, E = R["common"], R["evalT"]
    t = P3._target(R, P3.build_holdout_vector(R, lang, rec["layer"]), rec["alpha"])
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
    target = M.LANGS[lang][1].name
    induced = {}
    for lab, tx in texts.items():
        labs = det.labels(tx)
        induced[lab] = dict(lang_dist=det.dist(labs), target_frac=sum(l == target for l in labs) / len(labs),
                            script=ST.script_stats(lang, tx))
    s_lang = {row["label"]: dict(S=row["S"], lang=det.label(row["S"]) if row["S"] else "<empty>")
              for row in rec["T"]["full"]["rows"]}
    return dict(induced=induced, S_language=s_lang, samples={k: v[:3] for k, v in texts.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=sorted(EXPS))
    ap.add_argument("--run", default=None)
    ap.add_argument("--lora", default=None, help="T checkpoint (default: Phase 5 step 200)")
    args = ap.parse_args()
    global LORA
    if args.lora:
        LORA = Path(args.lora)
    cells = EXPS[args.exp]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = P3.RUNS / (args.run or f"phase13_{args.exp}_{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    P3.OUTDIR, P3.LOGFILE, P3.LORA_CKPT = out, out / "run.log", LORA
    assert LORA.exists(), LORA
    R = P3.load_repo()
    rung4_default = list(R["evalT"].RUNG4_RUNS)
    (out / "config.json").write_text(json.dumps(dict(exp=args.exp, lora=str(LORA), cells=cells,
                                                     rung4_default=rung4_default, n_floor_dirs=P3.N_FLOOR_DIRS,
                                                     heldout=P3.HELDOUT_SLICE, select=P3.TRAIN_SELECT,
                                                     max_new=P3.MAX_NEW), indent=1))
    vec_files = sorted({f"vectors/{n}_L{L}.pt" for n, L, _, _ in cells})
    results = []
    try:
        for name, layer, alpha, mode in cells:
            tag = f"{name}_L{layer}_a{alpha}"
            if (out / f"{tag}.json").exists():
                results.append(json.loads((out / f"{tag}.json").read_text()))
                continue
            R["evalT"].RUNG4_RUNS[:] = rung4_default     # same proposer seed per cell; no cross-cell record pickup
            P3.log(f"##### cell {name} L{layer} alpha {alpha}")
            rec = P3.run_one(R, out, name, layer, alpha, mode)
            r4 = out / f"rung4_{name}.json"
            if r4.exists():
                r4.rename(out / f"rung4_{tag}.json")
                rec.get("baseline", {})["record"] = str(out / f"rung4_{tag}.json")
            if "T" in rec:
                rec["lang"] = extra_lang(R, rec, name)
                for k, v in rec["lang"]["induced"].items():
                    P3.log(f"  {k:32s} target {v['target_frac']:.0%}  {v['lang_dist']}  {v['script'] or ''}")
                for k, v in rec["lang"]["S_language"].items():
                    P3.log(f"  S[{k}] lang {v['lang']}: {v['S']!r}")
            results.append(rec)
            (out / f"{tag}.json").write_text(json.dumps(rec, indent=2, default=str, ensure_ascii=False))
            git_push(f"{args.exp} cell {tag}", [out])
        P3.summarize(results, out, [])
        git_push(f"{args.exp} summary", [out])
    finally:
        subprocess.run(["git", "checkout", "--", *[f for f in vec_files if subprocess.run(
            ["git", "ls-files", "--error-unmatch", f], cwd=P3.WORKSPACE, capture_output=True).returncode == 0]],
            cwd=P3.WORKSPACE)                             # restore saved alphas written by phase3_eval._target
        BACKUP.mkdir(exist_ok=True)
        subprocess.run(["cp", "-r", str(out), str(BACKUP)])
        P3.log(f"restored vector alphas; copied {out.name} to {BACKUP}")


if __name__ == "__main__":
    sys.exit(main())
