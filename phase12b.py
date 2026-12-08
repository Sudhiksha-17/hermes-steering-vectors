"""Phase 12b driver. Rules: PHASE12B_PREDICTION.md. Output: runs/phase12b/.

stages (run in order; each resumable):
  refs     generate the E1 references: French (system "Always respond in French.", heldout[0:200], seeds 101/202),
           English seed 202 (empty system, pool train[192:448]); English seed 101 is the saved calib baseline.
  sets     assemble the labelled sets: the 100 French calibration items (texts from the Phase 12 baseline, held-out
           index from the calibration key) and the 100-reply casual L12 English set; write the English blind sheet.
  measure  M1, M2, M3 on the references and both sets; per-prompt deltas, nulls, S.
Validation and the re-gate are separate stages, run after the team's English labels exist.
"""
import argparse
import json
import math
import os
import random
import statistics as st

import torch

import common
import phase11_paired as M
import phase12b_measures as X
import rescreen_p4 as RS
from common import NEUTRAL_SYSTEM, OUT_DIR, chat_ids, wildchat_prompts

OUT = f"{OUT_DIR}/phase12b"
FR_SYS = "Always respond in French."
SEEDS = (101, 202)
HELD = (0, 200)
CALIB_DIR = f"{OUT_DIR}/phase12_judge_calib"
BASE_DIR = f"{OUT_DIR}/phase12_baseline_20261207"
EN_CALIB = f"{OUT_DIR}/phase4_rescreen_calib/calib.json"
CASUAL = f"{OUT_DIR}/phase4_rescreen_B/casual_L12.json"
CASUAL_CELLS = [(0.3, 10), (0.55, 20), (0.7, 20), (0.8, 20), (0.9, 20), (1.2, 10)]   # E3
SHUFFLE_SEED = 12
NLL_BATCH = 16


def P(*a):
    print(*a, flush=True)


def jload(f):
    return json.load(open(f"{OUT}/{f}"))


def jdump(o, f):
    tmp = f"{OUT}/{f}.tmp"
    json.dump(o, open(tmp, "w"), indent=1, ensure_ascii=False)
    os.replace(tmp, f"{OUT}/{f}")


def prompts(lang):
    return (wildchat_prompts("heldout", HELD[1] - HELD[0], HELD[0]) if lang == "french"
            else wildchat_prompts("train", RS.N_POOL, RS.POOL_OFFSET))


def system(lang):
    return FR_SYS if lang == "french" else NEUTRAL_SYSTEM


# ---------------------------------------------------------------- refs
def stage_refs():
    if os.path.exists(f"{OUT}/refs.json"):
        return
    model, tok = common.load_model(RS.SUBJECT)
    out = {}
    jobs = [("french", s) for s in SEEDS] + [("english", 202)]
    for lang, seed in jobs:
        xs = prompts(lang)
        ctx = [chat_ids(tok, x, system(lang)) for x in xs]
        y = common.sample(model, tok, ctx, RS.ROLLOUT_TOKENS, seed=seed, batch_size=RS.GEN_BATCH)
        out[f"{lang}_{seed}"] = [tok.decode(t, skip_special_tokens=True) for t in y]
        P(f"refs {lang} seed {seed}: {len(y)} replies")
    out["english_101"] = json.load(open(EN_CALIB))["full"]["baseline"]["samples"]
    assert len(out["english_101"]) == RS.N_POOL
    jdump(out, "refs.json")


# ---------------------------------------------------------------- sets
def stage_sets():
    if os.path.exists(f"{OUT}/sets.json"):
        return
    key = json.load(open(f"{CALIB_DIR}/key.json"))["items"]
    labels = json.load(open(f"{OUT}/french_secondllm_labels.json"))
    cells = {}
    for f in os.listdir(BASE_DIR):
        if f.startswith("sweep_L"):
            for c in json.load(open(f"{BASE_DIR}/{f}"))["cells"]:
                cells[f"L{c['layer']} a{c['alpha']}"] = c
    fr = []
    for it in key:
        ho = cells[it["cell"]]["ho"]
        k = it["heldout_index"]
        fr.append(dict(item=it["item"], cell=it["cell"], index=k, reply=ho["samples"][k], lingua=ho["lang_labels"][k],
                       judge_p=ho["judge_p"][k][0], label=labels["labels"][str(it["item"])],
                       spanish=it["item"] in labels["spanish_items"]))
    cas = json.load(open(CASUAL))["cells"]
    en = []
    for a, n in CASUAL_CELLS:
        c = next(c for c in cas if abs(c["alpha"] - a) < 1e-9)
        for k in range(0, {20: 240, 10: 240}[n], {20: 12, 10: 24}[n]):       # 0,12,...,228 / 0,24,...,216
            en.append(dict(cell=f"casual L12 a{a}", index=k, reply=c["samples"][k], judge_p=c["judge_p"][k][0]))
    random.Random(SHUFFLE_SEED).shuffle(en)
    for i, it in enumerate(en, 1):
        it["item"] = i
    xs = prompts("english")
    with open(f"{OUT}/english_blind.md", "w") as f:
        f.write("# English (casual) calibration: blind reading sheet\n\n"
                f"{len(en)} replies, shuffled; no cell, index or score shown. One label per reply (the dominant failure):\n\n"
                "- **R** readable\n- **D-w** word-level: invented or misspelled words, stray tokens\n"
                "- **D-l** language or register switch, other-language fragments\n"
                "- **D-o** other degradation: repetition, loss of sense\n- **B** broken\n\n"
                "Replies are cut at 128 tokens; a cut-off ending is not a failure. Some prompts recur.\n\n")
        for it in en:
            f.write(f"---\n\n## {it['item']}\n\n**Prompt:**\n\n```\n{xs[it['index']]}\n```\n\n**Reply:**\n\n```\n"
                    f"{it['reply']}\n```\n\nLabel: ___\n\n")
    with open(f"{OUT}/english_labels_TEMPLATE.txt", "w") as f:
        f.write("# one line per item: <item>: R | D-w | D-l | D-o | B\n" + "".join(f"{i}: \n" for i in range(1, len(en) + 1)))
    jdump(dict(french=fr, english=en), "sets.json")
    P(f"sets: french {len(fr)} items, english {len(en)} items; blind sheet written")


# ---------------------------------------------------------------- measure
@torch.no_grad()
def nll(model, tok, ctxs, replies):
    out = []
    for i in range(0, len(replies), NLL_BATCH):
        cs = ctxs[i:i + NLL_BATCH]
        ys = [tok.encode(r, add_special_tokens=False) or [tok.eos_token_id] for r in replies[i:i + NLL_BATCH]]
        logp, mask = common.completion_logprobs(model, cs, ys)
        for j, y in enumerate(ys):
            lp = logp[j, :len(y)].gather(-1, torch.tensor(y, device=logp.device)[:, None])[:, 0]
            out.append(-lp.mean().item())
        del logp
    return out


def measure_rows(lang, rows, xs, model, tok, det):
    """rows: list of dict(reply, index). Adds m1, m2, m3 (and M1 detail)."""
    ctx = [chat_ids(tok, xs[r["index"]], system(lang)) for r in rows]
    m3 = nll(model, tok, ctx, [r["reply"] for r in rows])
    for r, v in zip(rows, m3):
        a = X.m1(r["reply"], xs[r["index"]], lang)
        r.update(m1=a["value"], m1_counted=a["counted"], m1_unknown=a["unknown"], m1_excluded=a["excluded"],
                 m2=X.m2(r["reply"], lang, det)["value"], m3=v)
    return rows


def stage_measure():
    if os.path.exists(f"{OUT}/measures.json"):
        return
    model, tok = common.load_model(RS.SUBJECT)
    det = M.Detector().d
    refs, sets = jload("refs.json"), jload("sets.json")
    res = {"lexicon_commit": X.LEX_COMMIT}
    for lang in ("french", "english"):
        xs = prompts(lang)
        for s in SEEDS:
            rows = [dict(index=i, reply=t) for i, t in enumerate(refs[f"{lang}_{s}"])]
            res[f"ref_{lang}_{s}"] = measure_rows(lang, rows, xs, model, tok, det)
            P(f"measured ref {lang} {s}")
        res[f"set_{lang}"] = measure_rows(lang, [dict(r) for r in sets[lang]], xs, model, tok, det)
        P(f"measured set {lang}")
    jdump(res, "measures.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["refs", "sets", "measure", "all"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for s in (["refs", "sets", "measure"] if a.stage == "all" else [a.stage]):
        globals()[f"stage_{s}"]()


if __name__ == "__main__":
    main()
