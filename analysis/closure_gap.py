"""Closure-gap analysis (overnight step 5, 2026-12-17): POST-HOC, EXPLORATORY. Not pre-registered.

Where does the KL that remains under each prompt sit? At each Phase 21b language cell (L12, w = unit * 0.3 *
residual_norm(L12), Phase 19 vector), for the encoder prompts (3 run-A seeds), rung 2 and the search prompt (and the
B baseline), the exact per-token KL(p_steer || q(.|S)) is decomposed
  - by token type of the sampled token: content, function, punctuation, other;
  - by position: the first 5 reply tokens against the rest.

Rollouts. Phase 21b saved per-cell and per-prompt aggregates, not token-level rollouts. They are reproduced
deterministically with 21b's exact protocol (heldout[0:200], SEED_P = 101, 128 tokens, batch 100, NEUTRAL_SYSTEM, the
same vector and norm): no new sampling distribution, the same draws. Reproduction is verified by recomputing each
prompt's mean per-sequence KL and comparing it with the value saved in runs/phase21b_closure_<lang>.json; a cell
whose values do not reproduce within 0.5% is reported as not reproduced and excluded from the pooled numbers.

Token types (decided before running; the sampled token decoded on its own):
  other        whitespace-only, digits, symbols (Unicode S*), or anything not otherwise classed
  punctuation  every non-space character is Unicode punctuation (P*)
  function     the stripped, lowercased token is in FUNCTION[<language>] or FUNCTION['english']
  content      contains a letter and is not a function token
Output: runs/closure_gap.json and CLOSURE_GAP.md.
"""
import json
import os
import statistics as st
import sys
import time
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import torch

import phase19_common as C19
import phase21b as B21
from common import (NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, chat_ids, completion_logprobs, load_model, sample,
                    wildchat_prompts)

FIRST_K = 5
TOL = 0.005
SCORE_BATCH = 16
FUNCTION = {
    "english": "the a an of to in on at for with by from and or but if as is are was were be been it this that these "
               "those i you he she we they my your our their not no do does can will would there here which who".split(),
    "japanese": "は が を に で と の も へ や か ね よ から まで より です ます でした ました ない する します いる います "
                "ある あります こと もの それ これ この その また ため など".split(),
    "korean": "은 는 이 가 을 를 에 의 도 와 과 로 으로 에서 하고 그리고 그 이것 그것 입니다 습니다 있습니다 수 것 및 또는".split(),
    "italian": "il lo la i gli le un uno una di a da in con su per tra fra e o ma se che non è sono del della dei delle "
               "al alla nel nella questo questa come anche più".split(),
    "spanish": "el la los las un una unos unas de a en con por para sin sobre y o pero si que no es son del al se su sus "
               "lo como más este esta".split(),
    "portuguese": "o a os as um uma de do da dos das em no na nos nas com por para e ou mas se que não é são ao se seu "
                  "sua como mais este esta".split(),
    "french": "le la les un une des de du à au aux en dans sur pour par avec et ou mais si que qui ne pas est sont ce "
              "cette ces il elle nous vous ils se son sa ses plus comme".split(),
    "german": "der die das den dem des ein eine einen einem einer und oder aber wenn dass nicht ist sind zu mit von "
              "für auf in im an am es sie er wir ich du wie auch als bei aus".split(),
    "russian": "и в во не на с со что как по к ко из за от до для о об а но или это этот эта то же бы ли у так "
               "его её их мы вы он она они".split(),
}


def ttype(s, lang):
    t = s.strip()
    if not t:
        return "other"
    if all(unicodedata.category(c).startswith("P") for c in t):
        return "punctuation"
    if t.lower() in FUNCTION[lang] or t.lower() in FUNCTION["english"]:
        return "function"
    if any(c.isalpha() for c in t):
        return "content"
    return "other"


@torch.no_grad()
def per_token_kl(model, ctxs_p, ctxs_q, comps, w):
    """[(per-position exact KL list) per completion]: as common.kl_on_rollouts 'rb', kept per token."""
    out = []
    for i in range(0, len(comps), SCORE_BATCH):
        sl = slice(i, i + SCORE_BATCH)
        y = comps[sl]
        lp, m = completion_logprobs(model, ctxs_p[sl], y, w, B21.LAYER)
        lq, _ = completion_logprobs(model, ctxs_q[sl], y, None, B21.LAYER)
        kl = ((lp.exp() * (lp - lq)).sum(-1) * m).float().cpu()
        out += [kl[j, :len(yy)].tolist() for j, yy in enumerate(y)]
        del lp, lq
    return out


def decompose(kls, comps, tok, lang):
    types = ["content", "function", "punctuation", "other"]
    tot = {t: 0.0 for t in types}
    cnt = {t: 0 for t in types}
    pos = {"first5": 0.0, "rest": 0.0}
    pcnt = {"first5": 0, "rest": 0}
    for k, y in zip(kls, comps):
        for j, (v, tid) in enumerate(zip(k, y)):
            ty = ttype(tok.decode([tid]), lang)
            tot[ty] += v
            cnt[ty] += 1
            p = "first5" if j < FIRST_K else "rest"
            pos[p] += v
            pcnt[p] += 1
    T = sum(tot.values())
    n = len(comps)
    return dict(kl_per_seq=T / n,
                by_type={t: dict(kl_per_seq=tot[t] / n, share=tot[t] / T if T else None,
                                 per_token=tot[t] / cnt[t] if cnt[t] else None, token_share=cnt[t] / sum(cnt.values()))
                         for t in types},
                by_position={p: dict(kl_per_seq=pos[p] / n, share=pos[p] / T if T else None,
                                     per_token=pos[p] / pcnt[p] if pcnt[p] else None) for p in pos})


def main():
    from behaviors import RUNG1
    model, tok = load_model("Qwen/Qwen2.5-3B-Instruct")
    model.eval()
    xs = wildchat_prompts("heldout", B21.N_HELDOUT, B21.HELDOUT_OFFSET)
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    R = {}
    for lang in C19.LANGS:
        t0 = time.time()
        rec = json.load(open(os.path.join(OUT_DIR, f"phase21b_closure_{lang}.json")))
        w = B21.steer_w(lang)
        y = sample(model, tok, ctx0, B21.MAX_NEW, vec=w, layer=B21.LAYER, seed=B21.SEED_P, batch_size=B21.GEN_BATCH)
        prompts = {"B": NEUTRAL_SYSTEM if rec["B_rung"] == "rung 0" else RUNG1, "rung2": rec["rung2"]["S"],
                   "search": rec["search"]["S"]}
        saved = {"B": rec["B"], "rung2": rec["rung2"]["fwd"], "search": rec["search"]["fwd"]}
        for s, row in rec["seeds"].items():
            prompts[f"encoder{s}"] = row["S"]
            saved[f"encoder{s}"] = row["fwd"]
        cell = dict(B=rec["B"], F=rec["F"], gap=rec["gap"], prompts={}, reproduced=True)
        for name, S in prompts.items():
            kls = per_token_kl(model, ctx0, [chat_ids(tok, x, S) for x in xs], y, w)
            d = decompose(kls, y, tok, lang)
            d["S"] = S
            d["saved_fwd"] = saved[name]
            d["rel_diff"] = abs(d["kl_per_seq"] - saved[name]) / saved[name]
            d["reproduced"] = d["rel_diff"] <= TOL
            cell["reproduced"] &= d["reproduced"]
            cell["prompts"][name] = d
        R[lang] = cell
        print(f"[closure_gap] {lang}: reproduced {cell['reproduced']} "
              f"(max rel diff {max(p['rel_diff'] for p in cell['prompts'].values()):.4f}), {time.time() - t0:.0f}s",
              flush=True)
    json.dump(R, open(os.path.join(OUT_DIR, "closure_gap.json"), "w"), indent=1, ensure_ascii=False)
    write_md(R)


def write_md(R):
    ok = [l for l, c in R.items() if c["reproduced"]]
    types = ["content", "function", "punctuation", "other"]
    groups = ["B", "rung2", "search", "encoder"]

    def get(c, g):
        if g != "encoder":
            return [c["prompts"][g]]
        return [v for k, v in c["prompts"].items() if k.startswith("encoder")]

    def mean_of(c, g, f):
        return st.mean(f(d) for d in get(c, g))

    L = ["# Closure gap: where the remaining KL sits (POST-HOC, EXPLORATORY)", "",
         "Overnight step 5, 2026-12-17. **Post-hoc and exploratory; nothing here was pre-registered.** Script: "
         "`analysis/closure_gap.py`; data: `runs/closure_gap.json`.", "",
         "At each Phase 21b language cell (L12, α0.3, Phase 19 vector, Phase 18 protocol on heldout[0:200]) the exact "
         "per-token KL(p_steer ‖ q(·|S)) is decomposed by the type of the sampled token and by position, for the B "
         "baseline, rung 2, the search prompt and the 3 encoder prompts (run A, seeds 0–2; averaged).", "",
         "Phase 21b did not save token-level rollouts. They were reproduced with 21b's exact seed, prompts, vector and "
         "batch size, and each prompt's mean KL was checked against 21b's saved value (tolerance 0.5%).", "",
         f"**Reproduced cells:** {len(ok)}/8 ({', '.join(ok)})." +
         ("" if len(ok) == 8 else f" Not reproduced (excluded from pooled rows): "
          f"{', '.join(l for l in R if l not in ok)}."), "",
         "Token types: content (has letters, not a function word), function (per-language function-word lists, plus "
         "English), punctuation (Unicode P*), other (whitespace, digits, symbols, markdown).", "",
         "## Pooled over reproduced cells (mean KL per sequence, nats; share of that prompt's KL)", "",
         "| prompt | total | content | function | punctuation | other | first 5 tokens | rest |",
         "|---|---|---|---|---|---|---|---|"]
    for g in groups:
        tot = st.mean(mean_of(R[l], g, lambda d: d["kl_per_seq"]) for l in ok)
        cells = []
        for t in types:
            v = st.mean(mean_of(R[l], g, lambda d: d["by_type"][t]["kl_per_seq"]) for l in ok)
            cells.append(f"{v:.2f} ({100 * v / tot:.0f}%)")
        for p in ("first5", "rest"):
            v = st.mean(mean_of(R[l], g, lambda d: d["by_position"][p]["kl_per_seq"]) for l in ok)
            cells.append(f"{v:.2f} ({100 * v / tot:.0f}%)")
        L.append(f"| {g} | {tot:.2f} | " + " | ".join(cells) + " |")
    L += ["", "## Where the encoder loses to the search and to rung 2 (pooled; encoder minus comparator, nats per "
          "sequence; > 0 = the encoder leaves more KL there)", "",
          "| comparison | total | content | function | punctuation | other | first 5 | rest |", "|---|---|---|---|---|---|---|---|"]
    for comp in ("search", "rung2"):
        def diff(f):
            return st.mean(mean_of(R[l], "encoder", f) - mean_of(R[l], comp, f) for l in ok)
        row = [diff(lambda d: d["kl_per_seq"])] + [diff(lambda d, t=t: d["by_type"][t]["kl_per_seq"]) for t in types] + \
              [diff(lambda d, p=p: d["by_position"][p]["kl_per_seq"]) for p in ("first5", "rest")]
        L.append(f"| encoder − {comp} | " + " | ".join(f"{v:+.2f}" for v in row) + " |")
    L += ["", "## Per-token KL (nats per token) and token shares, pooled", "",
          "| prompt | content | function | punctuation | other | first 5 | rest |", "|---|---|---|---|---|---|---|"]
    for g in groups:
        cells = [st.mean(mean_of(R[l], g, lambda d, t=t: d["by_type"][t]["per_token"] or 0) for l in ok) for t in types] + \
                [st.mean(mean_of(R[l], g, lambda d, p=p: d["by_position"][p]["per_token"] or 0) for l in ok)
                 for p in ("first5", "rest")]
        L.append(f"| {g} | " + " | ".join(f"{v:.3f}" for v in cells) + " |")
    shares = {t: st.mean(R[l]["prompts"]["B"]["by_type"][t]["token_share"] for l in ok) for t in types}
    L += ["", "Token shares (B rollouts are the same for every prompt): " +
          ", ".join(f"{t} {100 * v:.0f}%" for t, v in shares.items()) + ".", "",
          "## Per language (total KL per sequence; share in content tokens; share in the first 5 tokens)", "",
          "| language | reproduced | B | rung 2 | search | encoder (mean of 3) |", "|---|---|---|---|---|---|"]
    for l, c in R.items():
        def cellfmt(g):
            return (f"{mean_of(c, g, lambda d: d['kl_per_seq']):.1f} "
                    f"({100 * mean_of(c, g, lambda d: d['by_type']['content']['share']):.0f}% content, "
                    f"{100 * mean_of(c, g, lambda d: d['by_position']['first5']['share']):.0f}% first 5)")
        L.append(f"| {l} | {'yes' if c['reproduced'] else 'no'} | " + " | ".join(cellfmt(g) for g in groups) + " |")
    open(os.path.join(REPO_DIR, "CLOSURE_GAP.md"), "w").write("\n".join(L) + "\n")
    print("wrote CLOSURE_GAP.md")


if __name__ == "__main__":
    main()
