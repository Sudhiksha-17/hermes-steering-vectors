"""Phase 16, step 0: measure the exploration collapse directly, retrospectively, on runs already on disk.

Runs (both Japanese L18, fixed alpha 0.2, G 8, gate v1, seed 0, 200 steps):
  p14jap  Phase 14 step 3: the base reward. This is the G = 8 baseline C3 is compared with.
  p15A    Phase 15 arm A: the same plus the convex transform exp(6 (r - 1)).

1. Every step (CPU, from candidates.jsonl): within-group diversity of the 8 training candidates (phase16_metrics),
   group sd of the raw reward (the advantage's denominator: a group with sd ~ 0 gives no gradient), the auxiliary
   naming regex fraction, and the share of candidates identical to the group's modal string.
2. Checkpoints 0 (base, LoRA off), 50, 100, 150, 200 (GPU, fp32 LoRAs from /workspace):
   a. reproduction check: sampling 8 candidates with the training seed of step c (SEED + 1000 c) from checkpoint c
      must give the 8 candidates logged at step c. This proves the probe loads and steers the policy exactly as
      training did. (No step 200 is logged; ck200 is probed but not checked.)
   b. entropy on those 8 reproduced training candidates (= the policy's entropy at that training step);
   c. a larger probe: N_PROBE samples at PROBE_SEED, entropy and diversity (block-averaged on the G = 8 footing).
Writes runs/phase16_collapse.json and PHASE16_COLLAPSE.md.
"""
import collections
import glob
import json
import os
import statistics as st
import sys

import torch

import phase16_metrics as M

# ---------------------------------------------------------------- config
REPO = os.path.dirname(os.path.abspath(__file__))
RUNS = {"p14jap": "phase2_train_20261209_030135_p14jap", "p15A": "phase2_train_20261209_055635_p15A"}
CKPT_ROOT = {"p14jap": "/workspace/phase14_ckpt", "p15A": "/workspace/phase15_ckpt"}
GROUP = {"p14jap": 8, "p15A": 8}
RUN_SEED = {"p14jap": 0, "p15A": 0}                 # training seed base per run (seed replications differ)
# Phase 16 arms are picked up automatically: the latest complete runs/phase2_train_*_p16<arm> per arm, G from its config
for _d in sorted(glob.glob(os.path.join(REPO, "runs", "phase2_train_*_p16*"))):
    if os.path.exists(os.path.join(_d, "lora_step200_bf16")):
        _arm = "p16" + _d.rsplit("_p16", 1)[1]
        RUNS[_arm], CKPT_ROOT[_arm] = os.path.basename(_d), "/workspace/phase16_ckpt"
        _c = json.load(open(os.path.join(_d, "config.json")))["config"]
        GROUP[_arm], RUN_SEED[_arm] = _c["G"], _c.get("SEED", 0)
CKPTS = [0, 50, 100, 150, 200]
VECTOR, LAYER, ALPHA = "japanese", 18, 0.2
SEED = 0                            # training seed base
N_PROBE, PROBE_SEED = 64, 16016
OUT_JSON = os.path.join(REPO, "runs", "phase16_collapse.json")
OUT_MD = os.path.join(REPO, "PHASE16_COLLAPSE.md")


def per_step(tok, run):
    rows = [json.loads(l) for l in open(os.path.join(REPO, "runs", RUNS[run], "candidates.jsonl"))]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["step"]].append(r)
    out = []
    for s in sorted(by):
        g = by[s]
        assert len(g) == GROUP[run], (run, s, len(g))
        ids = [tok.encode(r["S"], add_special_tokens=False) for r in g]
        raw = [r.get("reward_raw", r["reward"]) for r in g]
        modal = collections.Counter(r["S"] for r in g).most_common(1)[0][1]
        out.append(dict(step=s, **M.diversity(ids), modal_share=modal / len(g), r_sd=st.pstdev(raw), r_mean=st.mean(raw),
                        names=sum(bool(M.NAMES_JA.search(r["S"])) for r in g) / len(g),
                        hard=sum(r["hard"] is not None for r in g) / len(g)))
    return out, by


def window(rows, a, b, k):
    v = [r[k] for r in rows if a <= r["step"] < b]
    return st.mean(v)


@torch.no_grad()
def probe(by_step):
    import train_T as T
    from common import load_model
    from peft import PeftModel
    base, tok = load_model(T.SUBJECT)
    vd = torch.load(os.path.join(REPO, "vectors", f"{VECTOR}_L{LAYER}.pt"))
    v = dict(w=(vd["unit"] * ALPHA * vd["residual_norm"]).cuda(), layer=LAYER)
    pm = None
    res = {}
    for run in RUNS:
        for c in CKPTS:
            if c == 0 and run != "p14jap" and GROUP[run] == 8 and RUN_SEED[run] == 0:
                res[(run, 0)] = res[("p14jap", 0)]          # step 0 is the base policy, identical for both runs
                continue
            if c:
                path = os.path.join(CKPT_ROOT[run], RUNS[run], f"lora_step{c}")
                name = f"{run}_{c}"
                if pm is None:
                    pm = PeftModel.from_pretrained(base, path, adapter_name=name)
                else:
                    pm.load_adapter(path, adapter_name=name)
                pm.set_adapter(name)
                pm.eval()
            ctxm = pm.disable_adapter() if (c == 0 and pm is not None) else _null()
            with ctxm:
                d = {}
                if c < 200:
                    ids, texts = T.t_sample(base, tok, v, GROUP[run], RUN_SEED[run] + 1000 * c)
                    logged = [r["S"] for r in by_step[run][c]]
                    d["repro_match"] = sum(a == b for a, b in zip(texts, logged))
                    d["repro_texts"] = texts
                    d["train"] = _ent(T, base, tok, v, ids)
                ids, texts = T.t_sample(base, tok, v, N_PROBE, PROBE_SEED)
                d["probe"] = dict(**_ent(T, base, tok, v, ids), **M.diversity([_strip(base, tok, s) for s in ids]),
                                  names=sum(bool(M.NAMES_JA.search(t)) for t in texts) / len(texts),
                                  n_distinct=len(set(texts)), top=collections.Counter(texts).most_common(3))
                res[(run, c)] = d
                print(f"[probe] {run} ck{c}: repro {d.get('repro_match', '-')}/{GROUP[run]}  "
                      f"train tok_ent {d.get('train', {}).get('tok_ent', float('nan')):.3f}  "
                      f"probe tok_ent {d['probe']['tok_ent']:.3f} seq_nll {d['probe']['seq_nll']:.1f} "
                      f"uniq {d['probe']['uniq']:.2f} edit {d['probe']['edit']:.2f} distinct {d['probe']['n_distinct']}"
                      f"/{N_PROBE}", flush=True)
    return res


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _strip(model, tok, s):
    from common import eos_ids
    eos = set(eos_ids(model, tok))
    return [t for t in s if t not in eos]


def _ent(T, base, tok, v, ids):
    ctx = T.t_context(tok)
    out = {"tok_ent": [], "head_ent": [], "seq_nll_per": []}
    for i in range(0, len(ids), 16):
        chunk = ids[i:i + 16]
        lp, m = T.completion_logprobs_grad(base, [ctx] * len(chunk), chunk, v["w"], v["layer"])
        e = M.entropy_from_logprobs(lp, chunk, m)
        out["tok_ent"].append((e["tok_ent"], float(m.sum())))
        out["head_ent"].append((e["head_ent"], float(m[:, :M.HEAD].sum())))
        out["seq_nll_per"] += e["seq_nll_per"]
        del lp
    wm = lambda k: sum(x * w for x, w in out[k]) / sum(w for _, w in out[k])
    return dict(tok_ent=wm("tok_ent"), head_ent=wm("head_ent"), seq_nll=st.mean(out["seq_nll_per"]),
                mean_len=st.mean(len(s) for s in ids))


def main():
    from transformers import AutoTokenizer
    import train_T as T
    tok = AutoTokenizer.from_pretrained(T.SUBJECT)
    steps, by = {}, {}
    for run in RUNS:
        steps[run], by[run] = per_step(tok, run)
    probe_res = probe(by) if "--no-gpu" not in sys.argv else {}
    json.dump(dict(config=dict(RUNS=RUNS, CKPTS=CKPTS, VECTOR=VECTOR, LAYER=LAYER, ALPHA=ALPHA, SEED=SEED, GROUP=GROUP,
                               N_PROBE=N_PROBE, PROBE_SEED=PROBE_SEED, DIV_BLOCK=M.DIV_BLOCK),
                   per_step=steps, probe={f"{r}|{c}": d for (r, c), d in probe_res.items()}),
              open(OUT_JSON, "w"), indent=1, ensure_ascii=False, default=str)
    write_md(steps, probe_res)
    print(f"-> {OUT_JSON}, {OUT_MD}")


def write_md(steps, pr):
    L = ["# Phase 16 — the collapse, measured (retrospective)", "",
         "Generated by `phase16_collapse.py` from `runs/phase16_collapse.json`. Definitions: `phase16_metrics.py` "
         "and `PHASE16_PREDICTION.md` §3. All runs: Japanese L18, fixed α0.2, gate v1, seed 0; p14jap and p15A are G 8. "
         "Diversity is on the G = 8 footing (block-averaged for larger G).", "",
         "## Within-group diversity of the 8 training candidates, by 25-step window", "",
         "| run | steps | uniq | distinct-1 | distinct-2 | edit | lcp | head mode | opening mode | reward sd (raw) | "
         "names (regex) | hard |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in RUNS:
        for a in range(0, 200, 25):
            r = steps[run]
            L.append(f"| {run} | {a}–{a + 24} | " + " | ".join(
                f"{window(r, a, a + 25, k):.3f}" for k in
                ("uniq", "distinct1", "distinct2", "edit", "lcp", "head_mode", "open_mode", "r_sd", "names", "hard")) + " |")
    if pr:
        L += ["", "## Policy entropy at checkpoints", "",
              f"`train` = the 8 candidates of that training step, regenerated from the checkpoint with the training "
              f"seed (repro = how many match the log exactly). `probe` = {N_PROBE} samples at seed {PROBE_SEED}. "
              "tok_ent in nats/token; seq_nll = mean −log π(S) in nats (Monte Carlo sequence entropy).", "",
              "| run | ck | repro | train tok_ent | train head_ent | probe tok_ent | probe head_ent | probe seq_nll | "
              "probe len | probe edit | probe lcp | probe head mode | probe opening mode | distinct strings / 64 | "
              "names (regex) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for run in RUNS:
            for c in CKPTS:
                d = pr[(run, c)]
                t, p = d.get("train"), d["probe"]
                L.append(f"| {run} | {c} | {d.get('repro_match', '—')}{f'/{GROUP[run]}' if 'repro_match' in d else ''} | "
                         f"{t['tok_ent']:.3f} | {t['head_ent']:.3f} | " if t else f"| {run} | {c} | — | — | — | ")
                L[-1] += (f"{p['tok_ent']:.3f} | {p['head_ent']:.3f} | {p['seq_nll']:.1f} | {p['mean_len']:.1f} | "
                          f"{p['edit']:.2f} | {p['lcp']:.2f} | {p['head_mode']:.2f} | {p['open_mode']:.2f} | {p['n_distinct']} | "
                          f"{p['names']:.2f} |")
        L += ["", "Most frequent probe strings at ck200:", ""]
        for run in RUNS:
            for s, n in pr[(run, 200)]["probe"]["top"]:
                L.append(f"- {run}, {n}/{N_PROBE}: `{s}`")
    open(OUT_MD, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
