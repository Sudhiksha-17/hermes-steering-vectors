"""POST-HOC DIAGNOSTIC (Phase 24, after the run): question-reply relevance of the saved screening samples.

Embedding model: BAAI/bge-m3 (multilingual, dense head), revision pinned below; CLS pooling + L2 normalisation,
as its 1_Pooling config specifies. Relevance = cosine(question, reply). The reply is the first REF_TOKENS (96) Qwen
tokens of each saved sample, the same span the NLL check scores; questions are the 64 screening prompts.
Per condition: mean cosine for steered and instructed replies, and the steered - instructed gap with a paired
bootstrap 90% interval over the 64 prompts. The unsteered replies give one reference value.
Writes runs/phase24_nll/relevance.json. No rule uses these numbers.
"""
import json
import os

import numpy as np
import torch

import pipeline_24 as Q

EMB, EMB_REV, MAX_LEN, BATCH = "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 512, 64
N_BOOT, BOOT_SEED, CI = 2000, 0, (5, 95)
OUT = os.path.join(Q.OUT_DIR, "phase24_nll")
SAMPLES = os.path.join(Q.OUT, "samples")


def load(name):
    p = os.path.join(SAMPLES, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


@torch.no_grad()
def embed(model, tok, texts):
    out = []
    for i in range(0, len(texts), BATCH):
        b = tok(texts[i:i + BATCH], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to("cuda")
        h = model(**b).last_hidden_state[:, 0].float()
        out.append(torch.nn.functional.normalize(h, dim=-1).cpu())
    return torch.cat(out)


def boot(s, r):
    rng = np.random.default_rng(BOOT_SEED)
    d = np.array(s) - np.array(r)
    g = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)]
    return [float(np.percentile(g, CI[0])), float(np.percentile(g, CI[1]))]


def main():
    from transformers import AutoModel, AutoTokenizer
    qtok = Q.load_tok()
    tok = AutoTokenizer.from_pretrained(EMB, revision=EMB_REV)
    model = AutoModel.from_pretrained(EMB, revision=EMB_REV, dtype=torch.float16).cuda().eval()
    xs = Q.prompts("screen")
    qe = embed(model, tok, xs)

    def rel(S):
        t = [qtok.decode(i[:Q.REF_TOKENS], skip_special_tokens=True) or " " for i in S["ids"]]
        return (embed(model, tok, t) * qe).sum(-1).tolist()

    base = rel(load("_base"))
    refs = {}

    def cond(src, k, s, a):
        S = load(f"{src}_{k}_s{s}_a{a}")
        if S is None:
            return None
        if k not in refs:
            refs[k] = rel(load(f"instr_{k}"))
        c = rel(S)
        return dict(steered=float(np.mean(c)), instructed=float(np.mean(refs[k])), gap=float(np.mean(c) - np.mean(refs[k])),
                    gap_ci90=boot(c, refs[k]), per_sample=c)

    trk = [Q.lkey(l) for l in Q.TRAIN_LANGS]
    R = dict(label="POST-HOC DIAGNOSTIC: relevance of the saved Phase 24 samples", model=EMB, revision=EMB_REV,
             unsteered=float(np.mean(base)),
             fw={str(a): {k: cond("fw", k, 0, a) for k in trk} for a in Q.ALPHAS},
             held_fw={Q.lkey(l): cond("fw", Q.lkey(l), 0, 0.4) for l in Q.HELD_LANGS},
             en_control={str(s): cond("fw", Q.EN_KEY, s, 0.4) for s in range(Q.N_VEC)},
             w14={k: cond("w14", k, 0, 0.4) for k in trk})
    Q.jdump(R, os.path.join(OUT, "relevance.json"))
    print("unsteered", R["unsteered"])
    for a, g in R["fw"].items():
        print(a, "median steered", np.median([v["steered"] for v in g.values()]),
              "median instructed", np.median([v["instructed"] for v in g.values()]))


if __name__ == "__main__":
    main()
