"""Phase 22d POST-HOC coherence check (exploratory; not part of the pre-registered rules; see DISCLOSURES).
Per-token NLL of every arm C sample under the UNSTEERED subject model (Qwen2.5-3B-Instruct, text alone, no prompt or
template). Word salad that rep3 / loop4 cannot see shows up as high NLL. References: unsteered baseline samples;
arm A texts (behaviour text written under the instruction, both writers); per-language references = arm C language
samples at L12 a0.3 (judged coherent by eye). Output runs/phase22d_coherence.json: per condition median and mean NLL."""
import glob
import json
import os
import statistics as st

import torch

import phase22d as D
from common import OUT_DIR, load_model

BATCH = 32


@torch.no_grad()
def nll(model, tok, texts):
    out = []
    for i in range(0, len(texts), BATCH):
        ids = [tok.encode(t, add_special_tokens=False)[:160] for t in texts[i:i + BATCH]]
        n = max(len(x) for x in ids)
        x = torch.full((len(ids), n), tok.pad_token_id or 0, dtype=torch.long)
        m = torch.zeros(len(ids), n, dtype=torch.long)
        for j, s in enumerate(ids):
            x[j, :len(s)] = torch.tensor(s, dtype=torch.long)
            m[j, :len(s)] = 1
        x, m = x.cuda(), m.cuda()
        lp = torch.log_softmax(model(input_ids=x, attention_mask=m).logits[:, :-1].float(), -1)
        tl = -lp.gather(-1, x[:, 1:, None]).squeeze(-1) * m[:, 1:]
        cnt = m[:, 1:].sum(1)
        out += [float(a / c) if c > 0 else float("nan") for a, c in zip(tl.sum(1), cnt)]
    return out


def main():
    model, tok = load_model(D.WRITERS["3B"])
    R = {"conditions": {}, "references": {}}
    for p in sorted(glob.glob(os.path.join(D.SDIR, "*.json"))):
        S = json.load(open(p))
        v = [x for x in nll(model, tok, [t for t in S["texts"] if t.strip()]) if x == x]
        R["conditions"][S["cond"]] = dict(median=st.median(v), mean=st.mean(v))
    T = json.load(open(os.path.join(OUT_DIR, "phase22d_texts.json")))
    for w in D.WRITERS:
        for k, texts in T[w].items():
            v = [x for x in nll(model, tok, [t for t in texts if t.strip()]) if x == x]
            R["references"][f"armA|{w}|{k}"] = dict(median=st.median(v), mean=st.mean(v))
    json.dump(R, open(os.path.join(OUT_DIR, "phase22d_coherence.json"), "w"), indent=1)
    print("wrote runs/phase22d_coherence.json", len(R["conditions"]), "conditions")


if __name__ == "__main__":
    main()
