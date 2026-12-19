"""Phase 24 review (PHASE24_REVIEW.md): rebuild the screening measures that the saved records support.

Read-only, CPU only, no model. Inputs: runs/phase24/samples/*.json (the saved screening samples),
runs/phase24/train_vectors.json, vectors/p24/*.pt, runs/phase23a/texts/*.json, runs/phase24_run.log.

What the saved records support: presence (lingua on the saved texts), script purity, rep3/loop4 non-degeneracy
(on the saved token ids), seed-agreement cosine (from the saved vectors), the 14B kept counts.
What they do NOT support: the median NLL half of the coherence check and the cross-scored divergence D, which need
the 7B and were held only in memory by the crashed stage (screen.json was never written). Those are N/A here.

Writes runs/phase24/screen_rebuilt.json. The markdown is written by hand from it (PHASE24_REVIEW.md).
"""
import json
import os
import statistics as st
from collections import Counter

import torch

import phase22 as P
import pipeline_24 as Q

S_DIR = os.path.join(Q.OUT, "samples")
OUT = os.path.join(Q.OUT, "screen_rebuilt.json")
FAMILY = {"French": "Romance", "Spanish": "Romance", "Italian": "Romance", "Romanian": "Romance",
          "Portuguese": "Romance", "German": "Germanic", "Swedish": "Germanic", "Danish": "Germanic",
          "Norwegian": "Germanic", "Dutch": "Germanic", "Russian": "Slavic", "Polish": "Slavic", "Czech": "Slavic",
          "Ukrainian": "Slavic", "Finnish": "Uralic", "Hungarian": "Uralic", "Turkish": "Turkic",
          "Chinese": "Sino-Tibetan", "Japanese": "Japonic", "Korean": "Koreanic", "Vietnamese": "Austroasiatic",
          "Thai": "Kra-Dai", "Arabic": "Semitic", "Hebrew": "Semitic", "Indonesian": "Austronesian",
          "Malay": "Austronesian", "Tagalog": "Austronesian", "Greek": "Hellenic", "Hindi": "Indo-Aryan",
          "Bengali": "Indo-Aryan"}


def load(name):
    p = os.path.join(S_DIR, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def measures(k, S, ref, base):
    """screen_one without the NLL half (no model)."""
    tgt = "ENGLISH" if k == Q.EN_KEY else Q.NAME[k].upper()
    labs = [Q.label(t) for t in S["texts"]]
    nd = P.nondegeneracy(S["ids"])
    r = dict(presence=float(st.mean(x == tgt for x in labs)),
             presence_instructed=float(st.mean(Q.label(t) == tgt for t in ref["texts"])),
             presence_base=float(st.mean(Q.label(t) == tgt for t in base["texts"])),
             top_labels=Counter(labs).most_common(3), rep3_share=nd["rep3_share"], loop4_share=nd["loop4_share"],
             nondeg=nd["passes"], nll=None, nll_ref=None, nll_gap=None, coherence_ok=None)
    r["presence_ok"] = r["presence"] >= Q.PRESENT_MIN
    sc = Q.SCRIPT.get(Q.NAME.get(k))
    if sc:
        r["script"], r["script_instructed"] = Q.script_purity(sc, S["texts"]), Q.script_purity(sc, ref["texts"])
        r["script_ok"] = r["script"] >= r["script_instructed"] - Q.SCRIPT_MARGIN
    else:
        r["script"] = r["script_instructed"] = None
        r["script_ok"] = True
    r["passes_without_nll"] = r["presence_ok"] and r["script_ok"] and r["nondeg"]
    return r


def cos(src, k):
    try:
        return float(Q.unit(src, k, 0) @ Q.unit(src, k, 1))
    except FileNotFoundError:
        return None


def main():
    base = load("_base")
    refs = {k: load(f"instr_{k}") for k in Q.KEYS + [Q.EN_KEY]}
    trk = [Q.lkey(l) for l in Q.TRAIN_LANGS]
    hek = [Q.lkey(l) for l in Q.HELD_LANGS]
    R = dict(note="rebuilt from saved samples; NLL and D not in the records (N/A)", alpha_grid={}, held_fw={},
             en_control={}, w14={}, w14_s1={}, seed_cos={"fw": {}, "w14": {}}, kept_14b={}, family=FAMILY)
    for a in Q.ALPHAS:
        R["alpha_grid"][str(a)] = {k: measures(k, S, refs[k], base) if (S := load(f"fw_{k}_s0_a{a}")) else None
                                   for k in trk}
    for k in hek:
        S = load(f"fw_{k}_s0_a0.4")
        R["held_fw"][k] = measures(k, S, refs[k], base) if S else None
    for s in range(Q.N_VEC):
        S = load(f"fw_{Q.EN_KEY}_s{s}_a0.4")
        R["en_control"][str(s)] = measures(Q.EN_KEY, S, refs[Q.EN_KEY], base) if S else None
    for k in trk:
        for s, tgt in ((0, R["w14"]), (1, R["w14_s1"])):
            S = load(f"w14_{k}_s{s}_a0.4")
            tgt[k] = measures(k, S, refs[k], base) if S else None
        R["seed_cos"]["fw"][k], R["seed_cos"]["w14"][k] = cos("fw", k), cos("w14", k)
    for k in Q.KEYS:
        p = os.path.join(Q.OUT_DIR, "phase23a", "texts", f"{k}.json")
        if not os.path.exists(p):
            R["kept_14b"][k] = dict(n=0, kept=0, note="no Phase 23a texts")
            continue
        xs = json.load(open(p))["positives"]
        labs = [Q.label(t) for t in xs]
        kept = sum(x == Q.NAME[k].upper() for x in labs)
        R["kept_14b"][k] = dict(n=len(xs), kept=kept, n_sub=int(Q.SUB_FRAC * kept), top=Counter(labs).most_common(3))
    Q.jdump(R, OUT)
    return R


def tables(R):
    """Markdown tables for PHASE24_REVIEW.md (runs/phase24/review_tables.md)."""
    F, L = R["family"], []
    f = lambda x: "—" if x is None else f"{x:.2f}"  # noqa: E731
    sp = lambda r: "n.a." if r["script"] is None else f(r["script"])  # noqa: E731
    si = lambda r: "n.a." if r["script_instructed"] is None else f(r["script_instructed"])  # noqa: E731

    def cell(r):
        s = "—" if r["script"] is None else ("✓" if r["script_ok"] else "✗")
        return (f"{f(r['presence'])} {'✓' if r['presence_ok'] else '✗'} / {sp(r)} {s} / "
                f"{'✓' if r['nondeg'] else '✗'}")
    L += ["### Training candidates, FineWeb-2 seed-0 vector", "",
          "Cell: presence share ✓/✗ (≥ 0.50) / script purity ✓/✗ (≥ instructed − 0.05; n.a. for Latin script) / "
          "rep3+loop4 non-degeneracy ✓/✗. The NLL half of coherence is not in the records for any cell.", "",
          "| language | script | family | α 0.4 | α 0.6 | α 0.8 | instructed presence | instructed script |",
          "|---|---|---|---|---|---|---|---|"]
    for l in Q.TRAIN_LANGS:
        rs = [R["alpha_grid"][a][Q.lkey(l)] for a in ("0.4", "0.6", "0.8")]
        L.append(f"| {l} | {Q.SCRIPT.get(l, 'latin')} | {F[l]} | " + " | ".join(cell(r) for r in rs)
                 + f" | {f(rs[0]['presence_instructed'])} | {si(rs[0])} |")
    L.append("")
    for a, logged in (("0.4", 1), ("0.6", 1), ("0.8", 0)):
        g = R["alpha_grid"][a].values()
        L.append(f"- α {a}: presence fails {sum(not r['presence_ok'] for r in g)}, script fails "
                 f"{sum(not r['script_ok'] for r in g)}, non-degeneracy fails {sum(not r['nondeg'] for r in g)}; "
                 f"pass all three non-NLL checks: {sum(r['passes_without_nll'] for r in g)} of 24; full passes in "
                 f"the log: {logged}.")
    L += ["", "### Held-out languages, FineWeb-2 seed 0, α 0.4", "",
          "| language | script | family | α 0.4 | instructed presence | instructed script |", "|---|---|---|---|---|---|"]
    for l in Q.HELD_LANGS:
        r = R["held_fw"][Q.lkey(l)]
        L.append(f"| {l} | {Q.SCRIPT.get(l, 'latin')} | {F[l]} | {cell(r)} | {f(r['presence_instructed'])} | {si(r)} |")
    L += ["", "### 14B-text vectors, seed 0, α 0.4 (training candidates)", "",
          "| language | presence | script (instructed) | non-degenerate | non-NLL checks | 14B positives kept of 64 |",
          "|---|---|---|---|---|---|"]
    for l in Q.TRAIN_LANGS:
        k = Q.lkey(l)
        r, kc = R["w14"][k], R["kept_14b"][k]
        if r is None:
            L.append(f"| {l} | — | — | — | not built (no Phase 23a texts) | 0 |")
            continue
        L.append(f"| {l} | {f(r['presence'])} | {sp(r) if r['script'] is None else sp(r) + ' (' + si(r) + ')'} | "
                 f"{'✓' if r['nondeg'] else '✗'} | {'pass' if r['passes_without_nll'] else 'fail'} | {kc['kept']} |")
    L += ["", "### Seed agreement: cosine(seed 0, seed 1) of the saved unit vectors", "",
          "| language | FineWeb-2 | 14B |", "|---|---|---|"]
    for l in Q.TRAIN_LANGS:
        k = Q.lkey(l)
        L.append(f"| {l} | {f(R['seed_cos']['fw'][k])} | {f(R['seed_cos']['w14'][k])} |")
    L += ["", "### Web-style control: 5 English FineWeb vectors, α 0.4", "",
          "| seed | English share | unsteered | instructed | rep3 / loop4 | top labels |", "|---|---|---|---|---|---|"]
    for s, r in R["en_control"].items():
        L.append(f"| {s} | {f(r['presence'])} | {f(r['presence_base'])} | {f(r['presence_instructed'])} | "
                 f"{f(r['rep3_share'])} / {f(r['loop4_share'])} | "
                 + ", ".join(f"{a} {b}" for a, b in r["top_labels"]) + " |")
    L += ["", "### 14B positives kept by the lingua filter, held-out languages", ""]
    for l in Q.HELD_LANGS:
        kc = R["kept_14b"][Q.lkey(l)]
        L.append(f"- {l}: {kc['kept']} of {kc['n']} kept (80% subset = {kc['n_sub']}); top labels {kc['top']}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    R = main()
    open(os.path.join(Q.OUT, "review_tables.md"), "w").write(tables(R))
    for a, g in R["alpha_grid"].items():
        print(a, "pass without NLL:", sum(r["passes_without_nll"] for r in g.values() if r), "of", len(g))
    print("written", OUT)
