"""Gate B report tables (amendment 3): prints markdown sections used in PHASE22V2_GATE_B.md, and writes
runs/phase22v2_gateB.json (the gate's summary record)."""
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import phase22v2 as V

GB = os.path.join(V.OUT, "phase22v2_gateB")
J = lambda n: json.load(open(os.path.join(GB, n))) if os.path.exists(os.path.join(GB, n)) else None
ALL = list(V.CANDS)
CTRLS = [f"ctrl_writer{i}" for i in range(5)] + [f"ctrl_shuffle{i}" for i in range(5)]
FAMS = ("language", "emotion", "style", "topic", "persona")
short = lambda k: k.replace("p22_", "")


def axb_scores():
    out = {}
    for j in ("phi4", "q32"):
        for task in ("rel", "flu"):
            p = os.path.join(GB, "relv2", f"{j}_{task}.json")
            if os.path.exists(p):
                out[(j, task)] = json.load(open(p))
    return out


def main():
    G1, G2, G4, AU, JU = J("g1.json"), J("g2.json"), J("g4.json"), J("audit.json"), J("judge.json")
    V2 = G2["vectors"]
    L = []
    # counts per family
    L += ["| family | candidates | G1 | G2 | G2 (alt bar) | G1 and G2 | G4 (of read) | after audit |", "|---|---|---|---|---|---|---|---|"]
    tot = dict(n=0, g1=0, g2=0, g2a=0, both=0, g4=0, fin=0)
    for f in FAMS:
        ks = [k for k in ALL if V.CANDS[k]["family"] == f]
        g1 = sum(G1[k]["g1"] for k in ks)
        g2 = sum(V2[k]["g2"] for k in ks)
        g2a = sum(V2[k]["g2_alt"] for k in ks)
        both = [k for k in ks if G1[k]["g1"] and V2[k]["g2"]]
        g4 = sum(G4["vectors"][k]["g4"] for k in both)
        fin = len([k for k in AU["final"] if k in ks])
        L.append(f"| {f} | {len(ks)} | {g1} | {g2} | {g2a} | {len(both)} | {g4} of {len(both)} | {fin} |")
        for a, b in (("n", len(ks)), ("g1", g1), ("g2", g2), ("g2a", g2a), ("both", len(both)), ("g4", g4), ("fin", fin)):
            tot[a] += b
    L.append(f"| **total** | {tot['n']} | {tot['g1']} | {tot['g2']} | {tot['g2a']} | {tot['both']} | {tot['g4']} of "
             f"{tot['both']} | {tot['fin']} |")
    print("\n".join(L))
    print("\nG1 failures by check:", {c: sum(not G1[k]["checks"].get(c, True) for k in ALL)
                                     for c in ("nll_ok", "nondeg", "lingua_ok", "script_ok")})
    print("G1 borderline:", [short(k) for k in ALL if G1[k]["borderline"]])
    print("G1 NLL gap median/IQR:", np.percentile([G1[k]["nll_gap"] for k in ALL], [25, 50, 75]).round(2),
          "ref nll median", np.median([G1[k]["nll_ref"] for k in ALL]).round(2), "steered", np.median([G1[k]["nll"] for k in ALL]).round(2))
    # G2
    sp = np.array(list(G2["seed_pair"].values()))
    print(f"\nseed-pair reference {G2['reference']:.3f} CI {G2['reference_ci90']}; alt {G2['reference_alt']:.3f}; seed-pair "
          f"pct5/50/95 {np.percentile(sp, [5, 50, 95]).round(3)}")
    nnD = [V2[k]["neighbours"][G2["nearest"][k][0][0]]["D"] for k in ALL]
    print("nearest-neighbour D pct5/50/95", np.percentile(nnD, [5, 50, 95]).round(3), "D_random mean median",
          np.median([V2[k]["D_random"]["mean"] for k in ALL]).round(3), "D_random min median",
          np.median([V2[k]["D_random"]["min"] for k in ALL]).round(3))
    print("cos(A,B) median", np.median([V2[k]["cos_AB"] for k in ALL]).round(2), "D(bank||A) median",
          np.median([V2[k]["D_bank_A"] for k in ALL]).round(3))
    print("nearest cos median", np.median([G2["nearest"][k][0][1] for k in ALL]).round(3))
    print("mutual pairs:", len(G2["mutual"]), "alt:", len(G2["mutual_alt"]))
    g2b = [short(k) for k in ALL if V2[k]["borderline"]]
    print("G2 borderline vectors (any neighbour interval crosses):", len(g2b))
    print("G2 pass:", [short(k) for k in ALL if V2[k]["g2"]])
    print("G1&G2alt:", [short(k) for k in ALL if G1[k]["g1"] and V2[k]["g2_alt"]])
    # controls
    print("\ncontrols:", {c: dict(g1=G1[c]["g1"], g2=V2[c]["g2"], g2_alt=V2[c]["g2_alt"],
                                  old_purity=JU[c]["old_purity_passes"] if JU and c in JU else None,
                                  maxp=(round(JU[c]["max_present"], 2), JU[c]["max_present_label"]) if JU and c in JU else None)
                          for c in CTRLS})
    # survivors table
    S = axb_scores()

    def m(prefix, n, task):
        vals = []
        for j in ("phi4", "q32"):
            d = S.get((j, task))
            if not d:
                return None
            vals.append([d[f"{prefix}|{i}"]["rating"] for i in range(n) if f"{prefix}|{i}" in d])
        if not all(vals) or len(vals[0]) != n:
            return None
        return st.mean(st.mean(x) for x in zip(*vals))

    def z(prefix, n, task):
        zs = []
        for j in ("phi4", "q32"):
            d = S.get((j, task))
            if not d:
                return None
            allv = np.array([v["rating"] for v in d.values()])
            mu, sd = allv.mean(), allv.std()
            v = [d[f"{prefix}|{i}"]["rating"] for i in range(n) if f"{prefix}|{i}" in d]
            if len(v) != n:
                return None
            zs.append((np.mean(v) - mu) / sd)
        return float(np.mean(zs))
    rows = {}
    for k in ALL + CTRLS:
        r = dict(g1=G1[k]["g1"], g2=V2[k]["g2"], nll_gap=G1[k]["nll_gap"], D_random=V2[k]["D_random"]["mean"])
        if JU and k in JU and k in ALL:
            r.update({x: JU[k].get(x) for x in ("present", "baseline", "floor", "instructed_present", "memorisation",
                                                 "spec_own", "spec_top_other", "spec_top_other_share")})
        r["rel"], r["rel_ref"] = m(f"s_{k}", 128, "rel"), (m(f"i_{k}", 128, "rel") if k in ALL else m("i_base", 128, "rel"))
        r["rel_z"], r["rel_ref_z"] = z(f"s_{k}", 128, "rel"), (z(f"i_{k}", 128, "rel") if k in ALL else None)
        r["flu"] = m(f"s_{k}", 128, "flu") if not V.is_lang(k) else None
        r["flu_ref"] = m(f"i_{k}", 128, "flu") if k in ALL and not V.is_lang(k) else None
        rows[k] = r
    print("\nbase rel", m("s_base", 128, "rel"), "i_base rel", m("i_base", 128, "rel"), "base flu", m("s_base", 128, "flu"))
    rec = dict(counts=tot, row=AU["row"], fallback=AU["fallback"], final=AU["final"], reference=G2["reference"],
               reference_ci90=G2["reference_ci90"], reference_alt=G2["reference_alt"], mutual=G2["mutual"],
               g4=G4, audit=AU, per_vector=rows)
    json.dump(rec, open(os.path.join(V.OUT, "phase22v2_gateB.json"), "w"), indent=1)
    # per-vector table
    T = ["| vector | family | G1 | NLL gap | G2 | phi-4 present / base / floor | 3B-instr present | spec own (top other) | "
         "relevance steered / instr (z) | fluency steered / instr | mem | D vs random |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fm = lambda x, p=2: "N/A" if x is None else f"{x:.{p}f}"
    for k in ALL:
        r = rows[k]
        so = f"{fm(r.get('spec_own'))} ({short(r['spec_top_other'])} {fm(r.get('spec_top_other_share'))})" \
            if r.get("spec_own") is not None else "n/a"
        T.append(f"| {short(k)} | {V.CANDS[k]['family']} | {'✓' if r['g1'] else '✗'} | {r['nll_gap']:+.2f} | "
                 f"{'✓' if r['g2'] else '✗'} | {fm(r.get('present'))} / {fm(r.get('baseline'))} / {fm(r.get('floor'))} | "
                 f"{fm(r.get('instructed_present'))} | {so} | {fm(r['rel'])} / {fm(r['rel_ref'])} "
                 f"({fm(r['rel_z'])} / {fm(r['rel_ref_z'])}) | {fm(r['flu'])} / {fm(r['flu_ref'])} | "
                 f"{fm(r.get('memorisation'))} | {r['D_random']:.2f} |")
    open(os.path.join(GB, "per_vector_table.md"), "w").write("\n".join(T))
    # mutual pairs list
    open(os.path.join(GB, "mutual_pairs.md"), "w").write("\n".join(
        f"- {short(x['pair'][0])} ↔ {short(x['pair'][1])}: D {x['D'][0]:.3f} / {x['D'][1]:.3f}; kept {short(x['keep'])}"
        for x in sorted(G2["mutual"], key=lambda x: max(x["D"]))))
    print("\nwrote per_vector_table.md, mutual_pairs.md, runs/phase22v2_gateB.json")


if __name__ == "__main__":
    main()
