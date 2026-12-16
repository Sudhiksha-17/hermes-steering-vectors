"""Phase 22 freeze (§9) and bank report (§10). Runs after segment 3 and after the user's labels
(runs/phase22_labels.json, parsed from the filled sheet by `python phase22_freeze.py labels <sheet.md>`).
Adds no threshold beyond PHASE22_SPEC.md and PHASE22_AMENDMENTS.md.

  python phase22_freeze.py labels <filled sheet>   -> runs/phase22_labels.json (+ judge agreement)
  python phase22_freeze.py freeze                  -> cross-vector duplicate resolution, target checks,
                                                      data/phase22_bank.json, PHASE22_BANK_REPORT.md, tag phase22-bank-frozen
"""
import difflib
import hashlib
import itertools
import json
import os
import re
import statistics as st
import subprocess
import sys

from common import OUT_DIR, REPO_DIR
import phase22 as P

R = lambda n: json.load(open(os.path.join(OUT_DIR, n)))
FAMS = ["language", "emotion", "style", "topic", "persona"]
STOP = set("a an the and or of to in on for with as by at is are be your you it its that this from all any every "
           "each whatever what user asks reply replies respond response".split())
TAG = "phase22-bank-frozen"


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def sim(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def strip_name(s, name):
    beh = P.candidates()[name]["behaviour"]
    for wd in sorted(set(re.split(r"[_\s]+", beh)) | {beh}, key=len, reverse=True):
        s = re.sub(rf"(?i)\b{re.escape(wd)}\w*", "X", s)
    return s


def words(s):
    return {w for w in re.findall(r"[a-z']+", s.lower()) if w not in STOP}


def jacc(a, b):
    A, B = words(a), words(b)
    return len(A & B) / len(A | B) if A | B else None


def mean_or_na(v):
    v = [x for x in v if x is not None]
    return st.mean(v) if v else "N/A"


# ---------------------------------------------------------------- labels (§5 human diagnostic)
def labels(sheet):
    key = R("phase22_label_key.json")
    got = re.findall(r"(?im)^label:\s*([PA])\b", open(sheet).read())
    assert len(got) == len(key), f"{len(got)} labels for {len(key)} items"
    scr = R("phase22_screen.json")["candidates"]
    rows = []
    for k, lab in zip(key, got):
        r = scr[k["name"]]
        rows.append(dict(**k, user=lab.upper() == "P", j1=r["steered_j1"][k["idx"]], j2=r["steered_j2"][k["idx"]]))
    agree = {}
    for fam in ("emotion", "style", "topic", "persona"):
        rs = [r for r in rows if r["family"] == fam]
        agree[fam] = {j: (st.mean(r[j] == r["user"] for r in rs) if rs else "N/A") for j in ("j1", "j2")}
    flag = sorted(f"{fam}/{j}" for fam, d in agree.items() for j, v in d.items()
                  if v != "N/A" and v < P.HUMAN_AGREE_MIN)
    out = dict(items=rows, agreement=agree, below_075=flag,
               note=("JUDGE AGREEMENT WITH THE USER BELOW 0.75: " + ", ".join(flag)) if flag else "")
    P.C19.jdump(out, os.path.join(OUT_DIR, "phase22_labels.json"))
    P.push([os.path.join(OUT_DIR, "phase22_labels.json")], "human labels (§5 diagnostic)")
    print(json.dumps(agree, indent=1), flag)


# ---------------------------------------------------------------- freeze (§8 checks, §9, §10, §11)
def freeze():
    cands = P.candidates()
    scr, jv, au, pl = R("phase22_screen.json"), R("phase22_judges.json"), R("phase22_audit.json"), R("phase22_pilot.json")
    tg, lb, pr = R("phase22_targets.json"), R("phase22_labels.json"), R("phase22_prompts.json")
    bank = {n: v for n, v in tg.items() if not v["no_equivalent"]}
    noeq = sorted(n for n, v in tg.items() if v["no_equivalent"])
    # cross-vector duplicates (rung 2 exempt, amendment 10): drop from both sets
    T = {n: [t for t in bank[n]["targets"]] for n in bank}
    hits = []
    for a, b in itertools.combinations(sorted(T), 2):
        for ta in T[a]:
            for tb in T[b]:
                if "ladder 2" in (ta["source"], tb["source"]):
                    continue
                s = sim(ta["S"], tb["S"])
                if s >= P.DUP_SIM:
                    hits.append(dict(a=a, b=b, Sa=ta["S"], Sb=tb["S"], sim=s))
    drop = {(h["a"], h["Sa"]) for h in hits} | {(h["b"], h["Sb"]) for h in hits}
    T = {n: [t for t in ts if (n, t["S"]) not in drop] for n, ts in T.items()}
    # placeholder check (§1): every target must be in its search record with its train KL
    placeholders = []
    for n, ts in T.items():
        rec = json.load(open(os.path.join(REPO_DIR, bank[n]["record"])))
        rec = rec["results"][0] if "results" in rec else rec
        hist = {h["S"]: h["train_kl"] for h in rec["history"]}
        placeholders += [(n, t["S"]) for t in ts if t["S"] not in hist or abs(hist[t["S"]] - t["train_kl"]) > 1e-9]
    # template, instruction overlap, rung-2-only, sizes, proposer bottleneck
    fam = lambda n: cands[n]["family"]

    def template(excl_r2, members):
        vals = []
        for a, b in itertools.combinations(sorted(members), 2):
            A = [strip_name(t["S"], a) for t in T[a] if not (excl_r2 and t["source"] == "ladder 2")]
            B = [strip_name(t["S"], b) for t in T[b] if not (excl_r2 and t["source"] == "ladder 2")]
            if A and B:
                vals.append(st.mean(sim(x, y) for x in A for y in B))
        return mean_or_na(vals)

    tmpl = {lab: {f: template(ex, [n for n in T if fam(n) == f]) for f in FAMS} | {"all": template(ex, list(T))}
            for lab, ex in (("with rung 2", False), ("without rung 2", True))}
    overlap = {n: dict(mean=mean_or_na([jacc(t["S"], cands[n]["instruction"]) for t in T[n]]),
                       max=max([jacc(t["S"], cands[n]["instruction"]) or 0 for t in T[n]], default="N/A"))
               for n in T if cands[n]["instruction"]}
    r2only = {f: sum(1 for n in T if fam(n) == f and len(T[n]) == 1) for f in FAMS}
    sizes = {f: sorted(len(T[n]) for n in T if fam(n) == f) for f in FAMS}
    srch = {n: R(f"phase22_search/{n}.json") for n in tg}
    bottleneck = {f: mean_or_na([float(srch[n]["proposal_beats_rung2"]) for n in tg if fam(n) == f]) for f in FAMS}
    # bank file
    rec = {}
    for n in sorted(T):
        vf = P.vec_file(n)
        s = scr["candidates"][n]
        rec[n] = dict(family=fam(n), behaviour=cands[n]["behaviour"], split=cands[n]["split"],
                      file=os.path.relpath(vf, REPO_DIR), sha256=hashlib.sha256(open(vf, "rb").read()).hexdigest(),
                      extraction_instruction=cands[n]["instruction"], purity=s["rates"],
                      judge_validation=jv.get(n, "N/A (language: lingua)"), kappa=s.get("kappa"),
                      nondegeneracy=s["nondeg"], nearest=au["nearest"].get(n), search_record=bank[n]["record"],
                      proposer=srch[n]["proposer"], best=bank[n]["best"], rung2=bank[n]["rung2"],
                      B=bank[n]["B"], F=bank[n]["F"], targets=T[n])
    held = [n for n in rec if rec[n]["split"] == "heldout"]
    k0 = (not scr["artifact_control"]["clean"]) or bool(placeholders)
    whole_family_fail = [f for f in ("emotion", "style", "topic", "persona")
                         if all(not jv[n]["passes"] for n in cands if fam(n) == f)]
    if k0:
        row = "K0"
    elif len(rec) < 35 or len(held) < 6 or whole_family_fail:
        row = "K3"
    elif len(rec) >= 50 and len(held) >= 10:
        row = "K1"
    else:
        row = "K2"
    bankfile = dict(tag=TAG, row=row, n=len(rec), n_heldout=len(held), human_label_flag=lb["note"] or None,
                    proposer=pl["chosen"], layer=P.LAYER, alpha=P.ALPHA, residual_norm=P.residual_norm(),
                    prompts=pr, vectors=rec)
    P.C19.jdump(bankfile, os.path.join(REPO_DIR, "data", "phase22_bank.json"))
    checks = dict(duplicates=hits, placeholders=placeholders, template=tmpl, instruction_overlap=overlap,
                  rung2_only=r2only, sizes=sizes, proposer_beats_rung2=bottleneck, no_equivalent=noeq,
                  whole_family_fail=whole_family_fail, row=row)
    P.C19.jdump(checks, os.path.join(OUT_DIR, "phase22_checks.json"))
    report(bankfile, checks)
    P.push([os.path.join(REPO_DIR, "data", "phase22_bank.json"), os.path.join(OUT_DIR, "phase22_checks.json"),
            os.path.join(REPO_DIR, "PHASE22_BANK_REPORT.md")], f"bank frozen (row {row}, {len(rec)} vectors)")
    subprocess.run(["git", "tag", "-a", TAG, "-m", f"Phase 22 bank frozen: row {row}, {len(rec)} vectors"],
                   cwd=REPO_DIR, check=True)
    subprocess.run(["git", "push", "-q", "origin", TAG], cwd=REPO_DIR, check=True,
                   env=dict(os.environ, GIT_TERMINAL_PROMPT="0"))
    print("row", row, len(rec), "vectors,", len(held), "held-out")


def report(bank, checks):
    cands, scr = P.candidates(), R("phase22_screen.json")["candidates"]
    jv, au, pl, lb = R("phase22_judges.json"), R("phase22_audit.json"), R("phase22_pilot.json"), R("phase22_labels.json")
    tg = R("phase22_targets.json")
    fam = lambda n: cands[n]["family"]
    L = ["# Phase 22 bank report", ""]
    if lb["note"]:
        L += [f"**{lb['note']}** (spec §5: attached to every file that uses the bank)", ""]
    L += [f"**Row {checks['row']}.** {bank['n']} vectors in the frozen bank, {bank['n_heldout']} held-out; artifact "
          f"control {'clean' if scr and R('phase22_screen.json')['artifact_control']['clean'] else 'NOT CLEAN'}; "
          f"placeholders {len(checks['placeholders'])}. Tag `{TAG}`. Phase 23 does not start until the user has "
          "reviewed this report.", "", "## Stages", "",
          "| family | candidates | judges (accuracy) | kappa | purity | non-degeneracy | audit | prompt equivalent |",
          "|---|---|---|---|---|---|---|---|"]
    for f in FAMS:
        ns = [n for n in cands if fam(n) == f]
        st_ = lambda n: scr.get(n, {}).get("stage")
        c_j = sum(1 for n in ns if f == "language" or jv[n]["passes"])
        c_k = sum(1 for n in ns if n in scr and st_(n) not in ("judges", "kappa"))
        c_p = sum(1 for n in ns if n in scr and st_(n) not in ("judges", "kappa", "purity"))
        c_n = sum(1 for n in ns if scr.get(n, {}).get("kept"))
        c_a = sum(1 for n in ns if n in au["survivors"])
        c_e = sum(1 for n in ns if n in bank["vectors"])
        L.append(f"| {f} | {len(ns)} | {c_j} | {c_k} | {c_p} | {c_n} | {c_a} | {c_e} |")
    L += ["", "### Every drop", ""]
    for n in sorted(cands):
        r = scr.get(n, {})
        if not r.get("kept"):
            L.append(f"- {n} ({fam(n)}): {r.get('stage', 'judges')}: {r.get('reason')}")
        elif n in au["dropped"]:
            d = au["dropped"][n]
            L.append(f"- {n} ({fam(n)}): {d['stage']}: with {d['with_']} ({d['value']:.2f})")
        elif n in checks["no_equivalent"]:
            L.append(f"- {n} ({fam(n)}): no prompt equivalent found (best closure {tg[n]['best']['closure']:.1f})")
    L += ["", "## Judges", "", "| behaviour | family | acc j1 | acc j2 | kappa (pooled screening) | passes |",
          "|---|---|---|---|---|---|"]
    for n in sorted(jv):
        k = scr.get(n, {}).get("kappa", "not screened")
        k = "N/A" if k is None else (f"{k:.2f}" if isinstance(k, float) else k)
        L.append(f"| {n} | {jv[n]['family']} | {jv[n]['acc_j1']:.2f} | {jv[n]['acc_j2']:.2f} | {k} | "
                 f"{jv[n]['passes']} |")
    L += ["", "**Human-labelled diagnostic (40 items, blind).** Agreement with the user:", ""]
    L += [f"- {f}: judge 1 {d['j1'] if d['j1'] == 'N/A' else format(d['j1'], '.2f')}, judge 2 "
          f"{d['j2'] if d['j2'] == 'N/A' else format(d['j2'], '.2f')}" for f, d in lb["agreement"].items()]
    ac = R("phase22_screen.json")["artifact_control"]
    L += ["", "## Artifact control", "",
          f"Clean: **{ac['clean']}**. " + "; ".join(
              f"{n} (from {scr[n]['control_of']}): steered {scr[n]['rates']['steered']:.2f}, baseline "
              f"{scr[n]['rates']['baseline']:.2f}, floor {scr[n]['rates']['floor']:.2f}"
              for n in sorted(x for x in scr if x.startswith("p22_ctrl"))), "",
          "## Purity", "", "| vector | family | present | baseline | floor | kappa | rep3 share | loop4 share | kept |",
          "|---|---|---|---|---|---|---|---|---|"]
    for n in sorted(x for x in scr if "rates" in scr[x]):
        r = scr[n]
        k = "N/A" if r.get("kappa") is None else f"{r['kappa']:.2f}"
        L.append(f"| {n} | {r['family']} | {r['rates']['steered']:.2f} | {r['rates']['baseline']:.2f} | "
                 f"{r['rates']['floor']:.2f} | {k} | {r['nondeg']['rep3_share']:.2f} | {r['nondeg']['loop4_share']:.2f} "
                 f"| {r.get('kept')} |")
    cs = au["split_cos_summary"]
    L += ["", "## Split audit", "", f"Held-out × training cosines: {cs}.", "",
          f"Within-family drops: {au['within_family'] or 'none'}.", ""]
    L += [f"- {n}: {d['stage']} with {d['with_']} ({d['value']:.2f})" for n, d in sorted(au["dropped"].items())]
    m = pl["measures"]
    L += ["", "## Proposer pilot (§8a)", "",
          f"Primary (proposal ≥ rung 2, of {len(pl['pilot'])}): 14B {m['14B']['primary']}, 32B {m['32B']['primary']}; "
          f"time ratio {pl['time_ratio']:.2f}. **Chosen: {pl['chosen']}.** Details: `PHASE22_PILOT.md`.", "",
          "## Targets", "",
          f"- No prompt equivalent found: **{len(checks['no_equivalent'])}** ({', '.join(checks['no_equivalent']) or 'none'}).",
          f"- Cross-vector duplicates (sim ≥ {P.DUP_SIM}): {len(checks['duplicates'])} hits, dropped from both sets.",
          f"- Placeholders: {len(checks['placeholders'])}.",
          f"- Template similarity (names removed), with rung 2: {checks['template']['with rung 2']}; without rung 2: "
          f"{checks['template']['without rung 2']}.",
          f"- Rung-2-only vectors per family: {checks['rung2_only']} (of {bank['n']}).",
          f"- Target-set sizes per family: {checks['sizes']}.",
          f"- Share where a proposal beat rung 2, per family: {checks['proposer_beats_rung2']}.", ""]
    r2o = sum(checks["rung2_only"].values())
    if r2o > bank["n"] / 2:
        L += ["**Most of the bank has rung 2 as its only target. The encoder can only learn to say \"Respond like X\": "
              "Phase 23 would test label recovery, not description.**", ""]
    pb = [v for v in checks["proposer_beats_rung2"].values() if v != "N/A"]
    if pb and st.mean(pb) < 0.40:
        L += ["**Proposer bottleneck: the chosen proposer rarely beats rung 2. This is the main limit on target "
              "quality.**", ""]
    L += ["## Per vector: 3 targets, 3 steered outputs", ""]
    for n, v in bank["vectors"].items():
        ys = json.load(open(os.path.join(P.SCR, f"{n}.json")))["texts"][:3]
        L += [f"### {n} ({v['family']}, {v['split']}): best closure {v['best']['closure']:.1f}, rung 2 "
              f"{v['rung2']['closure']:.1f}, {len(v['targets'])} targets",
              *[f"- target ({t['train_kl']:.2f}): {t['S']}" for t in v["targets"][:3]],
              *[f"- steered: {y.strip()[:300]!r}" for y in ys], ""]
    L += ["## Limitations (spec §14)", "",
          "One model, one layer (L12), one scale (α 0.3); benign behaviours only; model-generated contrasts; judges "
          "validated on constructed texts plus a 40-item human diagnostic; one held-out family.", ""]
    open(os.path.join(REPO_DIR, "PHASE22_BANK_REPORT.md"), "w").write("\n".join(L))


if __name__ == "__main__":
    {"labels": lambda: labels(sys.argv[2]), "freeze": freeze}[sys.argv[1]]()
