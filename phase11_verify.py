"""Phase 11 null verification (no new vectors saved, no screening). Three checks on the paired-translation build:

1. Encoding symmetry: the English original and its translation are re-encoded through the same path (same ctxs[i] =
   chat_ids(tok, prompt_i, NEUTRAL_SYSTEM), same tok.encode(text, add_special_tokens=False)). Prints one pair's exact
   token sequences, asserts context identity for every pair, and recomputes one saved paired vector from this path.
2. Pairing integrity: 3 pairs side by side, plus a shift test over all kept pairs: overlap of untranslatable tokens
   (numbers, ASCII identifiers/names) and length correlation, matched index vs off-by-one.
3. Split-half reliability of the UNPAIRED vectors (same procedure and seed as the paired one), alongside the paired
   values recomputed, a size-matched paired version (128 pairs), and the noise ceiling for cos(paired, unpaired).

Output: runs/phase11_paired_20261204/verify.json and verify.md.
"""
import json
import random
import re
import statistics as st

import torch

import phase11_paired as M
from common import NEUTRAL_SYSTEM, VEC_DIR, chat_ids, load_model, wildchat_prompts

RUN = "phase11_paired_20261204"
LAYERS = M.LAYERS
N_SPLITS = 50                       # random half splits for the distribution (seed 0 = the build's own split)
SIZE_MATCH_N = 128                  # unpaired contrast set size
CHECK1_LANG, CHECK2 = "japanese", [("french", 0), ("japanese", 1), ("korean", 2)]
OUT = f"{M.OUT_DIR}/{RUN}"


def kept_sets():
    """The exact pair_indices each saved paired vector was built on."""
    return {n: torch.load(f"{VEC_DIR}/{n}_p11pair_L18.pt")["pair_indices"] for n in M.LANGS}


def split_cos(A_sum, A_n, B_sum, B_n, idx, seed):
    sh = list(idx)
    random.Random(seed).shuffle(sh)
    h1, h2 = sh[:len(sh) // 2], sh[len(sh) // 2:]
    r1 = M.subset_mean(A_sum, A_n, h1) - M.subset_mean(B_sum, B_n, h1)
    r2 = M.subset_mean(A_sum, A_n, h2) - M.subset_mean(B_sum, B_n, h2)
    return [M.cos(r1[k], r2[k]) for k in range(len(LAYERS))]


def split_stats(A_sum, A_n, B_sum, B_n, idx):
    per = [split_cos(A_sum, A_n, B_sum, B_n, idx, s) for s in range(N_SPLITS)]
    return {L: dict(seed0=per[0][k], mean=st.mean(p[k] for p in per), min=min(p[k] for p in per),
                    max=max(p[k] for p in per)) for k, L in enumerate(LAYERS)}


TOKRX = re.compile(r"\d+(?:[.,]\d+)*|[A-Za-z_][A-Za-z0-9_]{2,}")


def anchors(t):
    return set(TOKRX.findall(t))


def jacc(a, b):
    return len(a & b) / len(a | b) if (a | b) else None


def main():
    orig = json.load(open(f"{OUT}/originals.json"))
    trs = {n: json.load(open(f"{OUT}/translation_{n}.json")) for n in M.LANGS}
    kept = kept_sets()
    model, tok = load_model(M.SUBJECT)
    prompts = wildchat_prompts("train", M.N_PAIRS, M.PAIR_OFFSET)
    assert prompts == orig["prompts"], "prompt list differs from the one saved with the originals"
    ctxs = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in prompts]
    enc = lambda ts: [tok.encode(t, add_special_tokens=False) for t in ts]
    res, md = {}, ["# Phase 11 null verification (`phase11_verify.py`)", ""]

    # ------------------------------------------------------------ check 1
    # Code path: stage_build step 5 calls reply_sums(model, ctxs, enc(orig["texts"])) and
    # reply_sums(model, ctxs, enc(d["texts"])) with the SAME ctxs list; reply_sums feeds ctxs[i] + y_i.
    i = kept[CHECK1_LANG][0]
    E_ids, T_ids = enc([orig["texts"][i]])[0], enc([trs[CHECK1_LANG]["texts"][i]])[0]
    sys_block = tok.apply_chat_template([{"role": "system", "content": ""}], tokenize=False)
    special = set(tok.all_special_ids)
    c1 = dict(pair_index=i, context_ids=ctxs[i], context_text=tok.decode(ctxs[i]),
              english_response_ids=E_ids, translation_response_ids=T_ids,
              english_full_tokens=tok.convert_ids_to_tokens(ctxs[i] + E_ids),
              translation_full_tokens=tok.convert_ids_to_tokens(ctxs[i] + T_ids),
              special_ids_in_english_response=[x for x in E_ids if x in special],
              special_ids_in_translation_response=[x for x in T_ids if x in special])
    # every pair: context identical by construction (same list element); check no translation instruction anywhere
    bad_ctx = [k for k, c in enumerate(ctxs) if "translat" in tok.decode(c).lower() and "translat" not in prompts[k].lower()]
    roundtrip = {"english": st.mean(tok.decode(e) == t for e, t in zip(enc(orig["texts"]), orig["texts"]))}
    for n in M.LANGS:
        roundtrip[n] = st.mean(tok.decode(e) == t for e, t in zip(enc(trs[n]["texts"]), trs[n]["texts"]))
    c1.update(contexts_with_translation_text_not_from_user=bad_ctx, decode_encode_roundtrip_exact=roundtrip,
              system_block_template=sys_block)
    # recompute one saved paired vector through exactly this path
    E_sum, E_n = M.reply_sums(model, ctxs, enc(orig["texts"]), LAYERS)
    sums = {}
    for n in M.LANGS:
        sums[n] = M.reply_sums(model, ctxs, enc(trs[n]["texts"]), LAYERS)
    recompute = {}
    for n in M.LANGS:
        raw = M.subset_mean(*sums[n], kept[n]) - M.subset_mean(E_sum, E_n, kept[n])
        recompute[n] = {L: M.cos(raw[k], torch.load(f"{VEC_DIR}/{n}_p11pair_L{L}.pt")["unit"].float())
                        for k, L in enumerate(LAYERS)}
    c1["recompute_vs_saved_paired"] = recompute
    res["check1"] = c1
    md += ["## 1. Encoding symmetry", "",
           f"Pair index {i} ({CHECK1_LANG}). Both sides are fed as `ctxs[{i}] + response`, where `ctxs[{i}]` is the "
           "same list object for both (`chat_ids(tok, prompt, NEUTRAL_SYSTEM)`, NEUTRAL_SYSTEM = \"\").", "",
           "Context (shared), decoded:", "", "~~~~", tok.decode(ctxs[i]), "~~~~", "",
           f"Context token ids ({len(ctxs[i])}): `{ctxs[i]}`", "",
           f"English response ids ({len(E_ids)}): `{E_ids}`", "",
           f"Translation response ids ({len(T_ids)}): `{T_ids}`", "",
           "English side, full sequence as tokens:", "", "~~~~", " ".join(c1["english_full_tokens"]), "~~~~", "",
           "Translation side, full sequence as tokens:", "", "~~~~", " ".join(c1["translation_full_tokens"]), "~~~~", "",
           f"Special tokens inside the responses: English {c1['special_ids_in_english_response']}, translation "
           f"{c1['special_ids_in_translation_response']}.", "",
           f"Contexts containing translation text not from the user prompt: {bad_ctx or 'none'} (of {len(ctxs)}).", "",
           f"decode(encode(text)) == text: { {k: round(v, 3) for k, v in roundtrip.items()} }", "",
           "Recomputed paired vector vs saved `vectors/<lang>_p11pair_L*.pt` (cosine):", "",
           "| lang | " + " | ".join(f"L{L}" for L in LAYERS) + " |", "|---|" + "---|" * len(LAYERS)]
    md += [f"| {n} | " + " | ".join(f"{recompute[n][L]:.5f}" for L in LAYERS) + " |" for n in M.LANGS]

    # ------------------------------------------------------------ check 2
    md += ["", "## 2. Pairing integrity", ""]
    c2 = {"examples": [], "shift_test": {}}
    for n, j in CHECK2:
        k = kept[n][len(kept[n]) * (j + 1) // 4]
        c2["examples"].append(dict(lang=n, index=k, prompt=prompts[k], english=orig["texts"][k],
                                   translation=trs[n]["texts"][k]))
        md += [f"### {n}, pair index {k}", "", f"**User prompt:** {prompts[k][:300]!r}", "",
               "| English original | Translation |", "|---|---|",
               f"| {orig['texts'][k].replace(chr(10), ' ').replace('|', '/')[:600]} | "
               f"{trs[n]['texts'][k].replace(chr(10), ' ').replace('|', '/')[:600]} |", ""]
    md += ["Shift test over each language's kept pairs: anchor tokens (numbers, ASCII identifiers/names ≥ 3 chars, "
           "which the translator was told to keep) Jaccard overlap, and Pearson correlation of character lengths, "
           "for the matched index vs index ± 1 (within the kept set, in index order).", "",
           "| lang | n | anchor Jaccard matched | shifted −1 | shifted +1 | length r matched | shifted −1 | shifted +1 | "
           "best-match = own index |", "|---|---|---|---|---|---|---|---|---|"]
    for n in M.LANGS:
        ks = kept[n]
        A = {k: anchors(orig["texts"][k]) for k in ks}
        B = {k: anchors(trs[n]["texts"][k]) for k in ks}

        def mj(off):
            v = [jacc(A[ks[a]], B[ks[(a + off) % len(ks)]]) for a in range(len(ks))]
            v = [x for x in v if x is not None]
            return st.mean(v)

        def lr(off):
            x = [len(orig["texts"][ks[a]]) for a in range(len(ks))]
            y = [len(trs[n]["texts"][ks[(a + off) % len(ks)]]) for a in range(len(ks))]
            return st.correlation(x, y)
        # for each translation with anchors, is its own original the best anchor match among all kept originals?
        own = []
        for k in ks:
            if not B[k]:
                continue
            scores = {o: jacc(A[o], B[k]) or 0 for o in ks}
            best = max(scores.values())
            own.append(scores[k] == best and best > 0)
        row = dict(n=len(ks), jacc_matched=mj(0), jacc_minus1=mj(-1), jacc_plus1=mj(1), len_r_matched=lr(0),
                   len_r_minus1=lr(-1), len_r_plus1=lr(1), best_match_own=st.mean(own) if own else None,
                   n_with_anchors=len(own))
        c2["shift_test"][n] = row
        md.append(f"| {n} | {row['n']} | {row['jacc_matched']:.3f} | {row['jacc_minus1']:.3f} | {row['jacc_plus1']:.3f} | "
                  f"{row['len_r_matched']:.3f} | {row['len_r_minus1']:.3f} | {row['len_r_plus1']:.3f} | "
                  f"{row['best_match_own']:.0%} of {row['n_with_anchors']} |")
    res["check2"] = c2

    # ------------------------------------------------------------ check 3
    src0 = torch.load(f"{VEC_DIR}/french_L18.pt")
    c_prompts, neg_t = src0["contrast_prompts"], src0["neg_responses"]
    c_ctxs = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in c_prompts]
    N_sum, N_n = M.reply_sums(model, c_ctxs, enc(neg_t), LAYERS)
    allidx = list(range(len(c_prompts)))
    c3 = {}
    for n in M.LANGS:
        s = torch.load(f"{VEC_DIR}/{n}_L{M.UNPAIRED_SOURCE_LAYER[n]}.pt")
        assert s["contrast_prompts"] == c_prompts and s["neg_responses"] == neg_t
        P_sum, P_n = M.reply_sums(model, c_ctxs, enc(s["pos_responses"]), LAYERS)
        raw_u = M.subset_mean(P_sum, P_n, allidx) - M.subset_mean(N_sum, N_n, allidx)
        raw_p = M.subset_mean(*sums[n], kept[n]) - M.subset_mean(E_sum, E_n, kept[n])
        sub = sorted(random.Random(1).sample(kept[n], min(SIZE_MATCH_N, len(kept[n]))))
        c3[n] = dict(
            n_unpaired=len(allidx), n_paired=len(kept[n]),
            unpaired=split_stats(P_sum, P_n, N_sum, N_n, allidx),
            paired=split_stats(*sums[n], E_sum, E_n, kept[n]),
            paired_size_matched=split_stats(*sums[n], E_sum, E_n, sub),
            cos_paired_unpaired={L: M.cos(raw_p[k], raw_u[k]) for k, L in enumerate(LAYERS)})
        for L in LAYERS:   # Spearman-Brown full-set reliability; ceiling = sqrt(rel_p * rel_u) if same true direction
            rp, ru = c3[n]["paired"][L]["mean"], c3[n]["unpaired"][L]["mean"]
            sb = lambda r: 2 * r / (1 + r)
            c3[n].setdefault("ceiling", {})[L] = (sb(rp) * sb(ru)) ** 0.5
        print(f"[{n}] split-half unpaired { {L: round(c3[n]['unpaired'][L]['mean'], 4) for L in LAYERS} }", flush=True)
    res["check3"] = c3
    md += ["", "## 3. Split-half reliability, paired vs unpaired", "",
           f"Same procedure as the build (`random.Random(seed).shuffle`, halves, difference of token-weighted means; "
           f"halves split by prompt so both sides of each prompt stay together). Mean over {N_SPLITS} splits "
           "(seed 0 is the build's own split; min in brackets). Unpaired: 128 contrast prompts. Paired: the kept set "
           f"(92–231 pairs) and a random {SIZE_MATCH_N}-pair subset (size-matched to unpaired).", ""]
    for n in M.LANGS:
        md += [f"### {n} (paired n = {c3[n]['n_paired']}, unpaired n = {c3[n]['n_unpaired']})", "",
               "| | " + " | ".join(f"L{L}" for L in LAYERS) + " |", "|---|" + "---|" * len(LAYERS)]
        for key, lab in [("unpaired", "unpaired split-half"), ("paired", "paired split-half (kept set)"),
                         ("paired_size_matched", f"paired split-half ({SIZE_MATCH_N} pairs)")]:
            md.append(f"| {lab} | " + " | ".join(f"{c3[n][key][L]['mean']:.4f} [{c3[n][key][L]['min']:.3f}]"
                                                  for L in LAYERS) + " |")
        md.append("| cos(paired, unpaired) observed | " + " | ".join(f"{c3[n]['cos_paired_unpaired'][L]:.4f}"
                                                                   for L in LAYERS) + " |")
        md.append("| ceiling if same true direction | " + " | ".join(f"{c3[n]['ceiling'][L]:.4f}" for L in LAYERS) + " |")
        md.append("")
    json.dump(res, open(f"{OUT}/verify.json", "w"), indent=1, ensure_ascii=False, default=str)
    open(f"{OUT}/verify.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
