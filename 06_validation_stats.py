import argparse
import difflib
import re

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ap = argparse.ArgumentParser()
ap.add_argument("--annotations", required=True)
a = ap.parse_args()

d = pd.read_csv(a.annotations, sep=None, engine="python", encoding="utf-8-sig", dtype=str, keep_default_na=False)
d.columns = [c.strip() for c in d.columns]
FD = next(c for c in d.columns if c.lower() == "final decision")
for c in ["A1", "A2", "A3", "Consensus", FD, "dialect"]:
    d[c] = d[c].astype(str).str.strip().str.upper().replace({"": None, "NAN": None, "NONE": None})

GROUPS = {"Libyan/Sudanese/Egyptian": (["LYB", "SUD", "EGY"], ("A1", "A3")),
          "Levantine/Iraqi/Jordanian": (["LEV", "IRQ", "JRD"], ("A1", "A3")),
          "Maghrebi": (["ALG", "MGH", "AEB"], ("A2", "A3")),
          "Gulf": (["GLF"], ("A1", "A2"))}
parts = []
for name, (dials, (x, y)) in GROUPS.items():
    g = d[d["dialect"].isin(dials)].copy()
    g["r1"], g["r2"] = g[x], g[y]
    assert g["r1"].notna().all() and g["r2"].notna().all()
    parts.append(g)
    print(f"{name}: n={len(g)} agreement {100 * (g.r1 == g.r2).mean():.1f}% kappa {cohen_kappa_score(g.r1, g.r2):.3f}")
P = pd.concat(parts)
k = int((P.r1 == P.r2).sum())
print(f"pooled: {k}/{len(P)} = {100 * k / len(P):.1f}% kappa {cohen_kappa_score(P.r1, P.r2):.3f}")


def final(r):
    if r["Consensus"]:
        return r["Consensus"]
    if r[FD]:
        return r[FD]
    return r["r1"] if r["r1"] == r["r2"] else None


P["final"] = P.apply(final, axis=1)
P["match"] = P["final"] == P["dialect"]
print(f"final = recording label: {int(P.match.sum())}/{len(P)} = {100 * P.match.mean():.1f}%")
print(P.groupby("dialect")["match"].mean().mul(100).round(0).astype(int).to_dict())
print(P[~P.match].groupby(["dialect", "final"], dropna=False).size().to_string())


def toks(s):
    s = re.sub("[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]", "", str(s))
    s = re.sub("[\u0622\u0623\u0625\u0671]", "\u0627", s)
    s = s.replace("\u0629", "\u0647").replace("\u0649", "\u064A")
    return re.sub(r"[^\w\s]", " ", s).split()


cols = [c for c in d.columns if "Corrected" in c]
rows = []
for i, r in d.iterrows():
    seg = toks(r["text"])
    for c in cols:
        t = str(r[c]).strip()
        if not t:
            continue
        sm = difflib.SequenceMatcher(None, seg, toks(t), autojunk=False)
        m = sum(b.size for b in sm.get_matching_blocks())
        rows.append(dict(i=i, share=m / max(len(seg), 1), changed=len(seg) - m))
R = pd.DataFrame(rows)
S = R[R.share >= 0.5]
words = int(d["text"].map(lambda t: len(toks(t))).sum())
best = int(S.groupby("i")["changed"].min().sum())
print(f"corrected segments: {S.i.nunique()} ({100 * S.i.nunique() / len(d):.1f}%) | words changed: {best} of {words} = {100 * best / words:.1f}%")