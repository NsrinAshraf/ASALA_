import argparse
import json
import os
import pickle
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir")
ap.add_argument("--repo", default="YOUR-ORG/ASALA")
ap.add_argument("--raw", required=True)
ap.add_argument("--text-col")
ap.add_argument("--label-col")
ap.add_argument("--out", default="results")
ap.add_argument("--mults", nargs="*", type=int, default=[1, 2, 4, 8, 16, 32])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--min-words", type=int, default=4)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
EPOCHS = {1: 3, 2: 3, 4: 3, 8: 2, 16: 1, 32: 1, "QA": 3}


def words_of(s):
    return PUNCT.sub(" ", str(s)).split()


def windows(text):
    w = words_of(text)
    return [" ".join(w[i:i + 8]) for i in range(0, len(w), 8) if len(w[i:i + 8]) >= a.min_words]


def arabic_share(col):
    return col.astype(str).map(lambda t: len(re.findall(r"[\u0600-\u06FF]", t))).mean()


d = load_qa(a.data_dir, a.repo)
tr, dv, te = official_split(d)
want = tr["dialect"].value_counts().to_dict()

wfile = f"{a.out}/E3_windows.pkl"
if os.path.exists(wfile):
    pool = pickle.load(open(wfile, "rb"))
else:
    raw = pd.read_csv(a.raw, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    lab = a.label_col or max(raw.columns, key=lambda c: raw[c].head(50000).str.upper().isin(L2I).mean())
    txt = a.text_col or max(raw.columns, key=lambda c: arabic_share(raw[c].sample(min(20000, len(raw)), random_state=0)))
    raw["_d"] = raw[lab].str.upper()
    test_set = set(te["text"])
    rng = np.random.RandomState(a.seed)
    pool = {}
    for dia in ORDER:
        w = [x for t in raw.loc[raw["_d"] == dia, txt] for x in windows(t)]
        w = [x for x in w if x not in test_set]
        idx = rng.permutation(len(w))
        pool[dia] = [w[i] for i in idx[:max(a.mults) * want[dia]]]
    pickle.dump(pool, open(wfile, "wb"))
    del raw


def sample(k):
    df = pd.concat([pd.DataFrame({"text": pool[x][:min(k * want[x], len(pool[x]))], "dialect": x}) for x in ORDER], ignore_index=True)
    df["y"] = df["dialect"].map(L2I)
    return df


runs = [("QA", tr)] + [(f"{k}x", sample(k)) for k in a.mults]
svmf = f"{a.out}/E3_svm.json"
svm_res = json.load(open(svmf)) if os.path.exists(svmf) else {}
sizes = {}
for name, train in runs:
    sizes[name] = len(train)
    k = name if name == "QA" else int(name[:-1])
    f = f"{a.out}/E3_marbert_{name}.csv"
    if not os.path.exists(f):
        (p,) = fit_predict("MARBERTv2", train, dv, [te], a.seed, epochs=EPOCHS.get(k, 1))
        pd.DataFrame({"y": te.y.values, "pred": p}).to_csv(f, index=False)
    if name not in svm_res:
        svm_res[name] = 100 * macro_f1(te.y.values, svm_predict(train, te, dtype=np.float32))
        json.dump(svm_res, open(svmf, "w"))

mar, per = {}, {}
for name, _ in runs:
    p = pd.read_csv(f"{a.out}/E3_marbert_{name}.csv")
    mar[name] = 100 * macro_f1(p.y.values, p.pred.values)
    per[name] = per_dialect_f1(p.y.values, p.pred.values)
print(f"{'training data':14s} {'examples':>10s} {'SVM':>6s} {'MARBERTv2':>10s}")
for name, _ in runs:
    label = "ASALA-QA" if name == "QA" else f"Raw {name}"
    print(f"{label:14s} {sizes[name]:>10,} {svm_res[name]:>6.1f} {mar[name]:>10.1f}")
print((pd.DataFrame({n: per[n] for n in ["QA", "1x", f"{max(a.mults)}x"]}) * 100).round(1).to_string())


fig, ax = plt.subplots(figsize=(6, 3.8))
xs = [sizes[f"{k}x"] for k in a.mults]
ax.plot(xs, [mar[f"{k}x"] for k in a.mults], "o-", label="MARBERTv2, Raw")
ax.plot(xs, [svm_res[f"{k}x"] for k in a.mults], "s-", label="SVM, Raw")
ax.axhline(mar["QA"], ls="--", color="C0", label="MARBERTv2, ASALA-QA")
ax.axhline(svm_res["QA"], ls="--", color="C1", label="SVM, ASALA-QA")
ax.set_xscale("log")
ax.set_xlabel("Training examples")
ax.set_ylabel("Macro-F1 (%)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{a.out}/learning_curve.pdf")