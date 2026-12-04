import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir")
ap.add_argument("--repo", default="YOUR-ORG/ASALA")
ap.add_argument("--out", default="results")
ap.add_argument("--models", nargs="*", default=list(MODELS))
ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
ap.add_argument("--no-transformers", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

d = load_qa(a.data_dir, a.repo)
tr, dv, te = official_split(d)


def save(name, cond, seed, test, pred):
    pd.DataFrame({"id": test.id.values, "dialect": test.dialect.values, "pred": [ORDER[i] for i in pred]}) \
        .to_csv(f"{a.out}/preds_{name}_{cond}_{seed}.csv", index=False)


save("SVM", "source", 0, te, svm_predict(tr, te))

n_test, want = te["dialect"].value_counts().to_dict(), tr["dialect"].value_counts().to_dict()
res = []
for seed in range(5):
    rng = np.random.RandomState(seed)
    idx = []
    for dia, n in n_test.items():
        idx += list(rng.choice(d.index[d.dialect == dia], n, replace=False))
    rte, rest = d.loc[idx], d.drop(index=idx)
    rtr = pd.concat([g.sample(min(want.get(k, 0), len(g)), random_state=seed) for k, g in rest.groupby("dialect")])
    res.append(macro_f1(rte.y.values, svm_predict(rtr, rte)))
print(f"SVM random: {100 * np.mean(res):.1f} (sd {100 * np.std(res):.1f})")

if not a.no_transformers:
    for name in a.models:
        for cond in ("source", "random"):
            for seed in a.seeds:
                f = f"{a.out}/preds_{name}_{cond}_{seed}.csv"
                if os.path.exists(f):
                    continue
                t_tr, t_dv, t_te = (tr, dv, te) if cond == "source" else random_split(d, seed)
                (pred,) = fit_predict(name, t_tr, t_dv, [t_te], seed)
                save(name, cond, seed, t_te, pred)

rows = []
for f in sorted(glob.glob(f"{a.out}/preds_*.csv")):
    m = re.match(r"preds_(.+)_(source|random)_(\d+)\.csv", os.path.basename(f))
    p = pd.read_csv(f)
    y, pr = p.dialect.map(L2I).values, p.pred.map(L2I).values
    rows.append(dict(model=m[1], cond=m[2], seed=int(m[3]), macro=100 * macro_f1(y, pr),
                     **{k: 100 * v for k, v in per_dialect_f1(y, pr).items()}))
R = pd.DataFrame(rows)
print(R.groupby(["model", "cond"])["macro"].agg(["mean", "std", "count"]).round(1).to_string())
print(R.groupby(["model", "cond"])[NINE].mean().round(1).to_string())