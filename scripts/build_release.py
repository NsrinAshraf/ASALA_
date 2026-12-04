import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--out", default="asala_hf")
ap.add_argument("--private-map", default="private_id_map.csv")
ap.add_argument("--seed", type=int, required=True)
a = ap.parse_args()
os.makedirs(f"{a.out}/asala_qa", exist_ok=True)

d = pd.read_csv(a.manifest, dtype=str, keep_default_na=False, encoding="utf-8-sig")
d["text"] = d["text"].map(lambda s: " ".join(s.split()[:8]))
assert d["text"].str.split().str.len().max() <= 8

d["dialect"] = d["dialect"].str.upper()
d["linked"] = d["conf"].str.lower().eq("aligned")
rng = np.random.RandomState(a.seed)
real = sorted(g for g in d["grp"].unique() if g and not g.startswith("unk_"))
codes = dict(zip(real, [f"G{i + 1:03d}" for i in rng.permutation(len(real))]))
d["group"] = d["grp"].map(lambda g: codes.get(g, ""))
assert not d.loc[d.linked, "group"].eq("").any()
d["split"] = d["split"].replace({"dev": "validation"})
d = d.sample(frac=1, random_state=a.seed).reset_index(drop=True)
d["id"] = [f"ASALA-QA-{i + 1:06d}" for i in range(len(d))]
d[["id", "qa_id", "grp"]].to_csv(a.private_map, index=False)

for s in ["train", "validation", "test", "buffer"]:
    d[d.split == s][["id", "text", "dialect", "country", "split", "group", "linked"]].to_parquet(f"{a.out}/asala_qa/{s}.parquet", index=False)
print(d["split"].value_counts().to_dict(), int(d.linked.sum()))