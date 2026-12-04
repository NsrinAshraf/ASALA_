import argparse
import glob

import matplotlib
import numpy as np
import pandas as pd
from common import *

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--model", default="MARBERTv2")
a = ap.parse_args()

counts = []
for f in sorted(glob.glob(f"{a.results}/preds_{a.model}_source_*.csv")):
    p = pd.read_csv(f)
    counts.append(pd.crosstab(p.dialect, p.pred).reindex(index=NINE, columns=ORDER, fill_value=0).values)
C = np.mean(counts, axis=0)
R = 100 * C / C.sum(1, keepdims=True)
col = [ORDER.index(x) for x in NINE]
recall, precision = np.diag(R[:, col]), 100 * np.diag(C[:, col]) / C.sum(0)[col]
for i, x in enumerate(NINE):
    top = sorted(((R[i, j], ORDER[j]) for j in range(len(ORDER)) if ORDER[j] != x), reverse=True)[:2]
    print(f"{x}: recall {recall[i]:.0f} precision {precision[i]:.0f} |", ", ".join(f"{b} {v:.0f}%" for v, b in top))

fig, ax = plt.subplots(figsize=(6.6, 5.4))
im = ax.imshow(R, cmap="Blues", vmin=0, vmax=100)
ax.set_xticks(range(len(ORDER)))
ax.set_xticklabels(ORDER, fontsize=8)
ax.set_yticks(range(len(NINE)))
ax.set_yticklabels(NINE, fontsize=8)
ax.set_xlabel("Predicted dialect")
ax.set_ylabel("True dialect")
for i in range(R.shape[0]):
    for j in range(R.shape[1]):
        ax.text(j, i, f"{R[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if R[i, j] > 55 else "black")
fig.colorbar(im, fraction=0.046, pad=0.04, label="% of true dialect")
fig.tight_layout()
fig.savefig(f"{a.results}/confusion_{a.model.lower()}_source.pdf")