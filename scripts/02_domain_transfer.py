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
ap.add_argument("--madar-dir", required=True)
ap.add_argument("--qadi-test", required=True)
ap.add_argument("--out", default="results")
ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

CITY2D = {"Tunis": "AEB", "Sfax": "AEB", "Algiers": "ALG", "Cairo": "EGY", "Alexandria": "EGY", "Aswan": "EGY",
          "Doha": "GLF", "Riyadh": "GLF", "Jeddah": "GLF", "Muscat": "GLF", "Baghdad": "IRQ", "Mosul": "IRQ",
          "Basra": "IRQ", "Amman": "JRD", "Salt": "JRD", "Beirut": "LEV", "Damascus": "LEV", "Aleppo": "LEV",
          "Tripoli": "LYB", "Benghazi": "LYB", "Rabat": "MGH", "Fes": "MGH", "Khartoum": "SUD"}
COUNTRY2D = {"egypt": "EGY", "eg": "EGY", "saudiarabia": "GLF", "sa": "GLF", "kuwait": "GLF", "kw": "GLF",
             "uae": "GLF", "unitedarabemirates": "GLF", "ae": "GLF", "qatar": "GLF", "qa": "GLF", "bahrain": "GLF",
             "bh": "GLF", "oman": "GLF", "om": "GLF", "iraq": "IRQ", "iq": "IRQ", "jordan": "JRD", "jo": "JRD",
             "lebanon": "LEV", "lb": "LEV", "syria": "LEV", "sy": "LEV", "libya": "LYB", "ly": "LYB",
             "algeria": "ALG", "dz": "ALG", "tunisia": "AEB", "tn": "AEB", "morocco": "MGH", "ma": "MGH",
             "sudan": "SUD", "sd": "SUD"}
PLACEHOLDER = re.compile(r"<[^>]*>|\b(USER|URL|EMOJI|NUM|NUMBER|LF)\b")


def read_table(p):
    return pd.read_csv(p, sep=None, engine="python", dtype=str, keep_default_na=False,
                       encoding="utf-8-sig", on_bad_lines="skip")


def arabic_share(col):
    return col.astype(str).map(lambda t: len(re.findall(r"[\u0600-\u06FF]", t))).mean()


def to_dialect(s):
    k = re.sub(r"[^a-z]", "", str(s).lower())
    if k in COUNTRY2D:
        return COUNTRY2D[k]
    u = str(s).strip().upper()
    return u if u in L2I else None


d = load_qa(a.data_dir, a.repo)
tr, dv, te = official_split(d)

frames = []
for city, dia in CITY2D.items():
    t = read_table(f"{a.madar_dir}/MADAR.corpus.{city}.tsv")
    text_col = max(t.columns, key=lambda c: arabic_share(t[c]))
    split_col = next((c for c in t.columns if c.lower() == "split"),
                     next(c for c in t.columns if t[c].str.contains("corpus", na=False).any()))
    frames.append(pd.DataFrame({"text": t[text_col].map(clean8), "split": t[split_col], "dialect": dia}))
m = pd.concat(frames)
m = m[m.text != ""]
m["y"] = m["dialect"].map(L2I)
m_tr, m_dv = m[m.split.str.endswith("train")], m[m.split.str.endswith("dev")]

q = read_table(a.qadi_test)
lab_col = max((c for c in q.columns if q[c].nunique() <= 60), key=lambda c: q[c].map(lambda s: to_dialect(s) is not None).mean())
text_col = max(q.columns, key=lambda c: arabic_share(q[c]))
q["dialect"] = q[lab_col].map(to_dialect)
q["text"] = q[text_col].map(lambda s: clean8(PLACEHOLDER.sub(" ", str(s))))
q = q[q.dialect.notna() & (q.text != "")].copy()
q["y"] = q["dialect"].map(L2I)
QLAB = [x for x in ORDER if x in set(q.dialect)]

svm_madar = 100 * macro_f1(te.y.values, svm_predict(m_tr, te))
svm_qadi = 100 * macro_f1(q.y.values, svm_predict(tr, q), QLAB)

for seed in a.seeds:
    f1 = f"{a.out}/E2_madar2asala_{seed}.csv"
    if not os.path.exists(f1):
        (p,) = fit_predict("MARBERTv2", m_tr, m_dv, [te], seed, epochs=3, dev_labels=ORDER)
        pd.DataFrame({"y": te.y.values, "pred": p}).to_csv(f1, index=False)
    f2 = f"{a.out}/E2_asala2qadi_{seed}.csv"
    if not os.path.exists(f2):
        (p,) = fit_predict("MARBERTv2", tr, dv, [q], seed, epochs=5, dev_labels=NINE)
        pd.DataFrame({"y": q.y.values, "pred": p}).to_csv(f2, index=False)


def collect(pattern, labels):
    return np.array([100 * macro_f1(pd.read_csv(f).y.values, pd.read_csv(f).pred.values, labels)
                     for f in sorted(glob.glob(f"{a.out}/{pattern}"))])


x1, x2 = collect("E2_madar2asala_*.csv", NINE), collect("E2_asala2qadi_*.csv", QLAB)
print(f"SVM       MADAR->QA {svm_madar:.1f} | QA->QADI {svm_qadi:.1f}")
print(f"MARBERTv2 MADAR->QA {x1.mean():.1f} (sd {x1.std():.1f}) | QA->QADI {x2.mean():.1f} (sd {x2.std():.1f})")