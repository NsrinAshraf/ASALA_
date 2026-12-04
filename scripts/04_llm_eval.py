import argparse
import gc
import glob
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd
import torch
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir")
ap.add_argument("--repo", default="YOUR-ORG/ASALA")
ap.add_argument("--results", default="results")
ap.add_argument("--sample-json")
ap.add_argument("--n-per", type=int, default=200)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--boot", type=int, default=500)
a = ap.parse_args()
subprocess.run(["pip", "install", "-q", "bitsandbytes", "accelerate"], check=False)
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

LLMS = {"Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
        "ALLaM-7B": "ALLaM-AI/ALLaM-7B-Instruct-preview",
        "SILMA-9B": "silma-ai/SILMA-9B-Instruct-v1.0"}
NAME = {"AEB": "Tunisian", "ALG": "Algerian", "EGY": "Egyptian", "GLF": "Gulf", "IRQ": "Iraqi",
        "JRD": "Jordanian", "LEV": "Levantine", "LYB": "Libyan", "MGH": "Moroccan", "SUD": "Sudanese"}
DESC = {"AEB": "Tunisia", "ALG": "Algeria", "EGY": "Egypt", "GLF": "Saudi Arabia and the Gulf", "IRQ": "Iraq",
        "JRD": "Jordan", "LEV": "Lebanon and Syria", "LYB": "Libya", "MGH": "Morocco", "SUD": "Sudan"}
ORDERS = [list(ORDER), list(ORDER[::-1]), [str(x) for x in np.random.RandomState(1).permutation(ORDER)]]
CF = ["N/A", "", "..."]

d = load_qa(a.data_dir, a.repo)
tr, dv, te = official_split(d)
if a.sample_json:
    j = json.load(open(a.sample_json))
    samp = te.set_index("id").loc[j["sample_ids"]].reset_index()
    shots = j["shots"]
else:
    samp = pd.concat([g.sample(a.n_per, random_state=0) for _, g in te.groupby("dialect")]).reset_index(drop=True)
    shots = {x: tr[tr.dialect == x].sample(1, random_state=0).text.iloc[0] for x in ORDER}
y = samp["dialect"].map(L2I).values


def build(text, order, rot=None):
    opts = "\n".join(f"- {NAME[x]} ({DESC[x]})" for x in order)
    s = ("Below is a short segment of spontaneous Arabic speech, transcribed as text. "
         "Decide which Arabic dialect the speaker uses. The possible dialects are:\n" + opts +
         "\nAnswer with the dialect name only.\n")
    if rot is not None:
        ex = order[rot:] + order[:rot]
        s += "\nExamples:\n" + "\n".join(f"Text: {shots[x]}\nDialect: {NAME[x]}" for x in ex) + "\n"
    return s + f"\nText: {text}\nDialect:"


def chat(tok, p):
    return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)


def first_ids(tok):
    dummy = chat(tok, build("x", ORDER))
    base = tok(dummy, add_special_tokens=False).input_ids
    ids = []
    for x in ORDER:
        full = tok(dummy + NAME[x], add_special_tokens=False).input_ids
        assert full[:len(base)] == base
        ids.append(full[len(base)])
    assert len(set(ids)) == len(ids)
    return ids


@torch.no_grad()
def score(model, tok, texts, fid):
    out = np.zeros((len(texts), len(ORDER)), dtype=np.float32)
    srt = np.argsort([len(t) for t in texts])
    for i in range(0, len(texts), a.batch):
        idx = srt[i:i + a.batch]
        enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        lg = model(**enc, use_cache=False).logits[:, -1, :].float()
        out[idx] = torch.softmax(lg[:, fid], -1).cpu().numpy()
    return out


for name, hf in LLMS.items():
    files = {c: f"{a.results}/E4_{name}_{c}.npy" for c in ("zero", "few")}
    if all(os.path.exists(f) for f in files.values()):
        continue
    tok = AutoTokenizer.from_pretrained(hf)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        hf, device_map={"": 0}, dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16),
        attn_implementation="eager" if name.startswith("SILMA") else "sdpa").eval()
    fid = first_ids(tok)
    for cond, f in files.items():
        if os.path.exists(f):
            continue
        P = np.zeros((len(samp), len(ORDER)), dtype=np.float64)
        for k, order in enumerate(ORDERS):
            rot = None if cond == "zero" else 3 * k
            raw = score(model, tok, [chat(tok, build(t, order, rot)) for t in samp.text], fid)
            cf = np.mean([score(model, tok, [chat(tok, build(c, order, rot))], fid)[0] for c in CF], axis=0)
            cal = raw / cf
            P += (cal / cal.sum(1, keepdims=True)) / len(ORDERS)
        np.save(f, P)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def load_pred(model_name):
    res = []
    for f in sorted(glob.glob(f"{a.results}/preds_{model_name}_source_*.csv")):
        p = pd.read_csv(f, dtype=str).set_index("id")["pred"]
        res.append(samp["id"].map(p).map(L2I).values.astype(int))
    return res


systems = [(n, "fine-tuned", load_pred(n)) for n in ("MARBERTv2", "CAMeLBERT-DA", "SVM")]
for name in LLMS:
    for cond, lab in (("zero", "zero-shot"), ("few", "few-shot")):
        systems.append((name, lab, [np.load(f"{a.results}/E4_{name}_{cond}.npy").argmax(1)]))

for nm, st, pl in systems:
    mean = 100 * np.mean([macro_f1(y, p) for p in pl])
    lo, hi = 100 * group_bootstrap_ci(y, pl, samp.group.values, samp.dialect.values, n=a.boot)
    print(f"{nm:14s} {st:11s} {mean:6.1f}   [{lo:.1f}, {hi:.1f}]")
for nm, st, pl in systems:
    print(f"{nm:14s} {st:11s}", np.round(100 * np.bincount(pl[0], minlength=len(ORDER)) / len(pl[0])).astype(int))