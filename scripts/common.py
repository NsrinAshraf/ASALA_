import os
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.pipeline import make_union
from sklearn.svm import LinearSVC

ORDER = ["AEB", "ALG", "EGY", "GLF", "IRQ", "JRD", "LEV", "LYB", "MGH", "SUD"]
L2I = {l: i for i, l in enumerate(ORDER)}
NINE = [x for x in ORDER if x != "LYB"]
PUNCT = re.compile(r"[^\w\s]")
MODELS = {"MARBERTv2": "UBC-NLP/MARBERTv2", "CAMeLBERT-DA": "CAMeL-Lab/bert-base-arabic-camelbert-da"}
LR, BS, MAXLEN, WD, WARM, PATIENCE = 2e-5, 32, 32, 0.01, 0.1, 2


def clean8(s, n=8):
    return " ".join(PUNCT.sub(" ", str(s)).split()[:n])


def load_qa(data_dir=None, repo=None):
    names = ("train", "validation", "test")
    if data_dir:
        parts = {s: pd.read_parquet(os.path.join(data_dir, "asala_qa", f"{s}.parquet")) for s in names}
    else:
        from datasets import load_dataset
        ds = load_dataset(repo, "asala_qa")
        parts = {s: ds[s].to_pandas() for s in names}
    d = pd.concat([p.assign(split=s) for s, p in parts.items()], ignore_index=True)
    d["dialect"] = d["dialect"].str.upper()
    d["text"] = d["text"].map(clean8)
    d["y"] = d["dialect"].map(L2I)
    return d


def official_split(d):
    return d[d.split == "train"], d[d.split == "validation"], d[d.split == "test"]


def random_split(d, seed):
    counts = d.groupby(["dialect", "split"]).size().unstack(fill_value=0)
    rng = np.random.RandomState(seed)
    parts = {"train": [], "validation": [], "test": []}
    for dia, g in d.groupby("dialect"):
        g = g.sample(frac=1, random_state=rng)
        nt, nd = int(counts.loc[dia].get("test", 0)), int(counts.loc[dia].get("validation", 0))
        parts["test"].append(g.iloc[:nt])
        parts["validation"].append(g.iloc[nt:nt + nd])
        parts["train"].append(g.iloc[nt + nd:])
    return [pd.concat(parts[k]) for k in ("train", "validation", "test")]


def macro_f1(y, pred, labels=NINE):
    return f1_score(y, pred, labels=[L2I[l] for l in labels], average="macro", zero_division=0)


def per_dialect_f1(y, pred, labels=NINE):
    return dict(zip(labels, f1_score(y, pred, labels=[L2I[l] for l in labels], average=None, zero_division=0)))


def svm_predict(train, test, dtype=np.float64):
    vec = make_union(TfidfVectorizer(analyzer="char", ngram_range=(1, 5), sublinear_tf=True, min_df=2, dtype=dtype),
                     TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, dtype=dtype))
    clf = LinearSVC(C=0.5).fit(vec.fit_transform(train["text"]), train["y"])
    return clf.predict(vec.transform(test["text"]))


def group_bootstrap_ci(y, preds, groups, dialects, labels=NINE, n=500, seed=0):
    groups, dialects = np.asarray(groups), np.asarray(dialects)
    idx = {g: np.where(groups == g)[0] for g in np.unique(groups)}
    by_d = {d: [g for g in idx if dialects[idx[g][0]] == d] for d in labels}
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n):
        sel = np.concatenate([idx[g] for d in labels for g in rng.choice(by_d[d], len(by_d[d]))])
        vals.append(np.mean([macro_f1(y[sel], p[sel], labels) for p in preds]))
    return np.percentile(vals, [2.5, 97.5])


def _loader(df, tok, shuffle):
    import torch
    from torch.utils.data import DataLoader
    ids_ = tok(list(df.text), truncation=True, max_length=MAXLEN)["input_ids"]
    pad = tok.pad_token_id

    def collate(b):
        mx = max(len(x[0]) for x in b)
        ids = torch.full((len(b), mx), pad, dtype=torch.long)
        att = torch.zeros((len(b), mx), dtype=torch.long)
        for i, (x, _) in enumerate(b):
            ids[i, :len(x)] = torch.tensor(x)
            att[i, :len(x)] = 1
        return ids, att, torch.tensor([x[1] for x in b])

    return DataLoader(list(zip(ids_, df.y)), batch_size=BS if shuffle else 256, shuffle=shuffle, collate_fn=collate)


def _predict(model, dl):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for ids, att, _ in dl:
            with torch.autocast("cuda", dtype=torch.float16):
                out.append(model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits.float().cpu())
    return torch.cat(out).argmax(-1).numpy()


def fit_predict(model_name, train, dev, tests, seed, epochs=5, dev_labels=NINE):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    np.random.seed(seed)
    path = MODELS.get(model_name, model_name)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=len(ORDER)).cuda()
    tr, dv = _loader(train, tok, True), _loader(dev, tok, False)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    total = epochs * len(tr)
    sch = get_linear_schedule_with_warmup(opt, int(WARM * total), total)
    scaler = torch.amp.GradScaler("cuda")
    best, bad, state = -1.0, 0, None
    for _ in range(epochs):
        model.train()
        for ids, att, y in tr:
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits
            scaler.scale(F.cross_entropy(logits.float(), y.cuda())).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
        f = macro_f1(dev.y.values, _predict(model, dv), dev_labels)
        if f > best:
            best, bad = f, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    preds = [_predict(model, _loader(t, tok, False)) for t in tests]
    del model, opt
    torch.cuda.empty_cache()
    return preds