"""V4-FR probe: sensitivity of the frozen V3 BGE cross-encoder (fold 0) to France-style nuisance
transforms observed in unlabeled test France (accents, hyphens, casing, region-first order,
terminal legal-form drop). LEGACY band pairs, labels used only to measure."""
import json, re, time, numpy as np, pandas as pd, torch
from collections import Counter
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from src.v4_dualce import _predict
rng = np.random.default_rng(2026)
h = pd.read_parquet("models/HYB-FULL-V3/CE/hardset_legacy.parquet")
ACC = {"e": "é", "a": "à", "c": "ç", "o": "ô", "i": "î", "u": "ù"}
PAT = re.compile(r"^\[(S1|TARGET) NAME\] (.*) \[(S1|TARGET) ADDRESS\] (.*)$", re.S)
term = Counter(t.split()[-1].lower() for t in h["text_d"].str.extract(r"NAME\] (.*) \[")[0].dropna() if t.split())
LEGAL = {k for k, _ in term.most_common(15)}
def split(t):
    m = PAT.match(t); return m.group(1), m.group(2), m.group(4)
def join(who, n, a): return f"[{who} NAME] {n} [{who} ADDRESS] {a}"
def accents(s, p=0.3): return "".join(ACC[c] if c in ACC and rng.random() < p else c for c in s)
def hyphen(a): return re.sub(r"([A-Za-z]+) ([A-Za-z]+)(?=,|$)", lambda m: m.group(1) + "-" + m.group(2) if rng.random() < 0.7 else m.group(0), a)
def reorder(a):
    parts = [p.strip() for p in a.split(",") if p.strip()]
    return ", ".join(parts[-2:] + parts[:-2]) if len(parts) >= 3 else a
def droplegal(n):
    t = n.split(); return " ".join(t[:-1]) if len(t) > 1 and t[-1].lower().strip(".") in LEGAL else n
TRANSFORMS = {
    "accents_target": lambda q, d: (q, (d[0], accents(d[1]), accents(d[2]))),
    "hyphen_both": lambda q, d: ((q[0], q[1], hyphen(q[2])), (d[0], d[1], hyphen(d[2]))),
    "target_allcaps": lambda q, d: (q, (d[0], d[1].upper(), d[2].upper())),
    "s1_region_first": lambda q, d: ((q[0], q[1], reorder(q[2])), d),
    "drop_legal_target": lambda q, d: (q, (d[0], droplegal(d[1]), d[2])),
}
TRANSFORMS["all_combined"] = lambda q, d: TRANSFORMS["drop_legal_target"](*TRANSFORMS["target_allcaps"](*TRANSFORMS["s1_region_first"](*TRANSFORMS["hyphen_both"](*TRANSFORMS["accents_target"](q, d)))))
dev = "cuda:0"
md = "models/HYB-FULL-V3/CE/model_fold0"
tok = AutoTokenizer.from_pretrained(md); model = AutoModelForSequenceClassification.from_pretrained(md).to(dev).eval()
y = h["label"].to_numpy()
base = _predict(model, tok, h, dev, batch=512)
res = {"pairs": int(len(h)), "base_auc": float(roc_auc_score(y, base))}
qs, ds = [split(t) for t in h["text_q"]], [split(t) for t in h["text_d"]]
for name, fn in TRANSFORMS.items():
    new = [fn(q, d) for q, d in zip(qs, ds)]
    f = pd.DataFrame({"text_q": [join(*q) for q, _ in new], "text_d": [join(*d) for _, d in new]})
    p = _predict(model, tok, f, dev, batch=512)
    res[name] = {"auc": float(roc_auc_score(y, p)), "auc_drop": float(roc_auc_score(y, base) - roc_auc_score(y, p)),
                 "mean_shift_pos": float((p - base)[y == 1].mean()), "mean_shift_neg": float((p - base)[y == 0].mean()),
                 "flip_pos_below_0_5": int(((base >= 0.5) & (p < 0.5) & (y == 1)).sum()),
                 "flip_neg_above_0_5": int(((base < 0.5) & (p >= 0.5) & (y == 0)).sum())}
    print(name, json.dumps(res[name]), flush=True)
json.dump(res, open("models/FRANCE-STYLE/ce_style_probe.json", "w"), indent=2)
print("base_auc", res["base_auc"])
