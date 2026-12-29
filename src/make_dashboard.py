"""Build the interactive dashboard (docs/index.html) from the files in results/.
Run after analysis.py:  python src/make_dashboard.py"""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
J = json.loads((ROOT / "results/all_numbers.json").read_text())
MASKS = {"bc": "b*", "mc": "m*", "fuck": "f*ck", "fucking": "f*cking", "shit": "sh*t", "randi": "r*ndi", "bitch": "b*tch", "ass": "a*s"}


def mask(w):
    if w in MASKS:
        return MASKS[w]
    if re.match(r"(chut|chod|madarch|gaand|gandu|bsdk|bhos|bhad|lund|lavd|bakchod|haram|tatti)", w):
        return w[:2] + "*" + w[3:]
    return w


w = pd.read_csv(ROOT / "results/word_table.csv", keep_default_na=False)
words = [[mask(r.word), "H" if r.language == "Hindi" else "E", round(r.pct_negative, 2), round(r.pct_positive, 2),
          int(r.tweets), int(str(r.grammar) == "True")] for r in w.itertuples()]
d = pd.read_csv(ROOT / "data/processed/tweet_measures.csv")
hist = {g: [round(float(x), 2) for x in 100 * np.histogram(d.hindi_share[d.label == g], np.arange(0, 101, 10))[0] / (d.label == g).sum()]
        for g in ("negative", "neutral", "positive")}
data = {"words": words, "hist": hist, "mean": d.groupby("label").hindi_share.mean().round(1).to_dict(),
        "curve": [{k: (None if v != v else round(v, 2)) for k, v in r.items()} for r in pd.DataFrame(J["curve"]).to_dict("records")],
        "grammar": J["grammar"], "checks": J["checks"], "you": J["you"], "model": J["model"], "counts": J["counts"]}
html = (ROOT / "src/dashboard_template.html").read_text(encoding="utf8").replace("/*DATA*/null", json.dumps(data))
(ROOT / "docs/index.html").write_text(html, encoding="utf8")
print("Dashboard saved:", len(words), "words")
