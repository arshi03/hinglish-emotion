"""
Is it the language, or just a few words?
Full analysis of the SentiMix Hinglish tweets (SemEval-2020 Task 9).

Run:  python src/analysis.py path/to/Semeval_2020_task9_data.zip
Makes every number used in the report (results/) and one row per tweet,
without any tweet text (data/processed/tweet_measures.csv).
"""
import csv, io, json, re, sys, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
RES, PROC = ROOT / "results", ROOT / "data" / "processed"
SEED, REPEATS = 42, 200
STEPS = [0, 10, 25, 50, 75, 100]
GROUPS = ["negative", "neutral", "positive"]


def word_list(name):
    lines = (ROOT / "data" / "word_lists" / f"{name}.txt").read_text(encoding="utf8").splitlines()
    return {w for w in lines if w and not w.startswith("#")}


FIX_EN, FIX_HI = word_list("fix_to_english"), word_list("fix_to_hindi")
NAMES, KEEP = word_list("names_left_out"), word_list("keep_original_tag")
GRAM_HI, GRAM_EN = word_list("grammar_hindi"), word_list("grammar_english")
SINGLE_OK = set("iaukh")          # one-letter words that are real words in tweets
POLITICS = set("""modi bjp congress rahul gandhi narendra narendramodi modiji vote voted election
elections evm minister pm party mantri sarkar neta kejriwal rss chunav pradhan parliament cabinet
opposition government govt mamta nehru yogi amit pappu feku bhakt mp mla cm""".split())


# ---------- 1. Read the data ----------
def read_part(z, name):
    path = next(n for n in z.namelist() if n.endswith(name) and "__MACOSX" not in n)
    tweets = []
    for line in z.read(path).decode("utf8", errors="replace").split("\n"):
        p = line.rstrip("\r").split("\t")
        if p[0] == "meta" and len(p) >= 2 and p[1].strip().isdigit():
            tweets.append({"uid": int(p[1]), "label": p[2].strip() if len(p) > 2 else None, "tokens": []})
        elif line.strip() and len(p) >= 2:
            tweets[-1]["tokens"].append((p[0].strip(), p[1].strip()))
    return tweets


def load(zip_path):
    z = zipfile.ZipFile(zip_path)
    train = read_part(z, "Hinglish_train_14k_split_conll.txt")
    dev = read_part(z, "Hinglish_dev_3k_split_conll.txt")
    test = read_part(z, "Hinglish_test_unalbelled_conll_updated.txt")
    path = next(n for n in z.namelist() if n.endswith("Hinglish_test_labels.txt") and "__MACOSX" not in n)
    labels = {int(r["Uid"]): r["Sentiment"].strip()
              for r in csv.DictReader(io.StringIO(z.read(path).decode("utf8")))}
    for t in test:
        t["label"] = labels[t["uid"]]
    return [(part, t) for part, ts in (("train", train), ("dev", dev), ("test", test)) for t in ts]


# ---------- 2. Clean ----------
def clean(T):
    """Drop @usernames, #hashtags, links, RT, emoji, punctuation and cut-off last words."""
    out, i, n = [], 0, len(T)
    while i < n:
        w, g = T[i]
        if w.lower().startswith(("http", "www")):
            j = i + 1
            while j < n and T[j][0] in ("/", "//", ".", ":", "t", "co", "tco", "t.co"):
                j += 1
            i = j + 1 if j > i + 1 else j
            continue
        if w in ("@", "#"):
            j = i + 1
            if j < n and T[j][0].strip("_") == "":
                j += 1
            j += 1
            while j < n and T[j][0] and T[j][0].strip("_") == "":
                j += 2
            i = j
            continue
        if w.startswith("@"):
            i += 1
            continue
        if (w in ("\u2026", "\u00e2\u20ac\u00a6") and i + 1 < n and T[i + 1][0].lower().startswith("http")
                and out and T[i - 1][0].lower() == out[-1][0]):
            out.pop()                       # tweet was cut here, so the last word is incomplete
        elif (w.lower() != "rt" and g in ("Hin", "Eng") and re.search("[a-zA-Z]", w)
                and re.fullmatch(r"[A-Za-z'\u2019\-]+", w)):
            out.append((w.lower().replace("\u2019", "'"), g))
        i += 1
    return out


# ---------- 3. Correct the language tags ----------
def corrected(tokens, counts, use_original=False):
    out = []
    for w, g in tokens:
        if (len(w.strip("'-")) == 1 and w not in SINGLE_OK) or w in NAMES:
            continue
        if not use_original:
            if w in FIX_EN:
                g = "Eng"
            elif w in FIX_HI:
                g = "Hin"
            elif w not in KEEP and counts[w]["Hin"] != counts[w]["Eng"]:
                g = "Hin" if counts[w]["Hin"] > counts[w]["Eng"] else "Eng"
        out.append((w, g[0]))
    return out


# ---------- 4. Measures ----------
def share(tags):
    return 100 * tags.count("H") / len(tags)


def compare(values, labels):
    """Gap = mean Hindi share of negative tweets minus positive tweets, with 95% interval and Cohen's d."""
    v, l = np.asarray(values, float), np.asarray(labels)
    a, b = v[l == "negative"], v[l == "positive"]
    va, vb = a.var(ddof=1), b.var(ddof=1)
    gap, se = a.mean() - b.mean(), np.sqrt(va / len(a) + vb / len(b))
    sp = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    return {"gap": gap, "low": gap - 1.96 * se, "high": gap + 1.96 * se, "d": gap / sp, "se": se,
            "mean_neg": a.mean(), "mean_pos": b.mean(), "sd_neg": a.std(ddof=1), "sd_pos": b.std(ddof=1),
            "sd_pooled": sp, "n_neg": len(a), "n_pos": len(b)}


def test_remove_words(d, R):
    kept = [([g for w, g in zip(ws, gs) if w not in R], l) for ws, gs, l in zip(d.w, d.g, d.label)]
    out = compare([share(t) for t, _ in kept if t], [l for t, l in kept if t])
    total = sum(d.n)
    return out | {"deleted_pct": 100 * (total - sum(len(t) for t, _ in kept)) / total}


def test_drop_tweets(d, R):
    k = d[[R.isdisjoint(ws) for ws in d.w]]
    return compare(k.hs, k.label) | {"deleted_pct": 100 * (1 - len(k) / len(d))}


def is_grammar(w, g):
    return (g == "H" and w in GRAM_HI) or (g == "E" and w in GRAM_EN)


def test_grammar_only(d):
    rows = [([g for w, g in zip(ws, gs) if is_grammar(w, g)], l) for ws, gs, l in zip(d.w, d.g, d.label)]
    rows = [(share(t), l) for t, l in rows if len(t) >= 3]
    return compare([x for x, _ in rows], [l for _, l in rows])


# ---------- 5. A small prediction model ----------
def small_models(train, held, top):
    """Logistic regression: is a tweet negative (1) or positive (0)? Neutral tweets are left out.
    Learns from the training tweets and is scored on the held-out tweets."""
    tr, te = train[train.label != "neutral"], held[held.label != "neutral"]
    y_tr, y_te = (tr.label == "negative").astype(int).to_numpy(), (te.label == "negative").astype(int).to_numpy()

    def language(d):                 # one input: Hindi share, from 0 to 1
        return d.hs.to_numpy()[:, None] / 100

    def meaning(d):                  # 100 inputs: is each emotional word in the tweet? (1 = yes, 0 = no)
        return np.array([[w in ws for w in top] for ws in map(set, d.w)], float)

    inputs = {"A. Hindi share only": language, "B. 100 emotional words": meaning,
              "C. Both together": lambda d: np.hstack([language(d), meaning(d)])}
    mostly_hindi = te.hs.to_numpy() >= 50
    out = {"n_train": len(tr), "n_test": len(te), "guess": 100 * max(y_te.mean(), 1 - y_te.mean()), "models": {}}
    for name, make in inputs.items():
        m = LogisticRegression(max_iter=1000).fit(make(tr), y_tr)
        p = m.predict(make(te))
        hp, ep = (y_te == 0) & mostly_hindi, (y_te == 0) & ~mostly_hindi
        r = {"accuracy": 100 * (p == y_te).mean(),
             "neg_right": int(((p == 1) & (y_te == 1)).sum()), "neg_wrong": int(((p == 0) & (y_te == 1)).sum()),
             "pos_right": int(((p == 0) & (y_te == 0)).sum()), "pos_wrong": int(((p == 1) & (y_te == 0)).sum()),
             "hindi_pos_n": int(hp.sum()), "hindi_pos_wrong": int(p[hp].sum()), "hindi_pos_wrong_pct": 100 * p[hp].mean(),
             "english_pos_n": int(ep.sum()), "english_pos_wrong": int(p[ep].sum()), "english_pos_wrong_pct": 100 * p[ep].mean(),
             "intercept": m.intercept_[0]}
        if name[0] in "AC":
            r["share_weight"] = m.coef_[0][0]
        out["models"][name] = r
    a = out["models"]["A. Hindi share only"]
    out["cutoff"] = -100 * a["intercept"] / a["share_weight"]
    return out


def main(zip_path):
    tweets = load(zip_path)
    seen, uniq = set(), []
    for part, t in tweets:
        c = clean(t["tokens"])
        key = " ".join(w for w, _ in c)
        if key not in seen:
            seen.add(key)
            uniq.append((part, t["uid"], t["label"], c))
    counts = defaultdict(Counter)
    for *_, c in uniq:
        for w, g in c:
            counts[w][g] += 1
    rows = []
    for part, uid, label, c in uniq:
        fx = corrected(c, counts)
        if len(fx) >= 5:
            raw = corrected(c, counts, use_original=True)
            rows.append({"part": part, "uid": uid, "label": label, "w": [w for w, _ in fx], "g": [g for _, g in fx],
                         "raw": [g for _, g in raw], "politics": bool({w for w, _ in c} & POLITICS)})
    df = pd.DataFrame(rows)
    df["n"], df["hs"], df["hs_raw"] = df.w.str.len(), df.g.map(share), df.raw.map(share)
    train, held = df[df.part == "train"], df[df.part != "train"]

    out = {"counts": {"tweets_raw": len(tweets), "unique": len(uniq), "used": len(df), "train": len(train),
                      "held_out": len(held), "words": int(df.n.sum()),
                      "tags_changed": int(sum(a != b for r in df.itertuples() for a, b in zip(r.g, r.raw)))}}
    out["tag_errors"] = {w: dict(counts[w]) for w in "love happy birthday good best congratulations".split()}
    tab = df.groupby("label").agg(tweets=("hs", "size"), mean=("hs", "mean"), median=("hs", "median"),
                                  sd=("hs", "std"), words=("n", "mean")).loc[GROUPS]
    tab.round(2).to_csv(RES / "table1_hindi_share.csv")
    out["all"] = compare(df.hs, df.label)
    out["held"] = compare(held.hs, held.label)

    # words most tied to emotion, chosen on the TRAINING part only
    pos, neg = train[train.label == "positive"], train[train.label == "negative"]
    P, N = Counter(w for ws in pos.w for w in set(ws)), Counter(w for ws in neg.w for w in set(ws))
    lang = defaultdict(Counter)
    for ws, gs in zip(df.w, df.g):
        for w, g in zip(ws, gs):
            lang[w][g] += 1
    words = pd.DataFrame([{"word": w, "language": "Hindi" if lang[w]["H"] >= lang[w]["E"] else "English",
                           "pct_positive": 100 * P[w] / len(pos), "pct_negative": 100 * N[w] / len(neg),
                           "tweets": P[w] + N[w], "grammar": w in GRAM_HI | GRAM_EN | SINGLE_OK}
                          for w in sorted(set(P) | set(N))])
    words["difference"] = words.pct_positive - words.pct_negative
    words = words.reindex(words.difference.abs().sort_values(ascending=False, kind="stable").index)
    words[words.tweets >= 10].round(3).to_csv(RES / "word_table.csv", index=False)
    cw = words[~words.grammar].reset_index(drop=True)
    cw.head(100).round(2).to_csv(RES / "top100_meaning_words.csv", index=False)
    top = list(cw.word[:100])

    # random comparison: words of similar frequency that are not in the top 100
    pool = cw.iloc[100:].sort_values("tweets", ascending=False)[["word", "tweets"]].to_numpy().tolist()
    freq = dict(zip(cw.word, cw.tweets))
    rng = np.random.default_rng(SEED)

    def random_words(chosen):
        free, picked = list(pool), []
        for w in chosen:
            near = sorted(range(len(free)), key=lambda i: abs(free[i][1] - freq[w]))[:20] if len(free) < 400 else None
            if near is None:
                k = next((i for i, x in enumerate(free) if x[1] <= freq[w]), len(free) - 1)
                near = range(max(0, k - 10), min(len(free), max(0, k - 10) + 20))
            picked.append(free.pop(int(rng.choice(list(near))))[0])
        return set(picked)

    curve = []
    for n in STEPS:
        R = set(top[:n])
        a, b = test_remove_words(held, R), test_drop_tweets(held, R)
        row = {"n": n} | {f"words_{k}": a[k] for k in ("gap", "low", "high", "d", "deleted_pct", "n_neg", "n_pos")}
        row |= {f"tweets_{k}": b[k] for k in ("gap", "low", "high", "d", "deleted_pct", "n_neg", "n_pos")}
        if n:
            rs = [random_words(top[:n]) for _ in range(REPEATS)]
            for nm, fn in (("words", test_remove_words), ("tweets", test_drop_tweets)):
                o = [fn(held, r) for r in rs]
                g = [x["gap"] for x in o]
                row |= {f"rand_{nm}_gap": np.mean(g), f"rand_{nm}_low": np.percentile(g, 2.5),
                        f"rand_{nm}_high": np.percentile(g, 97.5), f"rand_{nm}_deleted": np.mean([x["deleted_pct"] for x in o])}
        curve.append(row)
    pd.DataFrame(curve).round(3).to_csv(RES / "removal_tests.csv", index=False)
    out["curve"] = curve
    out["grammar"] = test_grammar_only(held)
    # strictest check: grammar words only, in tweets that contain none of the 100 emotional words
    out["grammar_strict"] = test_grammar_only(held[[set(top).isdisjoint(ws) for ws in held.w]])

    # robustness checks on held-out tweets
    mixed = held[(held.hs > 0) & (held.hs < 100)]
    common = [w for w in counts if sum(counts[w].values()) >= 15]
    cs = set(common)
    kept = [([g for w, g in zip(ws, gs) if w in cs], l) for ws, gs, l in zip(held.w, held.g, held.label)]
    chk = {"Main result": compare(held.hs, held.label), "Original tags, no correction": compare(held.hs_raw, held.label),
           "Only reviewed words (15+ uses)": compare([share(t) for t, _ in kept if t], [l for t, l in kept if t]),
           "Only tweets mixing both languages": compare(mixed.hs, mixed.label),
           "Tweets about politics": compare(held[held.politics].hs, held[held.politics].label),
           "Tweets not about politics": compare(held[~held.politics].hs, held[~held.politics].label)}
    out["checks"] = chk
    out["politics_pct"] = {l: 100 * df[df.label == l].politics.mean() for l in GROUPS}
    pd.DataFrame(chk).T.round(2).to_csv(RES / "robustness_checks.csv")

    out["model"] = small_models(train, held, top)
    pd.DataFrame(out["model"]["models"]).T.round(2).to_csv(RES / "model_results.csv")

    # how people say "you" in Hindi: respectful aap, neutral tum, intimate/rude tu
    forms = {"aap (respectful)": "aap aapka aapke aapki aapko aapne aapse apko apka apke apki",
             "tum (familiar)": "tum tumko tumhe tumhara tumhare tumhari tumne tumse",
             "tu (intimate or rude)": "tu tujhe tera tere teri tune tujhko tujh"}
    out["you"] = {k: {l: 100 * np.mean([not set(v.split()).isdisjoint(ws) for ws in df[df.label == l].w])
                      for l in GROUPS} for k, v in forms.items()}
    pd.DataFrame(out["you"]).T.round(2).to_csv(RES / "hindi_you_forms.csv")

    df[["uid", "part", "label", "n", "hs", "hs_raw", "politics"]].round(2).rename(
        columns={"n": "words", "hs": "hindi_share", "hs_raw": "hindi_share_original_tags"}
    ).to_csv(PROC / "tweet_measures.csv", index=False)
    (RES / "all_numbers.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
    return df


if __name__ == "__main__":
    main(sys.argv[1])
