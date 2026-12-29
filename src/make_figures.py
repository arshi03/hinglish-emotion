"""Draw every figure in the report from the files in results/ and data/processed/.
Run after analysis.py:  python src/make_figures.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
J = json.loads((RES / "all_numbers.json").read_text())
COL = {"negative": "#C2502E", "neutral": "#7A7A7A", "positive": "#2468A8"}
INK, SOFT = "#222222", "#6B6B6B"
W = 3.4   # one report column, in inches
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                     "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "legend.fontsize": 7.2, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT,
                     "axes.linewidth": .7, "savefig.dpi": 300, "text.color": INK, "axes.labelcolor": INK})
MASK = {"chutiye": "ch*tiye", "chutiya": "ch*tiya", "bc": "b* (abuse)"}


def save(fig, name):
    fig.savefig(FIG / name)
    return fig


def fig1():
    c = J["counts"]
    steps = [("Data", f"{c['tweets_raw']:,} labelled Hinglish tweets"),
             ("Clean", f"remove links, repeats, etc. ({c['used']:,} left)"),
             ("Fix tags", "correct words the tool got wrong"),
             ("Measure", "Hindi share of every tweet"),
             ("Choose words", f"100 most emotional, from {c['train']:,} tweets"),
             ("Test", f"three tests on {c['held_out']:,} other tweets"),
             ("Predict", "a small model tries to guess the emotion")]
    fig, ax = plt.subplots(figsize=(W, 2.6))
    ax.set(xlim=(0, 10), ylim=(-1, 6)); ax.axis("off")
    for i, (a, b) in enumerate(steps):
        y = 5 - i
        last = i == 6
        ax.add_patch(FancyBboxPatch((.15, y + .16), 9.7, .66, boxstyle="round,pad=0,rounding_size=.12",
                                    fc="#E3EDF7" if not last else "#2468A8", ec="#2468A8", lw=.7))
        ax.text(.4, y + .49, f"{i+1}. {a}", va="center", weight="bold", fontsize=7.4, color="white" if last else INK)
        ax.text(3.75, y + .49, b, va="center", fontsize=7.1, color="white" if last else INK)
        if i < 6:
            ax.annotate("", (5, y - .19), (5, y + .16), arrowprops=dict(arrowstyle="-|>", color=SOFT, lw=.8, mutation_scale=7))
    fig.subplots_adjust(0, 0, 1, 1)
    return save(fig, "fig1_workflow.png")


def fig2():
    d = pd.read_csv(ROOT / "data/processed/tweet_measures.csv")
    fig, axs = plt.subplots(3, 1, figsize=(W, 2.9), sharex=True, sharey=True)
    bins = np.arange(0, 101, 10)
    for ax, g in zip(axs, ["negative", "neutral", "positive"]):
        x = d.hindi_share[d.label == g]
        ax.hist(x, bins, weights=np.full(len(x), 100 / len(x)), color=COL[g], ec="white", lw=.6)
        ax.axvline(x.mean(), color=INK, lw=1, ls="--")
        ax.set_ylim(0, 48)
        ax.text(2, 45, g.capitalize(), va="top", weight="bold", color=COL[g] if g != "neutral" else "#5A5A5A")
        side = 1 if g == "positive" else -1
        ax.text(x.mean() + 1.8 * side, 45, f"average {x.mean():.0f}%", ha="left" if side > 0 else "right", va="top", fontsize=7.2)
    axs[1].set_ylabel("Tweets in the group (%)")
    axs[2].set_xlabel("Hindi share of the tweet (%)")
    axs[2].set_xticks(range(0, 101, 20))
    fig.subplots_adjust(.13, .135, .98, .99, hspace=.14)
    return save(fig, "fig2_distribution.png")


def fig3():
    t = pd.read_csv(RES / "top100_meaning_words.csv")
    p, n = t[t.difference > 0].head(9), t[t.difference < 0].head(9)
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.35), sharex=True)
    for ax, q, g in ((axs[0], n, "negative"), (axs[1], p, "positive")):
        y = np.arange(len(q))[::-1]
        ax.barh(y, q.difference.abs(), color=[COL[g] if l == "Hindi" else "white" for l in q.language],
                ec=COL[g], hatch=None, lw=.9, height=.68)
        ax.set_yticks(y, [MASK.get(w, w) for w in q.word]); ax.tick_params(axis="y", length=0)
        ax.set_title(f"More in {g} tweets", loc="left", color=COL[g], weight="bold", fontsize=7.6, x=-.28 if g == "negative" else -.42)
        ax.set_xlim(0, 18); ax.set_xticks([0, 5, 10, 15])
    fig.supxlabel("Difference in use (percentage points)", fontsize=8, y=.075)
    h = [plt.Rectangle((0, 0), 1, 1, fc=SOFT, ec=SOFT), plt.Rectangle((0, 0), 1, 1, fc="white", ec=SOFT)]
    fig.legend(h, ["Hindi word", "English word"], ncols=2, loc="lower center", bbox_to_anchor=(.5, -.02), handlelength=1.2)
    fig.subplots_adjust(.17, .235, .985, .92, wspace=.72)
    return save(fig, "fig3_words.png")


def fig4():
    c = pd.DataFrame(J["curve"])
    fig, ax = plt.subplots(figsize=(W, 2.55))
    for k, col, m, ls, lab in (("words", "#2468A8", "o", "-", "Test 1: delete the words"),
                               ("tweets", "#C2502E", "s", "-", "Test 2: drop whole tweets")):
        ax.fill_between(c.n, c[k + "_low"], c[k + "_high"], color=col, alpha=.15, lw=0)
        ax.plot(c.n, c[k + "_gap"], color=col, marker=m, ms=4, lw=1.6, ls=ls, label=lab)
    r = c[c.n > 0]
    ax.plot([0, *r.n], [c.words_gap[0], *r.rand_words_gap], color=SOFT, lw=1.2, ls=":", marker="^", ms=3.2,
            label="Test 1 with random words")
    ax.set(ylim=(0, 41), xlim=(-3, 104), xlabel="Emotional words removed", ylabel="Negative − positive gap\n(percentage points)")
    ax.set_xticks([0, 10, 25, 50, 75, 100]); ax.set_yticks(range(0, 41, 10))
    ax.legend(loc="lower left", handlelength=2.4, borderaxespad=.1)
    fig.subplots_adjust(.165, .155, .985, .98)
    return save(fig, "fig4_removal_tests.png")


def fig5():
    g = J["grammar"]
    rows = [("Main result", J["checks"]["Main result"]), ("Test 1: 100 words deleted", None),
            ("Test 2: their tweets dropped", None), ("Test 3: grammar words only", g)]
    last = J["curve"][-1]
    rows[1] = (rows[1][0], {k: last["words_" + k] for k in ("gap", "low", "high")})
    rows[2] = (rows[2][0], {k: last["tweets_" + k] for k in ("gap", "low", "high")})
    ch = J["checks"]
    rows += [("Original tags kept", ch["Original tags, no correction"]), ("Reviewed words only", ch["Only reviewed words (15+ uses)"]),
             ("Mixed-language tweets only", ch["Only tweets mixing both languages"]),
             ("Political tweets", ch["Tweets about politics"]), ("Non-political tweets", ch["Tweets not about politics"])]
    fig, ax = plt.subplots(figsize=(W, 2.5))
    y = np.arange(len(rows))[::-1]
    for i, (yy, (_, r)) in enumerate(zip(y, rows)):
        col = INK if i == 0 else "#2468A8" if i < 4 else "#8A5A00"
        ax.plot([r["low"], r["high"]], [yy, yy], color=col, lw=1.6)
        ax.plot(r["gap"], yy, marker="D" if i == 0 else "o" if i < 4 else "s", color=col, ms=4.5)
        ax.text(43, yy, f"{r['gap']:.1f}", va="center", ha="left", fontsize=7.2)
    ax.axvline(0, color=SOFT, lw=.8)
    ax.axhline(4.5, color="#CCCCCC", lw=.6)
    ax.set_yticks(y, [a for a, _ in rows]); ax.tick_params(axis="y", length=0)
    ax.set(xlim=(-1, 42), xlabel="Gap (percentage points, 95% interval)")
    ax.grid(axis="x", color="#E6E6E6", lw=.6); ax.set_axisbelow(True)
    fig.subplots_adjust(.455, .16, .91, .985)
    return save(fig, "fig5_all_checks.png")


def fig6():
    d = pd.DataFrame(J["you"])
    fig, ax = plt.subplots(figsize=(W, 1.9))
    names = ["aap\n(respectful)", "tum\n(familiar)", "tu\n(intimate or rude)"]
    for i, (g, hatch) in enumerate((("negative", ""), ("positive", "////"))):
        b = ax.bar(np.arange(3) + (i - .5) * .36, d.loc[g], .34, color=COL[g], ec="white", hatch=hatch, lw=.5, label=g.capitalize() + " tweets")
        ax.bar_label(b, [f"{v:.1f}" for v in d.loc[g]], fontsize=7.2, padding=1.5)
    ax.set_xticks(range(3), names); ax.tick_params(axis="x", length=0)
    ax.set(ylim=(0, 18.5), ylabel="Tweets using it (%)"); ax.set_yticks([0, 5, 10, 15])
    ax.legend(loc="upper center", ncols=1, bbox_to_anchor=(.5, 1.04), handlelength=1.4)
    fig.subplots_adjust(.13, .2, .99, .98)
    return save(fig, "fig6_hindi_you.png")


def fig7():
    m = J["model"]["models"]
    names = ["A. Hindi\nshare only", "B. 100\nwords", "C. Both\ntogether"]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.0))
    acc = [r["accuracy"] for r in m.values()]
    axs[0].bar(range(3), acc, .62, color="#2468A8")
    axs[0].axhline(J["model"]["guess"], color=INK, ls="--", lw=1)
    axs[0].set_title("Correct answers (%)", loc="left", x=-.2)
    bad = [r["hindi_pos_wrong_pct"] for r in m.values()]
    axs[1].bar(range(3), bad, .62, color="#C2502E")
    axs[1].set_title("Hindi positives misread (%)", loc="left", x=-.2)
    for ax, v in zip(axs, (acc, bad)):
        for i, x in enumerate(v):
            ax.text(i, x + 1.5, f"{x:.0f}", ha="center", fontsize=7.4)
        ax.set_ylim(0, 100); ax.set_xticks(range(3), names, fontsize=7); ax.tick_params(axis="x", length=0)
    fig.subplots_adjust(.085, .2, .995, .885, wspace=.27)
    return save(fig, "fig7_model.png")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        plt.close(f())
    print("Figures saved in", FIG.name)
