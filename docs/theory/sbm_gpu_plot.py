# Разбор sbm_gpu_scan.csv: нормированное совпадение q = (k·a − 1)/(k − 1) (0 — как у случайной разметки, 1 — точно),
# доля стартов с q ≥ 1/2, порог по rel = c/(k/2) по пересечению этой доли с 1/2, график.
#
#   python sbm_gpu_plot.py sbm_gpu_scan.csv ../img/sbm_threshold.png
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # одна гамма, светлее — меньше n
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def threshold(rel, share):
    """rel, где доля стартов с q ≥ 1/2 впервые достигает 1/2 (линейная интерполяция)."""
    for i in range(1, len(rel)):
        if share[i - 1] < 0.5 <= share[i]:
            return rel[i - 1] + (0.5 - share[i - 1]) * (rel[i] - rel[i - 1]) / (share[i] - share[i - 1])
    return np.nan


def main():
    df = pd.read_csv(sys.argv[1])
    df["q"] = (df.k * df.agreement - 1) / (df.k - 1)
    df["q_genie"] = (df.k * df.genie - 1) / (df.k - 1)
    g = df.groupby(["k", "n", "rel"]).agg(q=("q", "median"), share=("q", lambda s: np.mean(s >= 0.5)),
                                          genie=("q_genie", "first"), runs=("q", "size")).reset_index()
    print("k     n   порог rel   порог c   медиана q при rel = 0,9 / 1,0 / 1,1   эталон при rel = 1,0")
    for (k, n), part in g.groupby(["k", "n"]):
        part = part.sort_values("rel")
        rel_star = threshold(part.rel.values, part.share.values)
        at = {round(r, 2): q for r, q in zip(part.rel, part.q)}
        genie = part.loc[np.isclose(part.rel, 1.0), "genie"]
        print(f"{k} {n:6d}   {rel_star:8.3f}   {rel_star * k / 2:7.3f}   "
              f"{at.get(0.9, np.nan):.3f} / {at.get(1.0, np.nan):.3f} / {at.get(1.1, np.nan):.3f}"
              f"   {genie.iloc[0] if len(genie) else np.nan:.3f}")

    ks = sorted(g.k.unique())
    ns = sorted(g.n.unique())
    fig, axes = plt.subplots(2, len(ks), figsize=(3.2 * len(ks), 5.6), sharex=True, sharey=True)
    for col, k in enumerate(ks):
        part = g[g.k == k]
        for row, (field, label) in enumerate([("share", "доля стартов,\nдошедших до посаженного"),
                                              ("q", "совпадение с посаженным\n(медиана, 0 — случайно)")]):
            ax = axes[row, col]
            for color, n in zip(RAMP[-len(ns):], ns):
                line = part[part.n == n].sort_values("rel")
                ax.plot(line.rel, line[field], color=color, lw=2, marker="o", ms=4, label=f"n = {n}")
            if field == "q":
                genie = part.groupby("rel").genie.mean()
                ax.plot(genie.index, genie.values, color=MUTED, lw=1.5, ls="--", label="эталон")
            ax.axvline(1.0, color=MUTED, lw=1, ls=":")
            ax.grid(color=GRID, lw=0.8)
            ax.set_ylim(-0.05, 1.05)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(colors=MUTED)
            if col == 0:
                ax.set_ylabel(label, color=MUTED)
            if row == 0:
                ax.set_title(f"k = {k}", color=INK, fontsize=11)
            else:
                ax.set_xlabel("c / (k/2)", color=MUTED)
    axes[1, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(sys.argv[2], dpi=150)


if __name__ == "__main__":
    main()
