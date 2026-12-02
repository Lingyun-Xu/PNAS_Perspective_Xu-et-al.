#!/usr/bin/env python3
"""Main-text Fig. 3 with the revised sel3800 (the 3,800 plant proteins selected against the baseline library) and the
updated homologs distance (14 Nov 2026). Same bins, contour levels, colour maps, curve and layout as
fig3_s13_panels.py and fig34_suggested_layout.py; only the data change.

Data: set2_selection_states.py evaluation table (Dataset S12, folder FigS13): the 175,796 candidates never selected.
  x   nearest structure template distance to (A) the baseline library (September 2026 PDB without pdb3825), (B) the
      baseline plus pdb3825 (= September 2026 PDB), (C) the baseline plus the 3,800 selected proteins
  y   homologs distance = mean distance to the other candidates still in the candidate pool: the full pool of 179,596
      in A and B (pdb3825 sequences are not candidates, so adding them does not change the pool), and the pool after
      the 3,800 selected proteins left it (175,796) in C
  D = B - A, E = C - A (difference of -log binned probability); F = % of the 175,796 whose x decreases by more than
  0 (first point) or by at least each value, B and C against A.
Outputs (<root>/Fig3/set2_updated_20261114/): Fig3A-F.png (unlabelled, as the earlier single panels), the two colour
bars, Fig3_set2_labeled.png/.pdf (labelled preview in the 13 Nov layout), Fig3_set2_numbers.tsv, Fig3F_curve.tsv.
Usage: python fig3_set2_panels.py <evaluation.parquet> <updated_maintext_figure dir>"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig3_s13_panels as f3  # noqa: E402
import fig34_suggested_layout as lay  # noqa: E402


def numbers(base, real, ai, y_full, y_after, groups):
    rows = []
    for arm, x, y in (("A baseline", base, y_full), ("B + pdb3825 (experimental)", real, y_full),
                      ("C + 3,800 AI-selected", ai, y_after)):
        gain = base - x
        r = {"panel": arm, "n": len(x), "median x": np.median(x), "mean x": x.mean(), "median y": np.median(y),
             "outside x 0-6 or y 2-7": int(((x < 0) | (x > 6) | (y < 2) | (y > 7)).sum())}
        if arm[0] != "A":
            r.update({"decreased %": (gain > 1e-4).mean() * 100, "decreased by >= 0.1 %": (gain >= 0.1).mean() * 100,
                      "decreased by >= 0.5 %": (gain >= 0.5).mean() * 100,
                      "decreased by >= 1.0 %": (gain >= 1.0).mean() * 100, "mean decrease": gain.mean(),
                      "median decrease among decreased": np.median(gain[gain > 1e-4]),
                      "within 1.9 %": (x < 1.9).mean() * 100})
        rows.append(r)
        if arm[0] != "A":
            for g in sorted(set(groups)):
                m = groups == g
                gg = gain[m]
                rows.append({"panel": f"{arm} | {g}", "n": int(m.sum()), "median x": np.median(x[m]),
                             "decreased %": (gg > 1e-4).mean() * 100, "decreased by >= 0.5 %": (gg >= 0.5).mean() * 100,
                             "mean decrease": gg.mean()})
    return pd.DataFrame(rows)


def labelled(base, real, ai, y_full, y_after, out):
    W, L, g, w = 7.0, 0.50, 0.26, 1.80
    h = w / 1.5
    y2 = 0.50
    y1 = y2 + h + 0.64
    H = y1 + h + 0.27
    xs = [L, L + w + g, L + 2 * (w + g)]
    P = lay.Page(W, H)

    def letter(x, y, s):
        P.text(x - 0.14, y + h + 0.05, s, fontsize=lay.LET, fontweight="bold", va="bottom")

    heads = (("Baseline library", "black"), ("+ 3,825 experimental", "black"), ("+ 3,800 AI-selected", lay.AI))
    for k, (x, y, (head, col), name) in enumerate(zip((base, real, ai), (y_full, y_full, y_after), heads, "ABC")):
        ax = P.ax(xs[k], y1, w, h)
        cs = lay.density(ax, x, y)
        lay.map_axes(ax, ylabels=k == 0)
        ax.set_title(head, fontsize=lay.HEAD, pad=4, color=col)
        if k == 0:
            ax.set_ylabel("Homologs distance", fontsize=lay.FS, labelpad=2)
        letter(xs[k], y1, name)
    P.text(xs[0] + (xs[2] + w - xs[0]) / 2, y1 - 0.15, "Nearest structure template distance", ha="center", va="top")
    lay.colorbar(P, cs, P.ax(xs[2] + w + 0.07, y1, 0.08, h), "free")
    for k, (x, y, head, name) in enumerate(((real, y_full, "B − A", "D"), (ai, y_after, "C − A", "E"))):
        ax = P.ax(xs[k], y2, w, h)
        cs = lay.difference(ax, x, y, base, y_full)
        lay.map_axes(ax, ylabels=k == 0)
        ax.set_title(head, fontsize=lay.HEAD, pad=4)
        if k == 0:
            ax.set_ylabel("Homologs distance", fontsize=lay.FS, labelpad=2)
        letter(xs[k], y2, name)
    P.text(xs[0] + (xs[1] + w - xs[0]) / 2, y2 - 0.15, "Nearest structure template distance", ha="center", va="top")
    lay.colorbar(P, cs, P.ax(xs[1] + w + 0.07, y2, 0.08, h), "diff")
    xf, wf = 5.32, 1.60
    ax = P.ax(xf, y2, wf, h)
    f3.s13f_draw(ax, base, real, ai, lw=1.2, labels=("Experimental", "AI-selected"))
    lay.style(ax, [0, 0.5, 1.0, 1.5, 2.0], [], [0, 10, 20, 30, 40], [])
    ax.set_xticklabels(["0", "0.5", "1.0", "1.5", "2.0"])
    ax.set_xlabel("Decrease in nearest\nstructure template distance", fontsize=lay.FS, labelpad=2)
    ax.set_ylabel("Plant proteins (%)", fontsize=lay.FS, labelpad=2)
    ax.legend(frameon=False, fontsize=lay.FS, loc="upper right", handlelength=1.5)
    letter(xf - 0.14, y2, "F")
    P.save(out)


def main():
    ev = pd.read_parquet(sys.argv[1])
    root = Path(sys.argv[2])
    out = root / "Fig3" / "set2_updated_20261114"
    out.mkdir(parents=True, exist_ok=True)
    base, real, ai = (ev[k].to_numpy(float) for k in ("base", "real", "ai"))
    y_full, y_after = ev.d_avg_full.to_numpy(float), ev.d_avg_after.to_numpy(float)
    assert len(ev) == 175796, len(ev)
    f3.density(base, y_full, out / "Fig3A.png")
    f3.density(real, y_full, out / "Fig3B.png")
    f3.density(ai, y_after, out / "Fig3C.png")
    f3.difference(real, y_full, base, y_full, out / "Fig3D.png")
    f3.difference(ai, y_after, base, y_full, out / "Fig3E.png")
    f3.colorbar("free", out / "Fig3_colorbar_free_energy.png")
    f3.colorbar("diff", out / "Fig3_colorbar_difference.png")
    fig = plt.figure(figsize=(12, 8), dpi=700)
    ax = fig.add_axes([0.08, 0.1, 0.88, 0.85])
    curve = f3.s13f_draw(ax, base, real, ai, lw=f3.S13F_LW)
    for side in ("top", "bottom", "left", "right"):
        ax.spines[side].set_linewidth(5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", width=5, length=6, labelbottom=False, labelleft=False)
    if ax.get_legend():
        ax.get_legend().remove()
    plt.savefig(out / "Fig3F.png", dpi=700)
    plt.close(fig)
    pd.DataFrame({"decrease at least": f3.S13F_GRID, "experimental (pdb3825) %": curve["real"],
                  "AI-selected (sel3800) %": curve["ai"]}).to_csv(out / "Fig3F_curve.tsv", sep="\t", index=False)
    numbers(base, real, ai, y_full, y_after, ev.genus_group.to_numpy()).to_csv(
        out / "Fig3_set2_numbers.tsv", sep="\t", index=False, float_format="%.4f")
    labelled(base, real, ai, y_full, y_after, out / "Fig3_set2_labeled")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
