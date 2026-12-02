#!/usr/bin/env python3
"""Suggested layouts of the labelled main-text Fig. 3 and Fig. 4 (13 Nov 2026), sized for the PNAS two-column width
(7.0 in, 17.8 cm), Arial 7 pt. Short column headers; definitions stay in the legends. Same data, bins, contour levels
and colour maps as the single panels (plotting functions of fig3_s13_panels.py).
  Fig. 3  data of the current legend: the 175,537 evaluated plant proteins (Dataset S12, FigS13/evaluation_distances)
          row 1  A baseline library, B + 3,825 experimental, C + 3,800 AI-selected; free-energy colour bar
          row 2  D B - A, E C - A; difference colour bar; F share brought closer by at least each decrease
  Fig. 4  AFDB v6 runs (data/fig4_v6_results): rows thermostability, MaveDB, mdCATH; columns template library,
          + round 1, + all rounds (density) and round 1, all rounds (change from the template library)
Headers of AI-selected additions are orange, the colour of the AI-selected curve in Fig. 3F.
Usage: python fig34_suggested_layout.py <SI_2026/datasets> <updated_maintext_figure dir> [fig3|fig4]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig3_s13_panels as f3  # noqa: E402

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42})
FS, HEAD, LET, LW, TL = 7, 7.5, 9, 0.6, 2.2       # tick/label size, header size, panel letter size, line width, tick
AI = f3.LINE_COLORS["ai"]
TAG = "suggested_11132026_labeled"


class Page:
    """figure with axes and text placed in inches from the lower left corner"""

    def __init__(self, W, H):
        self.W, self.H = W, H
        self.fig = plt.figure(figsize=(W, H))

    def ax(self, x, y, w, h):
        return self.fig.add_axes([x / self.W, y / self.H, w / self.W, h / self.H])

    def text(self, x, y, s, **kw):
        kw.setdefault("fontsize", FS)
        return self.fig.text(x / self.W, y / self.H, s, **kw)

    def hline(self, x0, x1, y):
        self.fig.add_artist(Line2D([x0 / self.W, x1 / self.W], [y / self.H, y / self.H], lw=LW, color="black"))

    def save(self, out):
        for ext in ("png", "pdf"):
            self.fig.savefig(f"{out}.{ext}", dpi=600)
        plt.close(self.fig)


def style(ax, xmajor, xminor, ymajor, yminor, ylabels=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.patch.set_alpha(0)
    ax.xaxis.set_major_locator(FixedLocator(xmajor))
    ax.xaxis.set_minor_locator(FixedLocator(xminor))
    ax.yaxis.set_major_locator(FixedLocator(ymajor))
    ax.yaxis.set_minor_locator(FixedLocator(yminor))
    ax.tick_params(which="major", width=LW, length=TL, labelsize=FS, pad=1.5, labelleft=ylabels)
    ax.tick_params(which="minor", width=LW, length=TL * 0.6)


def map_axes(ax, ylabels=True):
    ax.set_xlim(0, 6)
    ax.set_ylim(2, 7)
    style(ax, [0, 2, 4, 6], [1, 3, 5], [3, 5, 7], [2, 4, 6], ylabels)


def density(ax, x, y):
    ax.set_rasterization_zorder(1.5)       # contours (zorder 1) rasterized in the PDF; axes, ticks and text stay vector
    return f3.free_energy_plot(x, y, ax, vmax=f3.VMAX, cmap=f3.custom_cmap)


def difference(ax, x, y, x0, y0):
    ax.set_rasterization_zorder(1.5)
    return f3.free_energy_plot_difference(x, y, x0, y0, ax, vmax=f3.VMAX, cmap="seismic")


def colorbar(page, cs, cax, kind, orientation="vertical", label=True):
    if kind == "free":
        ticks, minor, text = range(0, f3.VMAX + 1), [], "−log(probability)"
    else:
        ticks, minor, text = range(-f3.VMAX, f3.VMAX + 1, 3), [], "Δ −log(probability)"
    cb = page.fig.colorbar(cs, cax=cax, ticks=list(ticks), orientation=orientation)
    cb.outline.set_linewidth(LW)
    cb.ax.tick_params(which="major", width=LW, length=TL, labelsize=FS, pad=1.5)
    cb.ax.tick_params(which="minor", length=0)
    cb.ax.set_xticklabels([str(t).replace("-", "−") for t in ticks]) if orientation == "horizontal" else \
        cb.ax.set_yticklabels([str(t).replace("-", "−") for t in ticks])
    if label:
        cb.set_label(text, fontsize=FS, labelpad=2)
    return cb


# ======================================================================================================== Fig. 3
def fig3(D, ROOT):
    ev = pd.read_parquet(D / "Dataset_S12_source_data_SI_figures/FigS13/evaluation_distances.parquet")
    base, real, ai, hom = (ev[k].to_numpy(float) for k in ("base_3800", "real_3800", "ai_3800", "d_average_homolog"))
    assert len(ev) == 175537, len(ev)
    W, L, g, w = 7.0, 0.50, 0.26, 1.80
    h = w / 1.5
    y2 = 0.50
    y1 = y2 + h + 0.64
    H = y1 + h + 0.27
    xs = [L, L + w + g, L + 2 * (w + g)]
    P = Page(W, H)

    def letter(x, y, s):
        P.text(x - 0.14, y + h + 0.05, s, fontsize=LET, fontweight="bold", va="bottom")

    # row 1
    heads = (("Baseline library", "black"), ("+ 3,825 experimental", "black"), ("+ 3,800 AI-selected", AI))
    for k, (x, (head, col), name) in enumerate(zip((base, real, ai), heads, "ABC")):
        ax = P.ax(xs[k], y1, w, h)
        cs = density(ax, x, hom)
        map_axes(ax, ylabels=k == 0)
        ax.set_title(head, fontsize=HEAD, pad=4, color=col)
        if k == 0:
            ax.set_ylabel("Homologs distance", fontsize=FS, labelpad=2)
        letter(xs[k], y1, name)
    P.text(xs[0] + (xs[2] + w - xs[0]) / 2, y1 - 0.15, "Nearest structure template distance", ha="center", va="top")
    colorbar(P, cs, P.ax(xs[2] + w + 0.07, y1, 0.08, h), "free")

    # row 2
    for k, (x, head, name) in enumerate(((real, "B − A", "D"), (ai, "C − A", "E"))):
        ax = P.ax(xs[k], y2, w, h)
        cs = difference(ax, x, hom, base, hom)
        map_axes(ax, ylabels=k == 0)
        ax.set_title(head, fontsize=HEAD, pad=4)
        if k == 0:
            ax.set_ylabel("Homologs distance", fontsize=FS, labelpad=2)
        letter(xs[k], y2, name)
    P.text(xs[0] + (xs[1] + w - xs[0]) / 2, y2 - 0.15, "Nearest structure template distance", ha="center", va="top")
    colorbar(P, cs, P.ax(xs[1] + w + 0.07, y2, 0.08, h), "diff")

    xf, wf = 5.32, 1.60
    ax = P.ax(xf, y2, wf, h)
    f3.s13f_draw(ax, base, real, ai, lw=1.2, labels=("Experimental", "AI-selected"))
    style(ax, [0, 0.5, 1.0, 1.5, 2.0], [], [0, 10, 20, 30, 40], [])
    ax.set_xticklabels(["0", "0.5", "1.0", "1.5", "2.0"])
    ax.set_xlabel("Decrease in nearest\nstructure template distance", fontsize=FS, labelpad=2)
    ax.set_ylabel("Plant proteins (%)", fontsize=FS, labelpad=2)
    ax.legend(frameon=False, fontsize=FS, loc="upper right", handlelength=1.5)
    letter(xf - 0.14, y2, "F")
    out = ROOT / "Fig3" / f"Fig3_{TAG}"
    P.save(out)
    print(f"{out}.png/.pdf  {W} x {H:.2f} in; panels {w:.2f} x {h:.2f} in; n = {len(ev):,}")


# ======================================================================================================== Fig. 4
ROWS = [("thermostability", "Thermostability", "Nearest thermostability template distance", 20, "ABCDE"),
        ("mavedb", "MaveDB", "Nearest function template distance", 40, "FGHIJ"),
        ("mdcath", "mdCATH", "Nearest dynamic template distance", 20, "KLMNO")]


def fig4(ROOT):
    RES = ROOT / "data" / "fig4_v6_results"
    W, L, g, G, R = 7.0, 0.62, 0.17, 0.30, 0.08
    w = (W - L - R - 3 * g - G) / 5
    h = w / 1.5
    xs = [L, L + w + g, L + 2 * (w + g)]
    xs += [xs[2] + w + G, xs[2] + 2 * w + G + g]
    pitch, y3 = h + 0.55, 0.72
    ys = [y3 + 2 * pitch, y3 + pitch, y3]
    top = ys[0] + h
    H = top + 0.42
    P = Page(W, H)
    cs_free = cs_diff = None
    for i, (tag, name, xlabel, last, letters) in enumerate(ROWS):
        z = np.load(RES / f"{tag}_states.npz")
        st = {r: (z[f"d_min_r{r}"].astype(float), z[f"d_avg_r{r}"].astype(float)) for r in (0, 1, last)}
        y = ys[i]
        for k in range(5):
            ax = P.ax(xs[k], y, w, h)
            if k < 3:
                cs_free = density(ax, *st[(0, 1, last)[k]])
            else:
                cs_diff = difference(ax, *st[(1, last)[k - 3]], *st[0])
            map_axes(ax, ylabels=k == 0)
            if k == 0:
                ax.set_ylabel("Homologs distance", fontsize=FS, labelpad=2)
            P.text(xs[k] - 0.10, y + h + 0.04, letters[k], fontsize=LET, fontweight="bold", va="bottom")
        P.text(xs[0] + (xs[4] + w - xs[0]) / 2, y - 0.14, xlabel, ha="center", va="top")
        P.text(0.10, y + h / 2, name, rotation=90, ha="center", va="center", fontsize=HEAD, fontweight="bold")
    # column headers: sub-headers on the line of the panel letters, group headers above a rule
    subs = (("Template library", "black"), ("+ round 1", AI), ("+ all rounds", AI), ("Round 1", "black"),
            ("All rounds", "black"))
    for k, (s, col) in enumerate(subs):
        P.text(xs[k] + w / 2, top + 0.04, s, ha="center", va="bottom", fontsize=HEAD, color=col)
    for (a, b), s in (((0, 2), "Density"), ((3, 4), "Change from template library")):
        P.hline(xs[a], xs[b] + w, top + 0.23)
        P.text((xs[a] + xs[b] + w) / 2, top + 0.27, s, ha="center", va="bottom", fontsize=HEAD)
    # colour bars, horizontal, under each column group, with the label to their left
    cw, ch, cy = 1.45, 0.06, 0.30
    for (a, b), cs, kind, text in (((0, 2), cs_free, "free", "−log(probability)"),
                                    ((3, 4), cs_diff, "diff", "Δ −log(probability)")):
        cx = (xs[a] + xs[b] + w) / 2 - cw / 2 + 0.35
        colorbar(P, cs, P.ax(cx, cy, cw, ch), kind, orientation="horizontal", label=False)
        P.text(cx - 0.08, cy + ch / 2, text, ha="right", va="center")
    out = ROOT / "Fig4" / f"Fig4_{TAG}"
    P.save(out)
    print(f"{out}.png/.pdf  {W} x {H:.2f} in; panels {w:.2f} x {h:.2f} in")


if __name__ == "__main__":
    D, ROOT = Path(sys.argv[1]), Path(sys.argv[2])
    which = sys.argv[3] if len(sys.argv) > 3 else "both"
    if which in ("fig3", "both"):
        fig3(D, ROOT)
    if which in ("fig4", "both"):
        fig4(ROOT)
