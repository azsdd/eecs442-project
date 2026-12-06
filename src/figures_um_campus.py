"""Figures for the real campus photo evaluation (run after eval_um_photos.py).

  python -I src/figures_um_campus.py

Writes results/figures/fig_um_campus_photos.png (every scored photo with each model's verdict),
fig_um_campus_categories.png (accuracy by item category) and fig_um_campus_confidence.png (calibrated confidence
on item photos vs photos with no item, with each model's abstention threshold).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageOps

from common import FIGURES, RESULTS, ROOT, read_csv

OUT = RESULTS / "um_campus"
PHOTOS = ROOT / "data/um_campus_photos"
# Project figure palette (analyze_extensions.py) + status colours, which always carry a glyph.
PAL = dict(blue="#2a78d6", orange="#eb6834", ink="#0b0b0b", ink2="#52514e", grid="#e1e0d9", axis="#c3c2b7",
           surface="#fcfcfb", good="#0aac23", critical="#dc3c3d")
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # sequential, light -> dark
MODEL_ORDER = ["deit_direct", "deit_twostage", "dinov2", "dino_food", "clip_vitl14"]
CATS = [("recyclables", "Recyclables"), ("compostable paper", "Compostable paper\n(napkin, towels, plates)"),
        ("plant material", "Plant material"), ("landfill items", "Landfill items\n(bag, paper cup)")]
GLYPH_FONT = ["Segoe UI Symbol", "DejaVu Sans"]  # Segoe UI has no check/ballot-x glyphs
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "savefig.dpi": 200,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
                     "figure.facecolor": PAL["surface"], "axes.facecolor": PAL["surface"]})


def _luminance(rgb) -> float:
    c = np.asarray(rgb[:3], dtype=float)
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def text_on(fill) -> str:
    """White or ink, whichever contrasts more with the fill (labels inside a coloured cell)."""
    lum, ink = _luminance(fill), _luminance(matplotlib.colors.to_rgb(PAL["ink"]))
    return "white" if 1.05 / (lum + 0.05) >= (lum + 0.05) / (ink + 0.05) else PAL["ink"]


def thumb(name: str, size: int = 320) -> Image.Image:
    with Image.open(PHOTOS / name) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    s = min(im.size)
    left, top = (im.width - s) // 2, (im.height - s) // 2
    return im.crop((left, top, left + s, top + s)).resize((size, size), Image.LANCZOS)


def fig_photos(review: list[dict], pp: pd.DataFrame, labels: dict) -> None:
    scored = [r for r in review if r["scored"] == "yes"]
    order = {c: k for k, (c, _) in enumerate(CATS)}
    base = pp[(pp["shift"] == "none") & (pp.scored == "yes")]
    ok = base.assign(ok=base.pred == base.bin).groupby(["id", "model"]).ok.mean()
    cat_of = base.drop_duplicates("id").set_index("id").category
    scored.sort(key=lambda r: (order[cat_of[r["id"]]], r["id"]))
    cols = 6
    rows = int(np.ceil(len(scored) / cols))
    row_in = 2.75  # inches per row: title, photo, gap, squares, gap
    fig = plt.figure(figsize=(cols * 2.05, rows * row_in + 0.9))
    fig.text(0.012, 0.985, "Every scored campus photo and each model's bin (majority of three seeds)",
             fontsize=12, fontweight="bold", color=PAL["ink"], va="top")
    names = "  ·  ".join(f"{k + 1} {labels[m]}" for k, m in enumerate(MODEL_ORDER))
    fig.text(0.012, 0.958, f"Squares, left to right: {names}.   ✓ right bin   ✗ wrong bin",
             fontsize=7.6, color=PAL["ink2"], va="top", fontfamily=GLYPH_FONT)
    top = 1 - 0.9 / (rows * row_in + 0.9)
    for k, r in enumerate(scored):
        row, col = divmod(k, cols)
        h = top / rows
        ax = fig.add_axes([0.012 + col * (0.976 / cols), top - (row + 1) * h + 0.25 * h, 0.976 / cols - 0.012, 0.63 * h])
        ax.imshow(thumb(r["photo"]))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{r['item']}\n→ {r['bin']}", fontsize=7.8, fontweight="normal", color=PAL["ink"], pad=3,
                     linespacing=1.15)
        mk = fig.add_axes([0.012 + col * (0.976 / cols), top - (row + 1) * h + 0.07 * h, 0.976 / cols - 0.012, 0.14 * h])
        mk.set_xlim(0, 5)
        mk.set_ylim(0, 1)
        mk.axis("off")
        for j, m in enumerate(MODEL_ORDER):
            good = ok.get((r["id"], m), np.nan) >= 0.5
            mk.add_patch(FancyBboxPatch((j + 0.12, 0.08), 0.76, 0.84, boxstyle="round,pad=0,rounding_size=0.12",
                                        facecolor=PAL["good"] if good else PAL["critical"], edgecolor="none"))
            mk.text(j + 0.5, 0.48, "✓" if good else "✗", ha="center", va="center", color="white", fontsize=9,
                    fontweight="bold", fontfamily=GLYPH_FONT)
    fig.savefig(FIGURES / "fig_um_campus_photos.png", facecolor=PAL["surface"])
    plt.close(fig)


def fig_categories(bd: pd.DataFrame, labels: dict) -> None:
    scopes = [("all", "All photos")] + [(c, lab) for c, lab in CATS]
    n = bd.drop_duplicates("scope").set_index("scope").n
    grid = np.array([[bd[(bd.model == m) & (bd.scope == s)]["mean"].iloc[0] for s, _ in scopes] for m in MODEL_ORDER])
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    fig, ax = plt.subplots(figsize=(8.6, 3.3))
    # leave a gap between the "all" column and the category columns
    xs = np.array([0, 1.25, 2.25, 3.25, 4.25])
    for i in range(len(MODEL_ORDER)):
        for j, x in enumerate(xs):
            v = grid[i, j]
            ax.add_patch(FancyBboxPatch((x + 0.03, i + 0.05), 0.94, 0.9, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor=cmap(v), edgecolor="none"))
            ax.text(x + 0.5, i + 0.5, f"{v:.0%}", ha="center", va="center", fontsize=9.5, color=text_on(cmap(v)))
    ax.set_xlim(-0.02, xs[-1] + 1.02)
    ax.set_ylim(len(MODEL_ORDER), 0)
    ax.set_xticks(xs + 0.5)
    ax.set_xticklabels([f"{lab}\nn = {n[s]}" for s, lab in scopes], fontsize=8.2, color=PAL["ink2"])
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(MODEL_ORDER)) + 0.5)
    ax.set_yticklabels([labels[m] for m in MODEL_ORDER], fontsize=8.5, color=PAL["ink"])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # matplotlib lifts the title above the top tick labels by itself; a large pad only adds blank space
    ax.set_title("Bin accuracy on the campus photos, by item category (mean of three seeds)", loc="left", pad=10,
                 fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_um_campus_categories.png", facecolor=PAL["surface"])
    plt.close(fig)


def fig_confidence(pp: pd.DataFrame, labels: dict) -> None:
    base = pp[(pp["shift"] == "none") & (pp.seed == 0)]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    rng = np.random.default_rng(0)
    for i, m in enumerate(MODEL_ORDER):
        d = base[base.model == m]
        item, scene = d[d.scored == "yes"], d[d.scene_type != "item"]
        for part, color, off in [(item, PAL["blue"], -0.17), (scene, PAL["orange"], 0.17)]:
            ax.scatter(part.confidence, i + off + rng.uniform(-0.07, 0.07, len(part)), s=26, color=color,
                       edgecolor=PAL["surface"], linewidth=1.2, zorder=3)
        thr = d.threshold.iloc[0]
        ax.plot([thr, thr], [i - 0.38, i + 0.38], color=PAL["ink"], linewidth=1.6, zorder=4)
        ab = (scene.confidence < thr).sum()
        ans = (item.confidence >= thr).sum()
        ax.text(1.015, i, f"abstains on {ab}/{len(scene)} scenes\nanswers {ans}/{len(item)} items", va="center",
                fontsize=7.6, color=PAL["ink2"], transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(MODEL_ORDER)))
    ax.set_yticklabels([labels[m] for m in MODEL_ORDER], fontsize=8.5, color=PAL["ink"])
    ax.set_ylim(len(MODEL_ORDER) - 0.5, -0.5)
    ax.set_xlim(0.33, 1.0)
    ax.set_xlabel("calibrated confidence in the top bin (seed 0)", fontsize=8.5, color=PAL["ink2"])
    ax.xaxis.grid(True, color=PAL["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(PAL["axis"])
    ax.tick_params(length=0, colors=PAL["ink2"], labelsize=8)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=PAL["blue"], markersize=6, label="item photo (22)"),
               plt.Line2D([], [], marker="o", linestyle="", color=PAL["orange"], markersize=6,
                          label="photo with no item (19)"),
               plt.Line2D([], [], color=PAL["ink"], linewidth=1.6, label="abstention threshold (demo)")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8, handletextpad=0.4,
              columnspacing=1.4)
    ax.set_title("Does confidence flag photos that show no item?", loc="left", pad=24, fontsize=10.5)
    fig.tight_layout()
    fig.subplots_adjust(right=0.8)
    fig.savefig(FIGURES / "fig_um_campus_confidence.png", facecolor=PAL["surface"])
    plt.close(fig)


def main() -> None:
    review = read_csv(ROOT / "data/campus/um_photos_review.csv")
    pp = pd.read_csv(OUT / "photo_predictions.csv")
    bd = pd.read_csv(OUT / "breakdown.csv")
    labels = bd.drop_duplicates("model").set_index("model").label.to_dict()
    fig_photos(review, pp, labels)
    fig_categories(bd, labels)
    fig_confidence(pp, labels)
    print("wrote", *(FIGURES / f"fig_um_campus_{k}.png" for k in ("photos", "categories", "confidence")), sep="\n  ")


if __name__ == "__main__":
    main()
