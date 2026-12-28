#!/usr/bin/env python3
"""Table-of-contents graphic (3.25 x 1.75 in). Every element is drawn from the study data.  usage: python toc.py [outdir]"""

import sys, os, json, numpy as np, pandas as pd, matplotlib.pyplot as plt, sty as S

S.setup()
import schem
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
os.makedirs(OUT, exist_ok=True)
TEAL, LT, EMB, NAVY, INK, GREY, DIM = S.BLK, "#9FD3CC", S.GB, S.SNP, S.INK, "#BDB7AB", "#4B5563"
W, H = 82.55, 44.45
f = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = f.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def sub(x, y, w, h):
    return f.add_axes([x / W, y / H, w / W, h / H])


def arrow(x0, x1, y):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y),
            (x1, y),
            arrowstyle="-|>",
            mutation_scale=4.2,
            lw=0.6,
            color=INK,
            shrinkA=0,
            shrinkB=0,
        )
    )


def head(x, t):
    ax.text(x, HY, t, fontsize=7.5, fontweight="bold", color=INK, va="baseline", ha="left")


HY, MID, B0, B1 = 40.3, 30.0, 24.0, 36.0
# ---- heritability of the ratio and of its two counts
h2 = json.load(open("results_L/h2_summary.json"))
x0, sc, th = 18.0, 36.0, 3.0
head(1.5, "Heritability")
for (lab, key, col), y in zip(
    [("Lymphocytes", "L", TEAL), ("H/L", "HL", NAVY), ("Heterophils", "H", EMB)],
    [B1 - 1.6, MID, B0 + 1.6],
):
    v, se = h2[key]["snp"], h2[key]["snp_se"]
    ax.text(
        1.5,
        y,
        lab,
        fontsize=7,
        color=col,
        fontweight="bold" if key == "L" else "normal",
        va="center_baseline",
    )
    ax.add_patch(Rectangle((x0, y - th / 2), v * sc, th, fc=col, ec="none"))
    ax.errorbar(
        x0 + v * sc, y, xerr=se * sc, color=INK, elinewidth=0.6, capsize=1.7, capthick=0.6, zorder=3
    )
    ax.text(
        x0 + (v + se) * sc + 0.8,
        y,
        f"{v:.2f}",
        fontsize=7,
        color=col,
        fontweight="bold" if key == "L" else "normal",
        va="center_baseline",
    )
ax.plot(
    [x0, x0, x0 + 0.3 * sc],
    [B1 + 0.6, B0 - 0.6, B0 - 0.6],
    color=INK,
    lw=0.55,
    solid_joinstyle="miter",
)
for t in (0, 0.1, 0.2, 0.3):
    ax.plot([x0 + t * sc] * 2, [B0 - 0.6, B0 - 1.2], color=INK, lw=0.55)
    ax.text(x0 + t * sc, B0 - 1.7, f"{t:g}", fontsize=6, color=DIM, ha="center", va="top")
arrow(34.6, 36.8, MID)
# ---- BKMT: block kernel and body measurements of the same birds
ph, y_, Z, beta, zb, g, K, full = schem.parts()
fam = ph.gfam.values
rng = np.random.default_rng(7)
big = pd.Series(fam[full]).value_counts().index[:5]
idx = np.concatenate(
    [np.sort(rng.choice(np.nonzero(full & (fam == q))[0], 12, replace=False)) for q in big]
)
seq = LinearSegmentedColormap.from_list("t", ["#FFFFFF", "#CFE9E5", TEAL, "#0A4F48"])
gry = LinearSegmentedColormap.from_list("g", ["#FFFFFF", "#D9D6CF", "#8F887B", "#3F4450"])
Ks = K[np.ix_(idx, idx)]
off = Ks[~np.eye(len(idx), dtype=bool)]
a = sub(37.6, B0, 12.0, 12.0)
a.imshow(
    Ks,
    cmap=seq,
    vmin=np.percentile(off, 30),
    vmax=np.percentile(off, 99),
    interpolation="nearest",
    aspect="auto",
)
a.set_xticks([])
a.set_yticks([])
for s_ in a.spines.values():
    s_.set_visible(True)
    s_.set_color(TEAL)
    s_.set_linewidth(0.5)
a = sub(52.5, B0, 6.6, 12.0)
a.imshow(np.clip(Z[idx], -2, 2), cmap=gry, vmin=-2, vmax=2, interpolation="nearest", aspect="auto")
a.set_xticks([])
a.set_yticks([])
for s_ in a.spines.values():
    s_.set_visible(True)
    s_.set_color("#5E6470")
    s_.set_linewidth(0.5)
ax.text(51.05, MID, "+", fontsize=8, ha="center", va="center_baseline", color=INK)
ax.plot(
    [43.6, 43.6, 55.8, 55.8],
    [B1 + 0.5, B1 + 1.9, B1 + 1.9, B1 + 0.5],
    color=INK,
    lw=0.6,
    solid_joinstyle="miter",
)
ax.plot([49.7, 49.7], [B1 + 1.9, B1 + 3.1], color=INK, lw=0.6)
ax.text(49.7, HY, "BKMT", fontsize=7.5, fontweight="bold", color=TEAL, ha="center", va="baseline")
ax.text(
    43.6,
    B0 - 1.0,
    "Haplotype\nblocks",
    fontsize=6.5,
    color=DIM,
    ha="center",
    va="top",
    linespacing=1.05,
)
ax.text(
    55.8,
    B0 - 1.0,
    "15 body\ntraits",
    fontsize=6.5,
    color=DIM,
    ha="center",
    va="top",
    linespacing=1.05,
)
arrow(60.0, 62.2, MID)
# ---- gain of BKMT over GBLUP for lymphocyte count: paired differences across the same 100 folds, with 95% CI
cv = pd.read_csv("results_L/cv_bkmt_folds.csv")
head(63.6, "Accuracy gain")
x3, s3, th3 = 64.2, 212.0, 2.6
for (sch, lab), y in zip([("random", "Random folds"), ("gfamily", "New families")], [32.5, 26.2]):
    d = cv[cv.scheme == sch]
    dm, dci = S.ci95(d.BKMT - d.GBLUP)
    rel = 100 * (d.BKMT.mean() / d.GBLUP.mean() - 1)
    ax.text(x3 + 0.7, y + th3 / 2 + 0.75, lab, fontsize=6.5, color=DIM, va="baseline")
    ax.add_patch(Rectangle((x3, y - th3 / 2), dm * s3, th3, fc=TEAL, ec="none"))
    ax.errorbar(
        x3 + dm * s3,
        y,
        xerr=dci * s3,
        color=INK,
        elinewidth=0.6,
        capsize=1.7,
        capthick=0.6,
        zorder=3,
    )
    ax.text(
        x3 + (dm + dci) * s3 + 0.8,
        y,
        f"+{rel:.0f}%",
        fontsize=7,
        fontweight="bold",
        color=TEAL,
        va="center_baseline",
    )
    print(
        sch,
        f"GBLUP {d.GBLUP.mean():.4f} BKMT {d.BKMT.mean():.4f} gain {dm:.4f} CI {dm - dci:.4f}-{dm + dci:.4f} rel {rel:.1f}%",
    )
ax.plot(
    [x3, x3, x3 + 0.05 * s3],
    [B1 + 0.6, B0 - 0.6, B0 - 0.6],
    color=INK,
    lw=0.55,
    solid_joinstyle="miter",
)
for t, show_ in ((0, True), (0.02, False), (0.04, True)):
    ax.plot([x3 + t * s3] * 2, [B0 - 0.6, B0 - 1.2], color=INK, lw=0.55)
    if show_:
        ax.text(x3 + t * s3, B0 - 1.7, f"{t:g}", fontsize=6, color=DIM, ha="center", va="top")
ax.text(x3 + 0.025 * s3, B0 - 4.3, "BKMT − GBLUP", fontsize=6, color=DIM, ha="center", va="top")
# ---- association scan for lymphocyte count and its quantile-quantile plot
mt = np.load("results_L/manhattan_L.npz", allow_pickle=True)
chrlen = json.load(open("results/chrlen.json"))
chrs = [str(i) for i in range(1, 40) if str(i) in chrlen]
ch = mt["chr"].astype(str)
keep = mt["lp"] >= 3
MX, MY, MW, MH = 7.6, 7.0, 55.0, 8.3
m = sub(MX, MY, MW, MH)
off_ = 0
ticks = {}
offs = {}
for i, c in enumerate(chrs):
    k = (ch == c) & keep
    m.scatter(
        mt["pos"][k] + off_, mt["lp"][k], s=0.5, color=[TEAL, LT][i % 2], lw=0, rasterized=True
    )
    hi = k & (mt["lp"] >= 6)
    m.scatter(mt["pos"][hi] + off_, mt["lp"][hi], s=5.5, color=TEAL, ec="white", lw=0.25, zorder=4)
    offs[c] = off_
    ticks[c] = off_ + chrlen[c] / 2
    off_ += chrlen[c] + 4e6
m.axhline(6, color=INK, lw=0.5, ls=(0, (4, 2)))
m.set_xlim(-5e6, off_)
m.set_ylim(3, 8.3)
m.set_yticks([4, 6])
m.tick_params(axis="both", labelsize=6, length=1.6, pad=1.2, width=0.5)
m.set_ylabel("−log$_{10}$ $\\it{P}$", fontsize=6, labelpad=1.2)
show = ["1", "2", "3", "4", "5", "7", "10", "14", "20", "28"]
m.set_xticks([ticks[c] for c in show])
m.set_xticklabels(show, color=DIM)
for s_ in ("left", "bottom"):
    m.spines[s_].set_linewidth(0.5)
mm = (off_ + 5e6) / MW
for c, p, gname, ha, dx in [
    ("1", 69302023, "PARVG", "left", None),
    ("3", 16951542, "ENAH", "right", -0.35),
    ("3", 18367522, "HLX", "left", 0.45),
    ("4", 85224948, "CD8A", "left", -1.2),
    ("13", 8392459, "STK10", "right", 0.6),
    ("21", 3529061, "PIK3CD", "right", "end"),
]:
    m.text(
        (
            -5e6 + 0.6 * mm
            if dx is None
            else off_ - 0.2 * mm if dx == "end" else offs[c] + p + dx * mm
        ),
        6.98,
        gname,
        fontsize=6.5,
        fontstyle="italic",
        color=INK,
        ha=ha,
        va="bottom",
    )
ax.text(MX + MW / 2, 2.0, "Chromosome", fontsize=6, color=DIM, ha="center", va="baseline")
qd = np.load("results_L/qq_L.npz")
lam = json.load(open("results_L/lambda.json"))["L"]
QX, QW = 69.6, 11.6
q = sub(QX, MY, QW, MH)
mx = float(qd["exp"].max())
q.plot([0, mx], [0, mx], color=INK, lw=0.5, ls=(0, (4, 2)))
q.scatter(qd["exp"], qd["obs"], s=1.3, color=TEAL, lw=0, rasterized=True, zorder=3)
q.set_xlim(0, mx * 1.04)
q.set_ylim(0, 7.4)
q.set_xticks([0, 3, 6])
q.set_yticks([0, 3, 6])
q.tick_params(axis="both", labelsize=6, length=1.6, pad=1.2, width=0.5)
q.set_ylabel("Observed", fontsize=6, labelpad=1.2)
for s_ in ("left", "bottom"):
    q.spines[s_].set_linewidth(0.5)
q.text(0.07, 0.97, f"λ = {lam:.2f}", transform=q.transAxes, fontsize=6, va="top")
ax.text(QX + QW / 2, 2.0, "Expected", fontsize=6, color=DIM, ha="center", va="baseline")
for e, kw in [
    ("pdf", {}),
    ("png", dict(dpi=600)),
    ("tif", dict(dpi=600, pil_kwargs={"compression": "tiff_lzw"})),
]:
    f.savefig(os.path.join(OUT, "TOC." + e), **kw)
print(
    "toc",
    pd.read_csv("results_L/cv_bkmt_folds.csv")
    .groupby("scheme")[["GBLUP", "BKMT"]]
    .mean()
    .round(4)
    .to_dict(),
)
