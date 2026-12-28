"""Figure 1. Design and population structure.  usage: python fig1.py"""

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from compat import stats, geno
import sty as S

S.setup()
ph = pd.read_csv("data_extra/hl_clean.csv")
pm = pd.read_csv("pheno_matched.csv")
A = np.load("G_add.npy")
n = len(A)
ld = pd.read_csv("results/ld_decay.csv")
pca = pd.read_csv("results/pca.csv")
pve = np.load("results/pve.npy")
f = S.fig(180, 158)
gs = f.add_gridspec(
    3,
    12,
    height_ratios=[0.6, 1.12, 0.66],
    hspace=0.38,
    wspace=2.4,
    left=0.055,
    right=0.985,
    top=0.975,
    bottom=0.06,
)
# ---------- a: study design, drawn from the data ----------
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap

axa = f.add_subplot(gs[0, :])
axa.axis("off")
S.tag(axa, "a", dx=-0.045, dy=0.93)
sub = gs[0, :].subgridspec(1, 4, width_ratios=[0.78, 1.5, 1.25, 0.8], wspace=0.22)


def step(ax, title, subt):
    S.head(ax, title)


# (i) sample flow
ax = f.add_subplot(sub[0])
step(ax, "Birds", "G1 Lueyang black-boned chickens")
flow = [(2992, "hatched", S.NULL), (1503, "phenotyped", S.NULL2), (1421, "sequenced", S.SNP)]
for i, (v, lab, c) in enumerate(flow):
    ax.barh(-i, v, 0.5, color=c, lw=0)
    ax.text(0, -i + 0.36, f"{v:,}", fontsize=6.2, fontweight="bold", va="bottom")
    ax.text(700, -i + 0.37, lab, fontsize=5.6, color=S.MUTE, va="bottom", ha="left")
ax.set_xlim(0, 3100)
ax.set_ylim(-2.45, 0.95)
ax.axis("off")
# (ii) genotypes -> blocks (real data)
bm = pd.read_csv("blocks_meta.tsv.gz", sep="\t", dtype={"chr": str})
g = geno()
cand = bm[(bm.nsnp.between(5, 8)) & (bm.nclass.between(7, 10))].index.values
rsel = np.random.default_rng(5)
for j in rsel.permutation(cand)[:400]:
    if j < 1 or j + 2 >= len(bm):
        continue
    w3 = bm.iloc[j - 1 : j + 2]
    if not (
        w3.chr.nunique() == 1
        and w3.nsnp.between(4, 9).all()
        and w3.nclass.min() >= 6
        and (w3.i0.values[1:] - w3.i1.values[:-1] < 4).all()
    ):
        continue
    birds = np.sort(rsel.choice(n, 26, replace=False))
    lo, hi = int(w3.i0.iloc[0]), int(w3.i1.iloc[-1])
    M = np.asarray(g[lo : hi + 1][:, birds]).T
    if (M.mean(0) / 2).min() > 0.15 and len(np.unique(M, axis=0)) >= 12:
        break
ax = f.add_subplot(sub[1])
step(
    ax,
    "SNPs to blocks",
    f"chr {w3.chr.iloc[0]}: {int(w3.start.iloc[0]):,}–{int(w3.end.iloc[-1]):,} bp, 26 birds",
)
ns = M.shape[1]
ax.imshow(
    M,
    cmap=ListedColormap(["#EEF1F6", "#8FA3C4", S.SNP]),
    vmin=0,
    vmax=2,
    aspect="auto",
    extent=(0, ns, 26, 0),
    interpolation="nearest",
)
for x in range(1, ns):
    ax.plot([x, x], [0, 26], color="white", lw=0.35)
for yy in range(1, 26):
    ax.plot([0, ns], [yy, yy], color="white", lw=0.35)
x0 = ns + 2.2
pal = [
    "#0E8C7F",
    "#E0962B",
    "#8E5B9E",
    "#C8553D",
    "#2F4B7C",
    "#9FD3CC",
    "#F2CF96",
    "#BDB7AB",
    "#6B7280",
    "#E7AFA2",
    "#17635F",
    "#B784C4",
]
for b, (_, r) in enumerate(w3.iterrows()):
    a, e = int(r.i0) - lo, int(r.i1) - lo + 1
    ax.plot(
        [a + 0.15, a + 0.15, e - 0.15, e - 0.15],
        [26.6, 27.5, 27.5, 26.6],
        color=S.INK,
        lw=0.6,
        clip_on=False,
    )
    sub_ = M[:, a:e]
    _, code = np.unique(sub_, axis=0, return_inverse=True)
    cnt = np.bincount(code)
    rank = np.argsort(np.argsort(-cnt))[code]
    for yy in range(26):
        ax.add_patch(
            Rectangle(
                (x0 + b * 1.5, yy + 0.06),
                1.15,
                0.88,
                color=pal[rank[yy] % len(pal)],
                lw=0,
                clip_on=False,
            )
        )
    ax.text((a + e) / 2, 28.3, f"block {b + 1}", fontsize=5.3, ha="center", va="top")
    None
    None
None
ax.annotate(
    "",
    (x0 - 0.25, 13),
    (ns + 0.3, 13),
    arrowprops=dict(arrowstyle="-|>", color=S.INK, lw=0.6, mutation_scale=5),
    annotation_clip=False,
)
ax.set_xlim(0, x0 + 5.5)
ax.set_ylim(30.5, -2.5)
ax.axis("off")
# (iii) validation designs on the real family sizes
ax = f.add_subplot(sub[2])
step(ax, "Cross-validation", "30 genomic families, width = family size")
sz = pm.gfam.value_counts().sort_values(ascending=False).values
edges = np.concatenate([[0], np.cumsum(sz)])
rr = np.random.default_rng(3)
ff = np.zeros(len(sz), int)
load = np.zeros(10)
for j in np.argsort(-sz):
    kk = int(np.argmin(load))
    ff[j] = kk
    load[kk] += sz[j]
for row, lab in enumerate(["Random folds", "Genomic families held out"]):
    yb = -row * 1.75
    for j in range(len(sz)):
        ax.add_patch(
            Rectangle(
                (edges[j], yb),
                sz[j],
                0.62,
                fc="#DCE2EC" if j % 2 else "#C5CEDD",
                ec="white",
                lw=0.4,
            )
        )
        if row == 1 and ff[j] == int(np.argmax(np.bincount(ff))):
            ax.add_patch(Rectangle((edges[j], yb), sz[j], 0.62, fc=S.GB, ec="white", lw=0.4))
    if row == 0:
        tx = np.sort(rr.choice(n, n // 10, replace=False))
        ax.vlines(tx, yb, yb + 0.62, color=S.GB, lw=0.3)
    ax.text(0, yb + 0.7, lab, fontsize=6, fontweight="bold", va="bottom")
ax.add_patch(Rectangle((0, -3.25), 45, 0.3, fc=S.GB, lw=0))
ax.text(60, -3.1, "test fold (1 of 10)", fontsize=5.4, va="center")
ax.add_patch(Rectangle((560, -3.25), 45, 0.3, fc="#C5CEDD", lw=0))
ax.text(620, -3.1, "training", fontsize=5.4, va="center")
ax.set_xlim(0, n)
ax.set_ylim(-3.4, 1.2)
ax.axis("off")
# (iv) learners
ax = f.add_subplot(sub[3])
step(ax, "Models", "genotype input: SNPs or blocks")
ax.axis("off")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
rowsL = [
    ("Kernel", [("GBLUP", S.SNP), ("multi-kernel GBLUP", S.BLK), ("RKHS", S.NONADD)]),
    ("Sparse", [("LASSO", S.LASSO)]),
    ("Trees", [("random forest", S.RF), ("gradient boosting", S.GB)]),
    ("Traits", [("BKMT", S.GB)]),
]
yy = 0.95
for grp, items in rowsL:
    ax.text(0, yy, grp, fontsize=5.6, color=S.MUTE, va="center")
    for nm, c in items:
        ax.plot(0.3, yy, "o", ms=3.2, color=c, mec=S.INK, mew=0.4)
        ax.text(0.37, yy, nm, fontsize=6, va="center")
        yy -= 0.128
    yy -= 0.035
# ---------- b: the three traits ----------
ax = f.add_subplot(gs[1, 0:4])
S.tag(ax, "b", dx=-0.2)
S.head(ax, "Cell counts")
rng = np.random.default_rng(0)
for i, (v, c) in enumerate([(ph.L.values, S.BLK), (ph.H.values, S.GB)]):
    lv = np.log10(v)
    xs = np.linspace(lv.min(), lv.max(), 200)
    d = stats.gaussian_kde(lv)(xs)
    d = d / d.max() * 0.4
    ax.fill_betweenx(10**xs, i + 0.1, i + 0.1 + d, color=c, alpha=0.85, lw=0)
    ax.scatter(
        i - 0.13 + rng.uniform(-0.13, 0.13, len(v)),
        v,
        s=0.9,
        color=c,
        alpha=0.3,
        lw=0,
        rasterized=True,
    )
    q1, m, q3 = np.percentile(v, [25, 50, 75])
    ax.plot([i + 0.05] * 2, [q1, q3], color=S.INK, lw=1.3)
    ax.plot(i + 0.05, m, "o", ms=2.4, color="white", mec=S.INK, mew=0.6)
ax.set_yscale("log")
ax.set_yticks([1, 3, 10, 30, 100])
ax.set_yticklabels(["1", "3", "10", "30", "100"])
ax.minorticks_off()
ax.set_xticks([0.1, 1.1])
ax.set_xticklabels(["Lymphocytes", "Heterophils"])
ax.set_ylabel("Cells counted")
ax.set_xlim(-0.4, 1.7)
# ---------- c: GRM ----------
bb = gs[1, 4:8].get_position(f)
hh = bb.height * 0.88
ww = hh * 158 / 180
ax = f.add_axes([bb.x0 + (bb.width - ww) / 2 - 0.012, bb.y1 - hh, ww, hh])
S.tag(ax, "c", dx=-0.1, dy=1.05 + 0.1 * 1.05 / 0.9 * 0 + (1 / 0.9 - 1) * 0)
S.head(ax, "Genomic relationship, 1,421 birds", "ordered by genomic family")
order = np.argsort(pm.gfam.values, kind="stable")
G = A[np.ix_(order, order)].copy()
np.fill_diagonal(G, np.nan)
cm = plt.get_cmap("bone_r")
im = ax.imshow(
    np.clip(G, -0.05, 0.5),
    cmap=cm,
    vmin=-0.05,
    vmax=0.5,
    interpolation="nearest",
    rasterized=True,
    aspect="auto",
    extent=(0, n, n, 0),
)


def strip(vals, y0, y1, seed):
    codes = pd.factorize(vals)[0].astype(float)
    r = np.random.default_rng(seed)
    perm = r.permutation(int(codes.max()) + 2)
    c = perm[codes.astype(int) + 1] / len(perm)
    ax.imshow(
        c[None, :],
        aspect="auto",
        cmap="turbo",
        extent=(0, n, y1, y0),
        interpolation="nearest",
        rasterized=True,
        vmin=0,
        vmax=1,
    )


ax.set_ylim(n, 0)
ax.set_xlim(0, n)
ax.set_xticks([])
ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
cax = ax.inset_axes([0.3, -0.07, 0.4, 0.028])
cb = f.colorbar(im, cax=cax, orientation="horizontal")
cb.set_ticks([0, 0.25, 0.5])
cb.ax.tick_params(labelsize=5.4, width=0.4, length=1.8)
cb.ax.tick_params(labelsize=5.4, width=0.4, length=1.8)
cb.outline.set_linewidth(0.4)
# ---------- f: PCA ----------
ax = f.add_subplot(gs[1, 8:12])
S.tag(ax, "d", dx=-0.26)
S.head(ax, "Principal components")
from matplotlib.colors import LinearSegmentedColormap as LSC

r = np.random.default_rng(5)
cols = LSC.from_list("h", [S.SNP, "#A9B8D3", S.BLK, "#9FD3CC", "#C9C4BA", S.RF, S.GB, S.NONADD])(
    r.permutation(30) / 29
)
ax.scatter(pca.PC1, pca.PC2, s=2.6, c=cols[pm.gfam.values - 1], lw=0, alpha=0.85, rasterized=True)
ax.set_xlabel(f"PC1 ({pve[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({pve[1]*100:.1f}%)")
# ---------- e: family sizes ----------
ax = f.add_subplot(gs[2, 0:8])
S.tag(ax, "e", dx=-0.09)
S.head(ax, "Genomic families", "birds per family")
fs_ = pm.gfam.value_counts().sort_values(ascending=False)
ax.bar(range(1, len(fs_) + 1), fs_.values, color="#A9B8D3", width=0.74, lw=0)
ax.bar([1], fs_.values[:1], color=S.SNP, width=0.74, lw=0)
ax.text(1.6, fs_.values[0], f"{fs_.values[0]} birds", fontsize=5.8, va="top", ha="left")
ax.text(len(fs_), fs_.values[-1] + 6, str(fs_.values[-1]), fontsize=5.8, ha="center")
ax.set_xlim(0.3, len(fs_) + 0.7)
ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
ax.set_xlabel("Genomic family, ranked by size")
ax.set_ylabel("Birds")
S.grid(ax)
# ---------- f: LD ----------
ax = f.add_subplot(gs[2, 8:12])
S.tag(ax, "f", dx=-0.26)
S.head(ax, "LD decay", "mean r² against distance")
dd = ld[(ld.n_pairs > 1e5) & (ld.bin_hi <= 2.5e5)]
x = np.sqrt(dd.bin_lo.clip(lower=10) * dd.bin_hi) / 1e3
ax.plot(x, dd.mean_r2, "-", color=S.SNP, lw=0.8, alpha=0.6)
ax.plot(x, dd.mean_r2, "o", ms=3.4, color=S.SNP, mec="white", mew=0.5)
ax.set_xscale("log")
ax.set_xlim(0.03, 250)
ax.set_xticks([0.1, 1, 10, 100])
ax.set_xticklabels(["0.1", "1", "10", "100"])
ax.minorticks_off()
ax.tick_params(axis="x", which="minor", length=0)
ax.set_xlabel("Distance (kb)")
ax.set_ylabel("LD ($\\it{r}$²)")
ax.set_ylim(0, 0.32)
S.save(f, "Fig1")
print("ok")
