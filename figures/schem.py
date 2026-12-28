"""Schematic of BKMT (Figure 4a), drawn from the data."""

import numpy as np, pandas as pd, sty as S
from compat import geno
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

TEAL, EMB, NAVY, GREY, INK, MUTE = S.BLK, S.GB, S.SNP, "#5E6470", S.INK, S.MUTE


def parts():
    ph = pd.read_csv("pheno_matched.csv")
    n = len(ph)
    raw = pd.read_excel("data_extra/F1_phenotypes.xlsx")
    raw["id"] = raw.iloc[:, 0].astype(str)
    raw = raw.drop_duplicates("id").set_index("id").reindex(ph.id.astype(str).values)
    aux8 = ["8周体重", "8周胸宽", "8周胸深", "8周胫长", "8周胫围", "8周龙骨长", "8周体斜长"]
    auxs = ["初生重"] + aux8 + [c.replace("8周", "16周") for c in aux8]
    D = np.column_stack(
        [np.ones(n), (ph.sex.values == ph.sex.values[0]).astype(float)]
        + [(ph.batch.values == b).astype(float) for b in sorted(ph.batch.unique())[1:]]
    )

    def adj(v):
        v = np.asarray(v, float)
        ok = ~np.isnan(v)
        b = np.linalg.lstsq(D[ok], v[ok], rcond=None)[0]
        r = v - D @ b
        return r

    y = adj(np.log(ph.L.values))
    y = y / y.std()
    Z = np.column_stack([adj(pd.to_numeric(raw[c], errors="coerce").values) for c in auxs])
    full = ~np.isnan(Z).any(1)
    Z = (Z - np.nanmean(Z, 0)) / np.nanstd(Z, 0)
    Zf = np.nan_to_num(Z)
    beta = np.linalg.solve(Zf.T @ Zf + 50 * np.eye(Zf.shape[1]), Zf.T @ y)
    zb = Zf @ beta
    K = np.load("G_hap.npy")
    h2 = 0.42
    g = K @ np.linalg.solve(K + (1 - h2) / h2 * np.eye(n), y - zb)
    return ph, y, Z, beta, zb, g, K, full


def draw(ax):
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 44)
    ax.set_aspect("equal")
    ax.axis("off")
    ph, y, Z, beta, zb, g, K, full = parts()
    k = 36
    y0, y1 = 7.5, 33.5
    H = y1 - y0
    cand = np.nonzero(full)[0]
    cand = cand[np.argsort(-y[cand])]
    idx = cand[np.linspace(8, len(cand) - 9, k).astype(int)]
    seq = LinearSegmentedColormap.from_list("t", ["#FFFFFF", "#CFE9E5", TEAL, "#0A4F48"])
    gry = LinearSegmentedColormap.from_list("g", ["#FFFFFF", "#D9D6CF", "#8F887B", "#3F4450"])

    def frame(x0, x1, col=INK):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, H, fc="none", ec=col, lw=0.45, zorder=5))

    def cap(x, t, sub=None, col=INK):
        ax.text(
            x, y1 + 2.0, t, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col
        )
        if sub:
            ax.text(
                x, y0 - 1.6, sub, ha="center", va="top", fontsize=5.6, color=MUTE, linespacing=1.15
            )

    def op(x, t):
        ax.text(x, (y0 + y1) / 2 - 0.3, t, ha="center", va="center", fontsize=11, color=INK)

    def line(p0, p1, col=INK):
        ax.add_patch(
            FancyArrowPatch(
                p0,
                p1,
                arrowstyle="-|>",
                mutation_scale=5,
                lw=0.6,
                color=col,
                shrinkA=0,
                shrinkB=0,
                zorder=2,
            )
        )

    # ---- block kernel from sequence
    bm = pd.read_csv("blocks_meta.tsv.gz", sep="\t")
    b3 = bm[(bm.nsnp >= 5) & (bm.nsnp <= 7) & (bm.nclass >= 5)].iloc[:3]
    gm = geno()
    cols = []
    cuts = [0]
    for r in b3.itertuples():
        cols += list(range(r.i0, r.i1 + 1))
        cuts.append(len(cols))
    o2 = np.argsort(ph.gfam.values, kind="stable")
    rows = o2[np.linspace(0, len(o2) - 1, k).astype(int)]
    X = np.array(gm[cols][:, rows]).T.astype(float)
    ax.imshow(
        X,
        extent=(3, 25, y0, y1),
        cmap=LinearSegmentedColormap.from_list("s", ["#FFFFFF", "#A9B8D3", NAVY]),
        vmin=0,
        vmax=2,
        aspect="auto",
        zorder=3,
    )
    for c in cuts[1:-1]:
        ax.plot([3 + 22 * c / len(cols)] * 2, [y0, y1], color="white", lw=1.5, zorder=4)
    cap(14, "SNP dosage", "11.07 M SNPs\n580,246 blocks", NAVY)
    C = np.zeros((k, 3))
    for j in range(3):
        _, C[:, j] = np.unique(X[:, cuts[j] : cuts[j + 1]], axis=0, return_inverse=True)
    pal = ListedColormap(
        [
            "#17635F",
            "#9FD3CC",
            "#E0962B",
            "#C9C4BA",
            "#2F4B7C",
            "#F2CF96",
            "#0E8C7F",
            "#8F887B",
            "#A9B8D3",
            "#5E6470",
        ]
    )
    ax.imshow(C % 10, extent=(31, 38.5, y0, y1), cmap=pal, vmin=0, vmax=9, aspect="auto", zorder=3)
    for j in (1, 2):
        ax.plot([31 + 2.5 * j] * 2, [y0, y1], color="white", lw=1.2, zorder=4)
    cap(34.75, "Block class", "multilocus\ngenotype", TEAL)
    line((26, 20.5), (30, 20.5))
    Ks = K[np.ix_(rows, rows)]
    off = Ks[~np.eye(k, dtype=bool)]
    ax.imshow(
        Ks,
        extent=(45, 45 + H, y0, y1),
        cmap=seq,
        vmin=np.percentile(off, 30),
        vmax=np.percentile(off, 99),
        aspect="auto",
        zorder=3,
    )
    frame(45, 45 + H, TEAL)
    cap(45 + H / 2, "Block kernel K", "class sharing\nbetween birds", TEAL)
    line((39.5, 20.5), (44, 20.5))
    ax.plot([76.5, 76.5], [3, 39], color=S.RULE, lw=0.6)
    # ---- the model as an equation in data
    v = max(abs(y[idx]).max(), 1e-9)
    kw = dict(cmap=seq, vmin=-v, vmax=v, aspect="auto", zorder=3)
    xs = dict(y=84, Z=96, b=117.5, g=129, e=142, yh=157)
    ax.imshow(y[idx][:, None], extent=(xs["y"], xs["y"] + 3.2, y0, y1), **kw)
    frame(xs["y"], xs["y"] + 3.2)
    cap(xs["y"] + 1.6, "y", "lymphocyte\ncount")
    op(91.6, "=")
    ax.imshow(
        np.clip(Z[idx], -2, 2),
        extent=(xs["Z"], xs["Z"] + 18, y0, y1),
        cmap=gry,
        vmin=-2,
        vmax=2,
        aspect="auto",
        zorder=3,
    )
    frame(xs["Z"], xs["Z"] + 18, GREY)
    cap(xs["Z"] + 9, "Z", "15 body\nmeasurements", GREY)
    hb = H * 15 / k
    yb = (y0 + y1) / 2 - hb / 2
    bv = np.abs(beta).max()
    ax.imshow(
        beta[:, None],
        extent=(xs["b"], xs["b"] + 3.2, yb, yb + hb),
        cmap=LinearSegmentedColormap.from_list("d", [EMB, "#FFFFFF", GREY]),
        vmin=-bv,
        vmax=bv,
        aspect="auto",
        zorder=3,
    )
    ax.add_patch(Rectangle((xs["b"], yb), 3.2, hb, fc="none", ec=GREY, lw=0.45, zorder=5))
    ax.text(
        xs["b"] + 1.6,
        y1 + 2.0,
        "β",
        ha="center",
        va="bottom",
        fontsize=6.4,
        fontweight="bold",
        color=GREY,
    )
    ax.text(
        xs["b"] + 1.6,
        y0 - 1.6,
        "ridge\nweights",
        ha="center",
        va="top",
        fontsize=5.6,
        color=MUTE,
        linespacing=1.15,
    )
    op(124.5, "+")
    ax.imshow(g[idx][:, None], extent=(xs["g"], xs["g"] + 3.2, y0, y1), **kw)
    frame(xs["g"], xs["g"] + 3.2, TEAL)
    cap(xs["g"] + 1.6, "g", "BLUP with K", TEAL)
    op(137, "+")
    e = (y - zb - g)[idx]
    ax.imshow(e[:, None], extent=(xs["e"], xs["e"] + 3.2, y0, y1), **kw)
    frame(xs["e"], xs["e"] + 3.2, MUTE)
    cap(xs["e"] + 1.6, "e", "residual", MUTE)
    ax.plot([45 + H / 2, 45 + H / 2, xs["g"] + 1.6], [y1 + 6.2, 41.5, 41.5], color=TEAL, lw=0.6)
    line((xs["g"] + 1.6, 41.5), (xs["g"] + 1.6, y1 + 6.4), TEAL)
    ax.plot([150, 150], [3, 39], color=S.RULE, lw=0.6)
    yh = (zb + g)[idx]
    ax.imshow(yh[:, None], extent=(xs["yh"], xs["yh"] + 3.2, y0, y1), **kw)
    frame(xs["yh"], xs["yh"] + 3.2, EMB)
    cap(xs["yh"] + 1.6, "BKMT", "prediction\nZβ + g", EMB)
    cax = ax.inset_axes([167.5, y0 + 4, 1.6, H - 8], transform=ax.transData)
    import matplotlib as mpl

    cb = mpl.colorbar.ColorbarBase(cax, cmap=seq, norm=mpl.colors.Normalize(-v, v))
    cb.set_ticks([-v, 0, v])
    cb.set_ticklabels(["low", "0", "high"])
    cb.ax.tick_params(labelsize=5.4, length=1.5, width=0.4)
    cb.outline.set_linewidth(0.4)
