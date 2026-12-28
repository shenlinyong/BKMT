#!/usr/bin/env python3
"""Figures 2-6 and Supplementary Figure S1.  usage: python fig2_6.py 2 3 4 5 6 S1 (any subset)"""

import sys, json, numpy as np, pandas as pd
from compat import stats, optimize
import matplotlib.pyplot as plt
import sty as S

S.setup()
which = sys.argv[1:] or ["2", "3", "4", "5", "6"]
R, RL = "results/", "results_L/"
CL, CH, CR = S.BLK, S.GB, S.SNP
LL, LH, LR = "#9FD3CC", "#E7AFA2", "#A9B8D3"
TR = [("L", "Lymphocytes", CL), ("H", "Heterophils", CH), ("HL", "H/L", CR)]
ph = pd.read_csv("pheno_matched.csv")
n = len(ph)
Xf = pd.get_dummies(ph[["batch", "sex"]].astype(str), drop_first=True).astype(float).values
Xf = np.column_stack([np.ones(n), Xf])
adj = lambda v: v - Xf @ np.linalg.lstsq(Xf, v, rcond=None)[0]


def T(ax, tag, title, dx=-0.2, y=1.07):
    S.tag(ax, tag, dx=dx)
    S.head(ax, title)


def bar(ax, x, v, col, w=0.6, err=None, fmt="{:.2f}", txt=True, fs=5.5):
    ax.bar(x, v, w, color=col, zorder=2)
    if err is not None:
        ax.errorbar(x, v, yerr=err, color=S.INK, lw=0.7, capsize=1.6, zorder=3)
    if txt:
        ax.text(
            x,
            v + (err or 0) + ax.get_ylim()[1] * 0.012,
            fmt.format(v),
            ha="center",
            va="bottom",
            fontsize=fs,
        )


kL = pd.read_csv(RL + "kernel_benchmark.csv")
kR = pd.read_csv(R + "kernel_benchmark.csv")
import os

bH = (
    pd.read_csv(RL + "bench_H.csv")
    if os.path.exists(RL + "bench_H.csv")
    else pd.DataFrame(columns=["scheme", "learner", "r"])
)
gb = {
    "L": lambda sc: kL[(kL.scheme == sc) & (kL.learner == "GBLUP-A")].r,
    "HL": lambda sc: kR[(kR.scheme == sc) & (kR.learner == "GBLUP-A")].r,
    "H": lambda sc: bH[(bH.scheme == sc) & (bH.learner == "GBLUP")].r,
}

# ============================== Fig 2 ==============================
if "2" in which:
    h2 = json.load(open(RL + "h2_summary.json"))
    f = S.fig(180, 112)
    gs = f.add_gridspec(
        2, 12, hspace=0.5, wspace=2.6, left=0.06, right=0.99, top=0.945, bottom=0.09
    )
    ax = f.add_subplot(gs[0, 0:3])
    T(ax, "a", "Two counts", dx=-0.3)
    aL, aH = adj(np.log(ph.L.values)), adj(np.log(ph.H.values))
    ax.hexbin(aL, aH, gridsize=34, cmap="Greys", mincnt=1, linewidths=0, vmax=14, rasterized=True)
    ax.plot([-2.2, 2.2], [-2.2, 2.2], color=S.INK, lw=0.5, ls=(0, (4, 2)))
    ax.text(
        0.96,
        0.05,
        f"$\\it{{r}}$ = {np.corrcoef(aL, aH)[0, 1]:.2f}",
        transform=ax.transAxes,
        ha="right",
        fontsize=6,
    )
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.4, 2.4)
    ax.set_xlabel("ln lymphocytes", color=CL)
    ax.set_ylabel("ln heterophils", color=CH)
    ax = f.add_subplot(gs[0, 3:6])
    T(ax, "b", "Heritability", dx=-0.3)
    ax.set_ylim(0, 0.58)
    for i, (k, lab, c) in enumerate(TR):
        bar(ax, i - 0.2, h2[k]["snp"], {"L": LL, "H": LH, "HL": LR}[k], 0.38, h2[k]["snp_se"])
        bar(ax, i + 0.2, h2[k]["block"], c, 0.38, h2[k]["block_se"])
    ax.bar(0, 0, color="#C9C4BA", label="SNP")
    ax.bar(0, 0, color="#5E6470", label="Block")
    ax.legend(loc="upper right", fontsize=5.6)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Lymph.", "Heter.", "H/L"])
    ax.set_ylabel("$\\it{h}$²")
    S.grid(ax)
    ax = f.add_subplot(gs[0, 6:9])
    T(ax, "c", "Chromosome jackknife", dx=-0.3)
    for j, (d_, c, lc) in enumerate(
        [
            (pd.read_csv(RL + "jackknife_h2.csv"), CL, LL),
            (pd.read_csv(R + "jackknife_h2.csv"), CR, LR),
        ]
    ):
        x0, x1 = j * 1.6, j * 1.6 + 0.8
        for a_, b_ in zip(d_.h2_snp_minus, d_.h2_hap_minus):
            ax.plot([x0, x1], [a_, b_], color=lc, lw=0.5, zorder=1)
        ax.scatter(
            np.full(len(d_), x0), d_.h2_snp_minus, s=7, color=lc, ec="white", lw=0.2, zorder=3
        )
        ax.scatter(
            np.full(len(d_), x1), d_.h2_hap_minus, s=7, color=c, ec="white", lw=0.2, zorder=3
        )
    ax.set_xticks([0, 0.8, 1.6, 2.4])
    ax.set_xticklabels(["SNP", "Block", "SNP", "Block"])
    ax.set_xlim(-0.4, 2.8)
    ax.set_ylim(0, 0.5)
    ax.set_ylabel("$\\it{h}$²")
    ax.text(0.4, 0.47, "Lymph.", ha="center", fontsize=6, color=CL, fontweight="bold")
    ax.text(2.0, 0.47, "H/L", ha="center", fontsize=6, color=CR, fontweight="bold")
    S.grid(ax)
    ax = f.add_subplot(gs[0, 9:12])
    T(ax, "d", "By chromosome", dx=-0.3)
    for d_, c, lab in [
        (pd.read_csv(R + "partition_by_chr.csv", dtype={"chr": str}), CR, "H/L"),
        (pd.read_csv(RL + "partition_by_chr.csv", dtype={"chr": str}), CL, "Lymph."),
    ]:
        x = d_.length_bp / 1e6
        sl, ic, r_, _, _ = stats.linregress(x, d_.h2_chr)
        xx = np.array([0, 200])
        ax.plot(xx, ic + sl * xx, color=c, lw=0.8)
        ax.scatter(
            x,
            d_.h2_chr,
            s=9,
            color=c,
            ec="white",
            lw=0.25,
            zorder=3,
            label=f"{lab}, $\\it{{r}}$ = {r_:.2f}",
        )
        pass
    ax.set_xlim(-8, 210)
    ax.set_ylim(-0.004, 0.105)
    ax.set_xlabel("Chromosome length (Mb)")
    ax.set_ylabel("$\\it{h}$² per chromosome")
    ax.legend(loc="upper left", fontsize=5.4, handletextpad=0.2)
    S.grid(ax)
    an = pd.read_csv(R + "anno_partition.csv")

    def share3(ax, labels, wm, vL, vR, xlabel):
        x = np.arange(len(labels))
        pc = lambda v: 100 * np.asarray(v, float) / max(np.sum(v), 1e-12)
        ax.bar(x - 0.27, pc(wm), 0.26, color="#C9C4BA", label="Markers", zorder=2)
        ax.bar(x, pc(vL), 0.26, color=CL, label="Lymph. variance", zorder=2)
        ax.bar(x + 0.27, pc(vR), 0.26, color=CR, label="H/L variance", zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=5.8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Share (%)")
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 50, 100])
        S.grid(ax)

    mL, mR = pd.read_csv(RL + "partition_by_maf.csv"), pd.read_csv(R + "partition_by_maf.csv")
    cL_, cR_ = pd.read_csv(RL + "partition_by_classbin.csv"), pd.read_csv(
        R + "partition_by_classbin.csv"
    )
    ax = f.add_subplot(gs[1, 0:4])
    T(ax, "e", "Allele frequency", dx=-0.2)
    share3(
        ax,
        ["0.05–0.2", "0.2–0.5"],
        [mL.nsnp[:2].sum(), mL.nsnp[2]],
        [mL.h2[:2].sum(), mL.h2[2]],
        [mR.h2[:2].sum(), mR.h2[2]],
        "Minor allele frequency",
    )
    ax = f.add_subplot(gs[1, 4:8])
    T(ax, "f", "Block diversity", dx=-0.2)
    share3(
        ax, ["2–3", "4–6", "7–10", "≥11"], cL_.nblock, cL_.h2, cR_.h2, "Allele classes per block"
    )
    ax.legend(loc="upper left", fontsize=5.4)
    ax = f.add_subplot(gs[1, 8:12])
    T(ax, "g", "Regulatory annotation", dx=-0.2)
    aL_ = an[an.trait == "lnL"]
    aR_ = an[an.trait == "lnHL"]
    share3(
        ax,
        ["Immune", "Shared", "Liver/\nmuscle", "None"],
        aL_.snp_share,
        aL_.h2,
        aR_.h2,
        "Histone-mark peaks",
    )
    S.save(f, "Fig2")
    print("fig2")

# ============================== Fig 3 ==============================
if "3" in which:
    pmL = pd.read_csv(RL + "permutation_gfam_kernels.csv")
    pmR = pd.read_csv(R + "permutation_gfam_kernels.csv")
    h2 = json.load(open(RL + "h2_summary.json"))
    f = S.fig(180, 108)
    gs = f.add_gridspec(
        2, 12, hspace=0.52, wspace=2.6, left=0.06, right=0.99, top=0.945, bottom=0.095
    )
    ax = f.add_subplot(gs[0, 0:5])
    T(ax, "a", "GBLUP accuracy by trait", dx=-0.16)
    ax.set_ylim(0, 0.29)
    for j, sc in enumerate(["random", "gfamily"]):
        for i, (k, lab, c) in enumerate(TR):
            m, ci = S.ci95(gb[k](sc))
            bar(ax, j * 3.6 + i, m, c, 0.8, ci, "{:.3f}")
    for k, lab, c in TR:
        ax.bar(0, 0, color=c, label=lab)
    ax.legend(loc="upper right", fontsize=5.8)
    ax.set_xticks([1, 4.6])
    ax.set_xticklabels(["Random folds", "Families held out"])
    ax.set_ylabel("Predictive ability $\\it{r}$")
    S.grid(ax)
    ax = f.add_subplot(gs[0, 5:12])
    T(ax, "b", "What random cross-validation measures", dx=-0.11)
    ax.set_ylim(0, 0.29)
    for j, (k, kk, pm, c, lc) in enumerate([("L", kL, pmL, CL, LL), ("HL", kR, pmR, CR, LR)]):
        vals = [
            kk[(kk.scheme == "random") & (kk.learner == "GBLUP-A")].r,
            kk[(kk.scheme == "gfamily") & (kk.learner == "GBLUP-A")].r,
            pm.groupby("perm").GBLUP_A.mean(),
        ]
        for i, v in enumerate(vals):
            m, ci = S.ci95(v)
            bar(ax, j * 4 + i, m, [c, lc, "#C9C4BA"][i], 0.72, ci, "{:.3f}")
        ax.text(
            j * 4 + 1,
            0.272,
            ["Lymphocytes", "H/L"][j],
            ha="center",
            fontsize=6.3,
            fontweight="bold",
            color=c,
        )
    ax.set_xticks(list(range(3)) + list(range(4, 7)))
    ax.set_xticklabels(
        ["Random\nfolds", "Families\nheld out", "Shuffled\nwithin families"] * 2, fontsize=5.8
    )
    ax.set_ylabel("Predictive ability $\\it{r}$")
    S.grid(ax)
    ax = f.add_subplot(gs[1, 0:4])
    T(ax, "c", "Shuffled within families", dx=-0.2)
    rj = np.random.default_rng(1)
    for yy, (pm, kk, c, lab) in enumerate([(pmR, kR, CR, "H/L"), (pmL, kL, CL, "Lymphocytes")]):
        v = pm.groupby("perm").GBLUP_A.mean().values
        o = kk[(kk.scheme == "random") & (kk.learner == "GBLUP-A")].r.mean()
        ax.plot([v.mean(), o], [yy, yy], color=c, lw=0.8, alpha=0.45, zorder=1)
        ax.scatter(
            v, yy + rj.uniform(-0.16, 0.16, len(v)), s=11, color=c, alpha=0.5, lw=0, zorder=2
        )
        ax.plot([v.mean()] * 2, [yy - 0.26, yy + 0.26], color=c, lw=1.4, zorder=3)
        ax.plot(o, yy, "D", ms=5, color=c, mec="white", mew=0.6, zorder=4)
        ax.text(
            v.mean(),
            yy - 0.34,
            f"shuffled {v.mean():.3f}",
            ha="center",
            va="top",
            fontsize=5.6,
            color=c,
        )
        ax.text(o, yy + 0.2, f"observed {o:.3f}", ha="center", va="bottom", fontsize=5.6, color=c)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["H/L", "Lymph."])
    ax.set_ylim(-0.75, 1.6)
    ax.set_xlim(0, 0.265)
    ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2, 0.25])
    ax.set_xlabel("Predictive ability $\\it{r}$, random folds")
    ax.tick_params(axis="y", length=0)
    S.grid(ax, "x")
    ax = f.add_subplot(gs[1, 4:8])
    T(ax, "d", "Learning curve", dx=-0.22)
    fit = {}
    pts = {}
    for lc, c, hh, lab in [
        (pd.read_csv(R + "learning_curve_gfam_gblup.csv"), CR, h2["HL"]["snp"], "H/L"),
        (pd.read_csv(RL + "learning_curve_gfam_gblup.csv"), CL, h2["L"]["snp"], "Lymph."),
    ]:
        lc["nb"] = lc.groupby(["rep", "fold"]).ntrain.rank(method="dense")
        g = lc.groupby("nb").agg(N=("ntrain", "mean"), r=("GBLUP_A", "mean"), se=("GBLUP_A", "sem"))
        Me = optimize.curve_fit(
            lambda N, Me: np.sqrt(N * hh / (N * hh + Me)) * np.sqrt(hh),
            g.N.values,
            g.r.values,
            p0=[5000],
        )[0][0]
        fit[lab] = (Me, hh)
        pts[lab] = (g.N.values, g.r.values, g.se.values)
        xx = np.linspace(100, 2600, 80)
        ax.plot(
            xx, np.sqrt(xx * hh / (xx * hh + Me)) * np.sqrt(hh), color=c, lw=0.8, ls=(0, (4, 2))
        )
        ax.errorbar(
            g.N,
            g.r,
            yerr=1.96 * g.se,
            color=c,
            marker="o",
            ms=3,
            lw=1.1,
            capsize=1.5,
            mec="white",
            mew=0.4,
            label=lab,
        )
    ax.set_xlabel("Training birds")
    ax.set_ylabel("Predictive ability $\\it{r}$")
    ax.set_ylim(0, 0.19)
    ax.set_yticks([0, 0.05, 0.10, 0.15])
    ax.set_yticklabels(["0.00", "0.05", "0.10", "0.15"])
    ax.legend(loc="upper left", fontsize=5.8)
    S.grid(ax)
    ax = f.add_subplot(gs[1, 8:12])
    T(ax, "e", "Reference size needed", dx=-0.22)
    Ns = None
    for lab, c in [("H/L", CR), ("Lymph.", CL)]:
        Me, hh = fit[lab]
        N0, r0, s0 = pts[lab]
        fn = lambda N: np.sqrt(N * hh / (N * hh + Me))
        Na = np.linspace(N0.min(), N0.max(), 50)
        Nb = np.logspace(np.log10(N0.max()), np.log10(30000), 80)
        ax.plot(Na, fn(Na), color=c, lw=1.3, label=lab)
        ax.plot(Nb, fn(Nb), color=c, lw=1.1, ls=(0, (4, 2)))
        ax.errorbar(
            N0,
            r0 / np.sqrt(hh),
            yerr=1.96 * s0 / np.sqrt(hh),
            fmt="o",
            ms=3,
            color=c,
            mec="white",
            mew=0.4,
            elinewidth=0.7,
            capsize=1.3,
            zorder=4,
        )
    ax.set_xscale("log")
    ax.set_xlim(150, 32000)
    ax.set_xticks([200, 1000, 5000, 20000])
    ax.set_xticklabels(["200", "1,000", "5,000", "20,000"])
    ax.minorticks_off()
    ax.set_xlabel("Reference population")
    ax.set_ylabel("Accuracy of breeding value")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=5.8)
    S.grid(ax)
    json.dump(
        {
            k: dict(
                Me=float(v[0]),
                h2=float(v[1]),
                N50=float(0.25 * v[0] / (0.75 * v[1])),
                N70=float(0.49 * v[0] / (0.51 * v[1])),
            )
            for k, v in fit.items()
        },
        open(RL + "daetwyler_both.json", "w"),
        indent=1,
    )
    S.save(f, "Fig3")
    print("fig3")

# ============================== Fig 4: every model ==============================
TK = (
    pd.read_csv(RL + "twokernel_extra.csv")
    if os.path.exists(RL + "twokernel_extra.csv")
    else pd.DataFrame(columns=["trait", "scheme", "rep", "fold", "learner", "r"])
)


def landscape(trait):
    ix = ["scheme", "rep", "fold"]
    if trait == "L":
        k = pd.concat([kL, TK[TK.trait == "L"]])
        base = k[k.learner == "GBLUP-A"].set_index(ix).r
        tr = pd.read_csv(R + "L_trees.csv")
        tr = tr[tr.learner != "LASSO"]
        tr["learner"] = tr.learner + "-" + tr.input
        la = pd.read_csv(RL + "lasso_full.csv").query("trait == 'L'")
        mt = pd.read_csv(R + "L_multitrait.csv")
        an = pd.read_csv(R + "L_anno.csv")
        al = pd.read_csv(R + "L_alltraits.csv").melt(id_vars=ix, var_name="learner", value_name="r")
        two = pd.read_csv(R + "L_benchmark2.csv")
        two = two[two.learner == "BIV"]
        src = dict(
            anno=an,
            immune=an,
            mtsnp=mt,
            mtblock=mt,
            mtall=al[al.learner == "all"].assign(learner="MT-all"),
            mtanno=an,
            lasso=la.assign(learner="LASSO"),
            two=two.assign(learner="TWO"),
        )
    else:
        k = pd.concat([kR, TK[TK.trait == "HL"]])
        base = k[k.learner == "GBLUP-A"].set_index(ix).r
        tr = pd.read_csv(RL + "HL_trees_all.csv")
        tr["learner"] = tr.learner + "-" + tr.input
        bh = pd.read_csv(RL + "bench_HL.csv")
        cp = pd.read_csv(R + "comp_benchmark2.csv")
        src = dict(
            anno=bh,
            immune=bh,
            mtsnp=bh,
            mtblock=bh,
            mtall=bh,
            mtanno=bh,
            lasso=pd.read_csv(RL + "lasso_full.csv").query("trait == 'HL'").assign(learner="LASSO"),
            two=cp[cp.learner == "COMP"].assign(learner="TWO"),
        )

    def d(df, name):
        x = df[df.learner == name].set_index(ix).r
        return (x - base.reindex(x.index)).dropna()

    return base, [
        (
            "Genotype encoding",
            S.BLK,
            [
                ("Block kernel", d(k, "GBLUP-HAP")),
                ("SNP + block kernels", d(k, "GBLUP-A+HAP")),
                ("Gaussian kernel (RKHS)", d(k, "RKHS")),
                ("Additive + dominance", d(k, "GBLUP-A+D")),
            ],
        ),
        (
            "Machine learning",
            S.RF,
            [
                ("LASSO", d(src["lasso"], "LASSO")),
                ("Random forest, SNP", d(tr, "RF-SNP")),
                ("Random forest, block", d(tr, "RF-HAP")),
                ("Gradient boosting, SNP", d(tr, "HGB-SNP")),
                ("Gradient boosting, block", d(tr, "HGB-HAP")),
            ],
        ),
        (
            "Regulatory annotation",
            S.NONADD,
            [
                ("Annotation-weighted kernel", d(src["anno"], "Anno-S")),
                ("Immune peaks only", d(src["immune"], "Immune only")),
            ],
        ),
        (
            "Other traits",
            "#5E6470",
            [
                ("Two-count model", d(src["two"], "TWO")),
                ("SNP + 15 body traits", d(src["mtsnp"], "MT-SNP")),
                ("Block + 31 traits", d(src["mtall"], "MT-all")),
                ("Block + body + annotation", d(src["mtanno"], "MT-block+anno")),
            ],
        ),
        ("This study", S.GB, [("BKMT", d(src["mtblock"], "MT-block"))]),
    ]


if "4" in which:
    import schem

    f = S.fig(180, 160)
    axs = f.add_axes([0.03, 0.725, 0.965, 0.27])
    schem.draw(axs)
    axs.text(-0.022, 0.9, "a", transform=axs.transAxes, fontsize=9.5, fontweight="bold")
    gs = f.add_gridspec(1, 4, wspace=0.1, left=0.245, right=0.99, top=0.655, bottom=0.065)
    rows = []
    for ti, (trait, tlab, tc) in enumerate([("L", "Lymphocytes", CL), ("HL", "H/L", CR)]):
        base, groups = landscape(trait)
        for j, (sc, ttl) in enumerate(
            [("random", "Random folds"), ("gfamily", "Families held out")]
        ):
            ax = f.add_subplot(gs[ti * 2 + j])
            y = 0
            tk = []
            tl = []
            for gname, col, items in groups:
                if ti == 0 and j == 0:
                    ax.text(
                        -0.98,
                        y + 0.8,
                        gname,
                        transform=ax.get_yaxis_transform(),
                        fontsize=6,
                        fontweight="bold",
                        color=col,
                        ha="left",
                        va="center",
                    )
                for nm, dd0 in items:
                    tk.append(y)
                    tl.append(nm)
                    if sc in dd0.index.get_level_values("scheme"):
                        dd = dd0.xs(sc, level="scheme")
                        m, ci = S.ci95(dd)
                        fin = gname.startswith("This")
                        sig = m - ci > 0
                        ax.plot(
                            [m - ci, m + ci],
                            [y, y],
                            color=col,
                            lw=1.8 if fin else 1.1,
                            solid_capstyle="round",
                        )
                        ax.plot(
                            m,
                            y,
                            "o",
                            ms=4.6 if fin else 3.3,
                            color=col if sig else "white",
                            mec=col,
                            mew=0.9,
                            zorder=3,
                        )
                        rows.append(
                            dict(
                                trait=tlab,
                                group=gname,
                                model=nm,
                                scheme=sc,
                                n_folds=len(dd),
                                gblup=float(base.xs(sc, level="scheme").reindex(dd.index).mean()),
                                r=float(base.xs(sc, level="scheme").reindex(dd.index).mean() + m),
                                diff=m,
                                ci95=ci,
                                p=float(stats.ttest_1samp(dd, 0).pvalue),
                            )
                        )
                    y -= 1
                y -= 1.0
            ax.axvline(0, color=S.INK, lw=0.7)
            ax.set_ylim(y + 1.2, 1.6)
            ax.set_yticks(tk)
            ax.set_yticklabels(tl if (ti == 0 and j == 0) else [], fontsize=5.9)
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
            ax.set_xlim(-0.135, 0.065)
            ax.set_xticks([-0.1, -0.05, 0, 0.05])
            ax.set_xticklabels(["−0.10", "−0.05", "0", "0.05"], fontsize=5.6)
            ax.set_xlabel("Δ$\\it{r}$ from GBLUP", fontsize=6.3)
            ax.text(0, 1.012, ttl, transform=ax.transAxes, fontsize=6.3, va="bottom")
            S.grid(ax, "x")
            if j == 0:
                ax.text(
                    0,
                    1.065,
                    tlab,
                    transform=ax.transAxes,
                    fontsize=7.6,
                    fontweight="bold",
                    color=tc,
                    va="bottom",
                )
                S.tag(ax, "bc"[ti], dx=-0.12 if ti else -1.37, pts=17)
    pd.DataFrame(rows).to_csv(RL + "model_landscape.csv", index=False)
    S.save(f, "Fig4")
    print("fig4")

# ============================== Fig 5: what the final model adds ==============================
if "5" in which:
    mt = pd.read_csv(R + "L_multitrait.csv")
    bh = pd.read_csv(RL + "bench_HL.csv")
    bt = json.load(open(R + "L_bootstrap.json"))
    bt.update(json.load(open(R + "L_mt_bootstrap.json")))
    bR = json.load(open(RL + "boot_HL.json"))
    bd = pd.read_csv(RL + "body_traits.csv")
    dc = pd.read_csv(RL + "deciles.csv")
    f = S.fig(180, 118)
    gs = f.add_gridspec(
        2, 3, hspace=0.46, wspace=0.72, left=0.075, right=0.985, top=0.95, bottom=0.085
    )
    en = {
        "初生重": "Hatch weight",
        "体重": "Body weight",
        "胸宽": "Breast width",
        "胸深": "Breast depth",
        "胫长": "Shank length",
        "胫围": "Shank girth",
        "龙骨长": "Keel length",
        "体斜长": "Body length",
    }

    def name(t):
        age = "8 wk" if t.startswith("8周") else "16 wk" if t.startswith("16周") else ""
        core = t.replace("16周", "").replace("8周", "")
        return en[core] + (f", {age}" if age else "")

    bd["name"] = bd.trait.map(name)
    yy = np.arange(len(bd))[::-1]
    DX = -0.3
    ax = f.add_subplot(gs[0, 0])
    T(ax, "a", "Genome, body, both", dx=DX)
    ax.set_ylim(0, 0.37)
    for j, sc in enumerate(["random", "gfamily"]):
        for i, (k, c) in enumerate([("Body only", "#C9C4BA"), ("GBLUP", LL), ("MT-block", CL)]):
            m, ci = S.ci95(mt[(mt.scheme == sc) & (mt.learner == k)].r)
            bar(ax, j * 3.6 + i, m, c, 0.8, ci, "{:.3f}", fs=5.2)
    for lab, c in [("Body traits", "#C9C4BA"), ("GBLUP", LL), ("BKMT", CL)]:
        ax.bar(0, 0, color=c, label=lab)
    ax.legend(loc="upper right", fontsize=5.2)
    ax.set_xticks([1, 4.6])
    ax.set_xticklabels(["Random", "Family out"], fontsize=6)
    ax.set_ylabel("Predictive ability $\\it{r}$")
    S.grid(ax)
    ax = f.add_subplot(gs[0, 1])
    T(ax, "b", "Count or ratio", dx=DX)
    ax.set_ylim(0, 0.37)
    for j, sc in enumerate(["random", "gfamily"]):
        for i, (d_, c, lc) in enumerate([(mt, CL, LL), (bh, CR, LR)]):
            for q, (ln_, cc) in enumerate([("GBLUP", lc), ("MT-block", c)]):
                m, ci = S.ci95(d_[(d_.scheme == sc) & (d_.learner == ln_)].r)
                bar(ax, j * 5 + i * 2.2 + q * 0.9, m, cc, 0.82, ci, txt=False)
    for lab, c in [
        ("Lymph., GBLUP", LL),
        ("Lymph., BKMT", CL),
        ("H/L, GBLUP", LR),
        ("H/L, BKMT", CR),
    ]:
        ax.bar(0, 0, color=c, label=lab)
    ax.legend(loc="upper right", fontsize=5.2)
    ax.set_xticks([1.55, 6.55])
    ax.set_xticklabels(["Random", "Family out"], fontsize=6)
    ax.set_ylabel("Predictive ability $\\it{r}$")
    S.grid(ax)
    ax = f.add_subplot(gs[0, 2])
    T(ax, "c", "Count by predicted decile", dx=DX)
    for sc, ls in [("random", "-"), ("gfamily", (0, (3, 1.5)))]:
        for model, c in [("GBLUP", "#8E99A8"), ("MT-block", CL)]:
            v = dc[(dc.scheme == sc) & (dc.model == model)]
            ax.plot(
                v.decile,
                v.mean_sd,
                color=c,
                lw=1.2,
                ls=ls,
                marker="o",
                ms=2.4,
                mec="white",
                mew=0.3,
            )
    ax.plot([], [], color="#8E99A8", lw=1.2, label="GBLUP")
    ax.plot([], [], color=CL, lw=1.2, label="BKMT")
    ax.plot([], [], color=S.INK, lw=0.9, label="Random")
    ax.plot([], [], color=S.INK, lw=0.9, ls=(0, (3, 1.5)), label="Family out")
    ax.legend(loc="upper left", fontsize=5.2, ncol=2, columnspacing=0.8)
    ax.axhline(0, color=S.INK, lw=0.5)
    ax.set_xticks([1, 4, 7, 10])
    ax.set_xlabel("Decile of prediction")
    ax.set_ylabel("Lymphocyte count (s.d.)")
    ax.set_ylim(-0.62, 0.62)
    S.grid(ax)
    ax = f.add_subplot(gs[1, 0])
    T(ax, "d", "Gain, families resampled", dx=DX, y=1.05)
    y = 0
    tk = []
    tl = []
    for lab, src, c in [("Lymph.", bt, CL), ("H/L", bR, CR)]:
        for sc, sl in [("random", "random"), ("gfamily", "family out")]:
            for model, mk in [("Block", "s"), ("MT-block", "o")]:
                b_ = src[f"{sc}|{model}"]
                ax.plot([b_["lo"], b_["hi"]], [y, y], color=c, lw=1.3)
                ax.plot(
                    b_["diff"], y, mk, ms=4, color=c if b_["lo"] > 0 else "white", mec=c, mew=0.9
                )
                tk.append(y)
                tl.append(f"{lab} {sl}")
                y -= 1
        y -= 0.8
    ax.plot([], [], "s", ms=3.6, color="white", mec=S.INK, mew=0.8, label="Block")
    ax.plot([], [], "o", ms=3.8, color="white", mec=S.INK, mew=0.8, label="BKMT")
    ax.legend(loc="lower left", fontsize=5.2, handletextpad=0.2)
    ax.axvline(0, color=S.INK, lw=0.6)
    ax.set_yticks(tk)
    ax.set_yticklabels(tl, fontsize=5.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Δ$\\it{r}$ from GBLUP")
    ax.set_ylim(y + 0.2, 0.9)
    S.grid(ax, "x")
    for gi, (col, ttl, tag, c, xl) in enumerate(
        [
            ("ridge_beta", "Weight in the model", "e", CL, "Standardised coefficient"),
            ("rg", "Genetic correlation", "f", "#5E6470", "$\\it{r}$$_g$ with lymphocyte count"),
        ]
    ):
        ax = f.add_subplot(gs[1, 1 + gi])
        T(ax, tag, ttl, dx=DX, y=1.05)
        ax.barh(yy, bd[col], 0.66, color=c, zorder=2)
        ax.axvline(0, color=S.INK, lw=0.6)
        ax.set_yticks(yy)
        ax.set_yticklabels(bd.name, fontsize=5.3)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.7, len(bd) - 0.3)
        ax.set_xlabel(xl)
        S.grid(ax, "x")
    S.save(f, "Fig5")
    print("fig5")

# ============================== Fig 6: association ==============================
if "6" in which:
    chrlen = json.load(open(R + "chrlen.json"))
    chrs = [str(i) for i in range(1, 40) if str(i) in chrlen]
    M = 11066278
    reg = pd.read_csv(RL + "regional_L.csv.gz", dtype={"chr": str})
    GENES = {
        "1:69302023": [
            ("SULT4A1", 69093770, 69127233),
            ("PNPLA3", 69155961, 69173375),
            ("SAMM50", 69173521, 69194450),
            ("PARVB", 69198524, 69257381),
            ("PARVG", 69259275, 69280548),
            ("KIAA1644", 69355192, 69436880),
        ],
        "3:16951542": [
            ("PARP1", 16710009, 16740222),
            ("LIN9", 16743931, 16781497),
            ("ACBD3", 16782051, 16820857),
            ("LEFTY1", 16864273, 16867511),
            ("TMEM63A", 16879681, 16908659),
            ("EPHX1", 16915318, 16938021),
            ("ENAH", 16940563, 17072499),
            ("LBR", 17091982, 17123505),
            ("CNIH3", 17148027, 17220049),
        ],
        "3:18367522": [
            ("HLX", 18285971, 18290027),
            ("MTARC1", 18314032, 18327402),
            ("MARK1", 18336075, 18391707),
            ("RAB3GAP2", 18437816, 18478194),
            ("IARS2", 18478391, 18503247),
            ("EPRS", 18517304, 18554404),
        ],
        "4:85224948": [
            ("KDM3A", 85084938, 85113033),
            ("RNF103", 85121219, 85138832),
            ("RMND5A", 85147341, 85165884),
            ("CD8A", 85169697, 85175290),
            ("CD8A-like genes", 85179405, 85537756),
        ],
        "13:8392459": [
            ("ABLIM3", 8162896, 8198082),
            ("SH3TC2", 8206471, 8220629),
            ("ADRB2", 8261676, 8265017),
            ("UBTD2", 8362631, 8415021),
            ("STK10", 8420088, 8462533),
            ("SH3PXD2B", 8466393, 8531666),
            ("NEURL1B", 8534329, 8562441),
        ],
        "21:3529061": [
            ("SPSB1", 3318454, 3345211),
            ("SLC25A33", 3394530, 3413250),
            ("TMEM201", 3413197, 3440046),
            ("PIK3CD", 3461566, 3485978),
            ("CLSTN1", 3489329, 3524046),
            ("CTNNBIP1", 3539037, 3565029),
            ("UBE4B", 3591681, 3627672),
            ("KIF1B", 3629623, 3710350),
        ],
    }
    RS = {
        "1:69302023": "rs13659873",
        "3:16951542": "rs741376278",
        "3:18367522": "rs316537467",
        "4:85224948": "rs7323773967",
        "13:8392459": "rs316784993",
        "21:3529061": "rs317069631",
    }
    from matplotlib.colors import ListedColormap, BoundaryNorm

    LD = ListedColormap(["#2F4B7C", "#7FB3D5", "#0E8C7F", "#E0962B", "#C8553D"])
    LDN = BoundaryNorm([0, 0.2, 0.4, 0.6, 0.8, 1.0001], 5)
    HI = {"CD8A", "PIK3CD", "STK10", "HLX", "PARVG", "ENAH"}
    f = S.fig(180, 196)
    gs0 = f.add_gridspec(
        3,
        1,
        height_ratios=[0.5, 1.25, 0.62],
        hspace=0.27,
        left=0.065,
        right=0.985,
        top=0.975,
        bottom=0.05,
    )
    gsA = gs0[0].subgridspec(1, 12, wspace=1.4)
    gsB = gs0[1].subgridspec(2, 3, hspace=0.3, wspace=0.22)
    gsC = gs0[2].subgridspec(1, 6, wspace=0.3)
    lam = json.load(open(RL + "lambda.json"))
    mtR = np.load(R + "manhattan_thin.npz", allow_pickle=True)
    tracks = [("Lymphocytes", np.load(RL + "manhattan_L.npz", allow_pickle=True), CL, LL)]
    offs = {}
    for row, (lab, mt, col, lc) in enumerate(tracks):
        ch = mt["chr"].astype(str)
        ax = f.add_subplot(gsA[0, 0:9])
        off = 0
        ticks = []
        keep = mt["lp"] > 2
        for i, c in enumerate(chrs):
            m = (ch == c) & keep
            offs[c] = off
            ax.scatter(
                mt["pos"][m] + off,
                mt["lp"][m],
                s=0.8,
                color=[col, lc][i % 2],
                lw=0,
                rasterized=True,
            )
            hi_ = m & (mt["lp"] >= 6)
            ax.scatter(
                mt["pos"][hi_] + off, mt["lp"][hi_], s=7, color=col, ec="white", lw=0.3, zorder=4
            )
            ticks.append(off + chrlen[c] / 2)
            off += chrlen[c] + 4e6
        ax.axhline(6, color=S.INK, lw=0.6, ls=(0, (4, 2)))
        ax.set_xlim(-5e6, off)
        ax.set_ylim(2, 8.2)
        ax.set_yticks([2, 4, 6, 8])
        ax.set_ylabel("−log$_{10}$ $\\it{P}$")
        None
        if False:
            ax.set_xticks([])
        else:
            ax.set_xticks(ticks)
            ax.set_xticklabels(
                [
                    (
                        c
                        if int(c) in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 17, 20, 24, 28, 33, 39)
                        else ""
                    )
                    for c in chrs
                ],
                fontsize=5.4,
            )
            ax.set_xlabel("Chromosome", labelpad=1)
        if row == 0:
            S.tag(ax, "a", dx=-0.075)
            LEAD = ["PARVG", "ENAH", "HLX", "CD8A", "STK10", "PIK3CD"]
            from matplotlib.offsetbox import TextArea, HPacker, AnnotationBbox

            for ki, key in enumerate(GENES):
                c_, p_ = key.split(":")
                g_ = reg[reg.region == key]
                lab = TextArea(
                    LEAD[ki], textprops=dict(fontsize=5.8, fontstyle="italic", color=S.INK)
                )
                ax.add_artist(
                    AnnotationBbox(
                        lab,
                        (int(p_) + offs[c_], -np.log10(g_.p.min())),
                        xybox={0: (-2.5, 4.0), 1: (-4, 0), 2: (4, 0)}.get(ki, (0, 4.0)),
                        xycoords="data",
                        boxcoords="offset points",
                        box_alignment={0: (0, 0), 1: (1, 0.5), 2: (0, 0.5)}.get(ki, (0.5, 0)),
                        frameon=False,
                        pad=0,
                        zorder=5,
                    )
                )
    q = np.load(RL + "qq_L.npz")
    ax = f.add_subplot(gsA[0, 9:12])
    mx = float(q["exp"].max())
    ax.plot([0, mx], [0, mx], color=S.INK, lw=0.6, ls=(0, (4, 2)))
    ax.scatter(q["exp"], q["obs"], s=2.2, color=CL, lw=0, rasterized=True)
    ax.set_xlabel("Expected −log$_{10}$ $\\it{P}$")
    ax.set_ylabel("Observed −log$_{10}$ $\\it{P}$")
    ax.set_xlim(0, mx * 1.03)
    ax.set_ylim(0, 8.2)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.text(0.06, 0.9, f"λ = {lam['L']:.2f}", transform=ax.transAxes, fontsize=6.2)
    S.grid(ax)
    for ki, (key, genes) in enumerate(GENES.items()):
        c_, p_ = key.split(":")
        p_ = int(p_)
        g_ = reg[reg.region == key]
        ax = f.add_subplot(gsB[ki // 3, ki % 3])
        if ki == 2:
            axcb = ax
        x0, x1 = (p_ - 250000) / 1e6, (p_ + 250000) / 1e6
        o = np.argsort(g_.r2.values)
        sc_ = ax.scatter(
            g_.pos.values[o] / 1e6,
            -np.log10(g_.p.values[o]),
            c=g_.r2.values[o],
            cmap=LD,
            norm=LDN,
            s=3.4,
            lw=0,
            rasterized=True,
            zorder=2,
        )
        ax.plot(
            p_ / 1e6,
            -np.log10(g_.p.min()),
            "D",
            ms=4,
            color="#7B3FA0",
            mec=S.INK,
            mew=0.4,
            zorder=4,
        )
        ax.text(
            p_ / 1e6 + 0.012,
            -np.log10(g_.p.min()) + 0.05,
            RS[key],
            fontsize=5.4,
            va="center",
            ha="left",
        )
        ax.set_xlim(x0, x1)
        ax.set_ylim(-3.4, 7.6)
        ax.set_yticks([0, 2, 4, 6])
        ax.axhline(0, color=S.INK, lw=0.4)
        lanes = [-1e9, -1e9, -1e9]
        for gi, (nm, a, b) in enumerate(sorted(genes, key=lambda t: t[1])):
            a_, b_ = max(a / 1e6, x0), min(b / 1e6, x1)
            ln_ = 0 if nm.startswith("CD8A-like") else int(np.argmin(lanes))
            yy = -0.75 - ln_ * 0.85
            hi = nm in HI
            ax.plot(
                [a_, b_],
                [yy, yy],
                color=S.GB if hi else "#5E6470",
                lw=2.4 if hi else 1.8,
                solid_capstyle="butt",
            )
            ax.text(
                min(
                    max((a_ + b_) / 2, x0 + 0.0055 * len(nm) + 0.004), x1 - 0.0055 * len(nm) - 0.004
                ),
                yy - 0.2,
                nm,
                ha="center",
                va="top",
                fontsize=4.9 if not hi else 5.4,
                fontstyle="italic",
                fontweight="bold" if hi else "normal",
                color=S.GB if hi else S.INK,
            )
            lanes[ln_] = b_ + 0.05 * len(nm) / 6
        ax.add_artist(
            AnnotationBbox(
                HPacker(
                    children=[
                        TextArea(
                            LEAD[ki],
                            textprops=dict(
                                fontsize=6.2, fontweight="bold", fontstyle="italic", color=S.INK
                            ),
                        ),
                        TextArea(f"chr {c_}", textprops=dict(fontsize=5.8, color=S.INK)),
                    ],
                    align="baseline",
                    pad=0,
                    sep=3,
                ),
                (0.02, 0.975),
                xycoords="axes fraction",
                box_alignment=(0, 1),
                frameon=False,
                pad=0,
                zorder=5,
            )
        )
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.tick_params(axis="x", labelsize=5.6)
        if ki % 3 == 0:
            ax.set_ylabel("−log$_{10}$ $\\it{P}$")
        if ki >= 3:
            ax.set_xlabel("Position (Mb)")
        if ki == 0:
            S.tag(ax, "b", dx=-0.2)
    cax = axcb.inset_axes([0.52, 1.06, 0.46, 0.04])
    cb = f.colorbar(sc_, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    cb.set_ticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])
    cb.ax.tick_params(labelsize=5.2, length=1.5)
    cb.outline.set_linewidth(0.3)
    cax.set_title("$\\it{r}$² with lead SNP", fontsize=5.2, pad=2)
    lg = pd.read_csv(RL + "lead_geno_raw.csv")
    rj = np.random.default_rng(4)
    for ki, key in enumerate(GENES):
        d_ = lg[lg.region == key]
        ax = f.add_subplot(gsC[0, ki])
        grp = [d_.L[d_.a1copies == k].values for k in range(3)]
        a1_, a2_ = d_.a1.iloc[0], d_.a2.iloc[0]
        gl = [a2_ + a2_, a2_ + a1_, a1_ + a1_]
        for k, v in enumerate(grp):
            ax.scatter(
                k + rj.uniform(-0.2, 0.2, len(v)),
                v,
                s=1.6,
                color=[LL, "#5FB6AC", CL][k],
                alpha=0.55,
                lw=0,
                rasterized=True,
                zorder=1,
            )
        bp = ax.boxplot(
            grp,
            positions=[0, 1, 2],
            widths=0.5,
            showfliers=False,
            patch_artist=True,
            medianprops=dict(color=S.INK, lw=1.0),
            whiskerprops=dict(color=S.INK, lw=0.6),
            capprops=dict(color=S.INK, lw=0.6),
            boxprops=dict(lw=0.6, ec=S.INK),
            zorder=3,
        )
        for b_, c_ in zip(bp["boxes"], [LL, "#5FB6AC", CL]):
            b_.set_facecolor(c_)
            b_.set_alpha(0.85)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([f"{gl[k]}\n({len(v)})" for k, v in enumerate(grp)], fontsize=5.6)
        ax.set_yscale("log")
        ax.set_ylim(1.6, 520)
        ax.set_yticks([3, 10, 30, 100])
        ax.set_yticklabels(["3", "10", "30", "100"])
        ax.minorticks_off()
        ax.set_xlim(-0.6, 2.6)
        ax.text(
            0.05,
            0.975,
            LEAD[ki],
            transform=ax.transAxes,
            fontsize=6.2,
            fontweight="bold",
            fontstyle="italic",
            va="top",
        )
        ax.text(0.05, 0.895, RS[key], transform=ax.transAxes, fontsize=5.4, va="top")
        if ki == 0:
            ax.set_ylabel("Lymphocytes counted")
            S.tag(ax, "c", dx=-0.46)
        else:
            ax.set_yticklabels([])
        if ki == 2:
            ax.set_xlabel("Genotype (number of birds)", x=1.15)
    S.save(f, "Fig6")
    print("fig6")
if "S1" in which:
    chrlen = json.load(open(R + "chrlen.json"))
    chrs = [str(i) for i in range(1, 40) if str(i) in chrlen]
    lam = json.load(open(RL + "lambda.json"))
    f = S.fig(180, 92)
    gs = f.add_gridspec(
        2, 12, hspace=0.3, wspace=1.4, left=0.065, right=0.985, top=0.95, bottom=0.1
    )
    for row, (lab, mt, q, col, lc, lk) in enumerate(
        [
            (
                "Heterophils",
                np.load(RL + "manhattan_H.npz", allow_pickle=True),
                np.load(RL + "qq_H.npz"),
                CH,
                LH,
                "H",
            ),
            (
                "H/L",
                np.load(R + "manhattan_thin.npz", allow_pickle=True),
                np.load(R + "qq_thin.npz"),
                CR,
                LR,
                "HL",
            ),
        ]
    ):
        ch = mt["chr"].astype(str)
        ax = f.add_subplot(gs[row, 0:9])
        off = 0
        ticks = []
        keep = mt["lp"] > 2
        for i, c in enumerate(chrs):
            m = (ch == c) & keep
            ax.scatter(
                mt["pos"][m] + off,
                mt["lp"][m],
                s=0.8,
                color=[col, lc][i % 2],
                lw=0,
                rasterized=True,
            )
            hi_ = m & (mt["lp"] >= 6)
            ax.scatter(
                mt["pos"][hi_] + off, mt["lp"][hi_], s=7, color=col, ec="white", lw=0.3, zorder=4
            )
            ticks.append(off + chrlen[c] / 2)
            off += chrlen[c] + 4e6
        ax.axhline(6, color=S.INK, lw=0.6, ls=(0, (4, 2)))
        ax.set_xlim(-5e6, off)
        ax.set_ylim(2, 8.2)
        ax.set_yticks([2, 4, 6, 8])
        ax.set_ylabel("−log$_{10}$ $\\it{P}$")
        S.tag(ax, "ab"[row], dx=-0.075)
        S.head(ax, lab)
        ax.set_xticks(ticks)
        ax.set_xticklabels(
            [
                (
                    c
                    if (
                        row == 1
                        and int(c)
                        in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 17, 20, 24, 28, 33, 39)
                    )
                    else ""
                )
                for c in chrs
            ],
            fontsize=5.4,
        )
        if row == 1:
            ax.set_xlabel("Chromosome", labelpad=1)
        ax = f.add_subplot(gs[row, 9:12])
        mx = float(q["exp"].max())
        ax.plot([0, mx], [0, mx], color=S.INK, lw=0.6, ls=(0, (4, 2)))
        ax.scatter(q["exp"], q["obs"], s=2.2, color=col, lw=0, rasterized=True)
        ax.set_ylabel("Observed −log$_{10}$ $\\it{P}$")
        ax.set_xlim(0, mx * 1.03)
        ax.set_ylim(0, 8.2)
        ax.set_yticks([0, 2, 4, 6, 8])
        ax.text(0.06, 0.9, f"λ = {lam[lk]:.2f}", transform=ax.transAxes, fontsize=6.2)
        S.grid(ax)
        if row == 1:
            ax.set_xlabel("Expected −log$_{10}$ $\\it{P}$")
    S.save(f, "FigS1")
    print("figS1")
