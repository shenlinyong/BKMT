"""Figure style: 180 mm wide, Arial, lower-case bold panel letters."""

import matplotlib as mpl, matplotlib.pyplot as plt, numpy as np, os

MM = 1 / 25.4
INK = "#1F2430"
MUTE = "#6B7280"
RULE = "#D9D6CF"
PAPER = "#F6F4EF"
SNP = "#2F4B7C"  # additive SNP kernel / GBLUP
BLK = "#0E8C7F"  # multilocus blocks
NONADD = "#8E5B9E"  # RKHS, dominance
RF = "#E0962B"
GB = "#C8553D"
LASSO = "#9A8F80"
NULL = "#BDB7AB"
NULL2 = "#8F887B"
LIGHT = {SNP: "#A9B8D3", BLK: "#9FD3CC", RF: "#F2CF96", GB: "#E7AFA2"}
BATCH = ["#2F4B7C", "#0E8C7F", "#E0962B"]
LEARN = {
    "GBLUP-A": SNP,
    "GBLUP-HAP": BLK,
    "GBLUP-A+HAP": "#17635F",
    "GBLUP-A+D": NONADD,
    "RKHS": "#B784C4",
    "LASSO-SNP": LASSO,
    "RF-SNP": LIGHT[RF],
    "RF-block": RF,
    "HGB-SNP": LIGHT[GB],
    "HGB-block": GB,
    "COMP": "#111827",
}
NAME = {
    "GBLUP-A": "GBLUP · SNP",
    "GBLUP-HAP": "GBLUP · block",
    "GBLUP-A+HAP": "GBLUP · SNP + block",
    "GBLUP-A+D": "GBLUP · A + D",
    "RKHS": "RKHS · Gaussian",
    "LASSO-SNP": "LASSO · SNP",
    "RF-SNP": "Random forest · SNP",
    "RF-block": "Random forest · block",
    "HGB-SNP": "Gradient boosting · SNP",
    "HGB-block": "Gradient boosting · block",
    "COMP": "Component GBLUP · SNP",
}
ORDER = [
    "GBLUP-A",
    "GBLUP-HAP",
    "GBLUP-A+HAP",
    "GBLUP-A+D",
    "RKHS",
    "LASSO-SNP",
    "RF-SNP",
    "RF-block",
    "HGB-SNP",
    "HGB-block",
]


def setup():
    import glob as _g
    from matplotlib import font_manager as _fm

    for _d in [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts"),
        "/System/Library/Fonts/Supplemental",
        "/Library/Fonts",
        "C:/Windows/Fonts",
    ]:
        for _f in _g.glob(os.path.join(_d, "Arial*.ttf")) + _g.glob(os.path.join(_d, "arial*.ttf")):
            _fm.fontManager.addfont(_f)
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.cal": "Arial",
            "mathtext.sf": "Arial",
            "mathtext.tt": "Arial",
            "font.size": 7,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.3,
            "legend.fontsize": 6.2,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.3,
            "ytick.major.size": 2.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "legend.frameon": False,
            "legend.handlelength": 1.1,
            "legend.handletextpad": 0.45,
            "legend.borderaxespad": 0.2,
            "lines.linewidth": 1.0,
            "pdf.fonttype": 42,
            "savefig.dpi": 450,
            "axes.unicode_minus": True,
            "mathtext.default": "regular",
            "hatch.linewidth": 0.5,
        }
    )


def fig(w=180, h=100):
    return plt.figure(figsize=(w * MM, h * MM))


def tag(ax, s, dx=-0.16, dy=1.05, pts=5.5):
    ax.annotate(
        s,
        xy=(dx, 1),
        xycoords="axes fraction",
        xytext=(0, pts),
        textcoords="offset points",
        fontsize=9.5,
        fontweight="bold",
        va="baseline",
        ha="left",
        annotation_clip=False,
    )


def head(ax, s, sub=None, y=1.05):
    ax.annotate(
        s,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(0, 5.5),
        textcoords="offset points",
        fontsize=7.3,
        fontweight="bold",
        va="baseline",
        ha="left",
        annotation_clip=False,
    )


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=RULE, lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def save(f, name, out=None):
    out = out or os.environ.get("FIG_OUT", "out")
    os.makedirs(out, exist_ok=True)
    f.savefig(f"{out}/{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    f.savefig(f"{out}/{name}.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(f)
