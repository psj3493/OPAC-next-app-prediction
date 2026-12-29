"""Shared style of the figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

TEAL, BROWN, GREEN, SLATE, RED = "#176B87", "#B35C1E", "#4F7F3B", "#6F7782", "#B22222"
TITLE = {"LSApp": "LSApp", "Tsinghua": "Tsinghua App Usage", "SOI": "SOI"}

plt.rcParams.update({
    "font.family": ["Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8.5,
    "pdf.fonttype": 42, "axes.linewidth": .8, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.axisbelow": True, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": .7,
    "ytick.major.width": .7, "grid.color": "#e6e6e6", "grid.linewidth": .6, "legend.fontsize": 8,
    "legend.frameon": False, "lines.linewidth": 1.3, "lines.markersize": 4.2})


def panels(n, width=7.2, height=2.8, **options):
    fig, ax = plt.subplots(1, n, figsize=(width, height), squeeze=False, layout="constrained", **options)
    return fig, ax[0]


def name_panels(axes, titles):
    """Titles (a), (b), ... below the panels."""
    for a, letter, t in zip(axes, "abcdefgh", titles):
        a.set_title(f"({letter}) {t}", y=-.42, fontsize=9.5)


def save(fig, path):
    for ending in ("png", "pdf"):
        fig.savefig(f"{path}.{ending}", dpi=400, facecolor="white")
    plt.close(fig)
    print("written", path)
