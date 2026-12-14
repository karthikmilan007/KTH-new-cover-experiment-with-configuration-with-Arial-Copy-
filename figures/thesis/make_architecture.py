"""Layer-level architecture of the two-stage model (Chapter 4).
Usage: python make_architecture.py <out_dir> [--preview]
Drawn at the text width of the thesis (130 mm), one axis unit = 1 mm."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "font.size": 7.6, "pdf.fonttype": 42})
K, EG, EB, EO = "#222222", "#555555", "#2f6db5", "#c85f1f"
W, H = 130, 112
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def region(x0, y0, x1, y1, label, fc, ec, right=False):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, zorder=0,
                                boxstyle="round,pad=0,rounding_size=1.5",
                                fc=fc, ec=ec, lw=0.7))
    ax.text(x1 - 2 if right else x0 + 2, y1 - 1.6, label, color=ec, fontweight="bold",
            fontsize=8.8, ha="right" if right else "left", va="top")


def box(x, y, w, h, text, ec=EG, fc="white", lw=0.8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=3,
                                boxstyle="round,pad=0,rounding_size=0.9",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x, y, text, ha="center", va="center", linespacing=1.3, zorder=4,
            fontsize=7)


def arrow(pts, c=K, ls="-"):
    """Polyline through pts with one large head at the end."""
    if len(pts) > 2:
        ax.plot(*zip(*pts[:-1]), color=c, lw=1.3, ls=ls, zorder=2,
                solid_capstyle="butt", solid_joinstyle="miter")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=c, lw=1.3, ls=ls,
                                mutation_scale=10, shrinkA=0, shrinkB=0))


C = [14, 39.5, 65, 90.5, 116]     # column centres
BW, HALF = 19, 9.5             # box width, half width
YE, Y1, Y2, YT = 94, 62, 27, 7    # encoder, stage 1, stage 2, true labels

region(1.5, 80.5, 77, 110.5, "Shared encoder", "#f7f7f7", EG)
region(1.5, 47.5, 52, 76.5, "Stage 1: dimension stage", "#eef4fb", EB)
region(1.5, 13.5, 128.5, 43.5, "Stage 2: MOS stage", "#fdf3ec", EO,
       right=True)

# shared encoder, left to right
box(C[0], YE, BW, 17, "XLS-R features\n(layer 12)\n$1920 \\times 500$",
    fc="#ececec")
box(C[1], YE, BW, 22, "Conv block $\\times$ 2:\nConv1d (32, 5)\nLayerNorm\n"
    "ReLU, dropout\nMax-pool 5")
box(C[2], YE, BW, 17, "Flatten\n$32 \\times 19$ to\n$\\mathbf{h} \\in \\mathbb{R}^{608}$", lw=1.3)
arrow([(C[0] + HALF, YE), (C[1] - HALF, YE)])
arrow([(C[1] + HALF, YE), (C[2] - HALF, YE)])

# h feeds both stages
arrow([(C[2], YE - 8.5), (C[2], Y2 + 8)])
arrow([(C[2], Y1), (C[1] + HALF, Y1)])
ax.plot([C[2]], [Y1], "o", ms=3.6, color=K, zorder=3)
ax.text(C[2] + 1.6, Y1, "$\\mathbf{h}$ goes to\nboth stages", va="center",
        ha="left", fontsize=7.4)

# stage 1, right to left
box(C[1], Y1, BW, 16, "Dense 64, ReLU\nDense 32, ReLU\nDense 14")
box(C[0], Y1, BW, 16, "$\\boldsymbol{\\mu}_d$, $\\boldsymbol{\\Sigma}_d$\n"
    "NOI, COL,\nDIS, LOUD", ec=EB, lw=1.5)
arrow([(C[1] - HALF, Y1), (C[0] + HALF, Y1)])

# stage 2, left to right
box(C[0], Y2, BW, 16, "Dimension\nvalues\n$\\mathbf{q} \\in \\mathbb{R}^4$")
box(C[1], Y2, BW, 16, "Dense 32, ReLU\nDense 16")
box(C[2], Y2, BW, 16, "Concatenate\n$608 + 16$")
box(C[3], Y2, BW, 16, "Dense 64, ReLU\nDense 32\nDense 2")
box(C[4], Y2, BW, 16, "$\\mu_m$, $\\sigma_m^2$\nMOS", ec=EO, lw=1.5)
for a, b in zip(C[:-1], C[1:]):
    arrow([(a + HALF, Y2), (b - HALF, Y2)])

# the two sources of q
arrow([(C[0], Y1 - 8), (C[0], Y2 + 8)], c=EB)
ax.text(C[0] + 1.8, 45.5, "(a) predicted $\\boldsymbol{\\mu}_d$: MOS-only clips, "
        "test time", color=EB, va="center", ha="left", fontsize=7.4)
box(C[0], YT - 2, BW, 7, "True labels", fc="#ececec")
arrow([(C[0], YT + 1.5), (C[0], Y2 - 8)], ls="-")
ax.text(C[0] + HALF + 1.8, YT - 2, "(b) true dimension values: fully labelled "
        "clips in training", va="center", ha="left", fontsize=7.4)

fig.savefig(os.path.join(OUT, "architecture.pdf"))
if "--preview" in sys.argv:
    fig.savefig(os.path.join(OUT, "architecture_preview.png"), dpi=220)
