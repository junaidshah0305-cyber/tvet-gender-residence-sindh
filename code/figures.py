"""Figures for Paper 1 (static, for print).

Figure 1  the model and the two questions it is asked (access and conversion)
Figure 2  group-specific path coefficients with 95% bootstrap intervals, primary model

Each figure is written twice: a PNG at 300 dpi for the PDF and Word builds, and a TIFF at
600 dpi in figures/for-upload/ for the journal's submission system (the journal accepts PS,
JPEG, or TIFF, at 300 dpi or more for colour and 1200 dpi for line art).

Colours: slots 1 and 2 of the validated categorical palette (blue #257de0, orange #f47230);
the two groups also differ in marker shape, so the figure reads in greyscale.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGS = ROOT / "results", ROOT / "figures"
UPLOAD = FIGS / "for-upload"
TEXT, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
C1, C2 = "#257de0", "#f47230"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": TEXT})


def save(fig, png_name, upload_name, upload_dpi=600):
    """PNG for the PDF and Word builds; RGB TIFF for upload (T&F: 1200 dpi line art, 300+ dpi colour)."""
    FIGS.mkdir(exist_ok=True)
    UPLOAD.mkdir(exist_ok=True)
    fig.savefig(FIGS / png_name, bbox_inches="tight")
    fig.savefig(UPLOAD / upload_name, dpi=upload_dpi, bbox_inches="tight", format="tiff",
                pil_kwargs={"compression": "tiff_lzw"})
    with Image.open(UPLOAD / upload_name) as im:  # flatten to RGB on white: no alpha channel
        rgb = Image.new("RGB", im.size, "white")
        rgb.paste(im, mask=im.getchannel("A"))
    rgb.save(UPLOAD / upload_name, format="TIFF", compression="tiff_lzw", dpi=(upload_dpi, upload_dpi))


def figure1():
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")
    boxes = {"TQ": (3, 21, "Training\nquality"), "SA": (37, 36, "Skill\nacquisition"),
             "ML": (37, 6, "Market\nlinkages"), "SN": (37, 21, "Support\nnetworks"),
             "SL": (73, 21, "Sustainable\nlivelihood")}
    w, h = 20, 9
    for key, (x, y, label) in boxes.items():
        edge = C1 if key == "ML" else MUTED
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc="white", ec=edge, lw=1.6 if key == "ML" else 1.0))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9.5, color=TEXT)

    def arrow(a, b, colour=MUTED, lw=1.0):
        xa, ya = boxes[a][0] + w, boxes[a][1] + h / 2
        xb, yb = boxes[b][0], boxes[b][1] + h / 2
        ax.add_patch(FancyArrowPatch((xa + 0.6, ya), (xb - 0.6, yb), arrowstyle="-|>", mutation_scale=10,
                                     color=colour, lw=lw))

    arrow("TQ", "SA")
    arrow("TQ", "ML", colour=C1, lw=1.6)
    arrow("SA", "SL")
    arrow("SN", "SL")
    arrow("ML", "SL", colour=C1, lw=1.6)
    ax.text(28.5, 36.5, "H4a, H4b\n(equal)", ha="right", va="center", fontsize=8.5, color=MUTED)
    ax.text(28.5, 13.0, "H2a, H3a", ha="right", va="center", fontsize=8.5, color=C1)
    ax.text(66.5, 13.0, "H2b, H3b", ha="left", va="center", fontsize=8.5, color=C1)
    ax.text(47, 2.2, "H5a, H5b: level of market linkages", ha="center", va="center", fontsize=8.5, color=C1)
    ax.text(50, 49, "Each path and each level is compared between women and men, and between rural and urban graduates",
            ha="center", va="top", fontsize=8.5, color=MUTED)
    ax.text(97, 2.2, "Paths = conversion; level = access", ha="right", va="center", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    save(fig, "figure1-model.png", "Figure1.tif", upload_dpi=1200)
    plt.close(fig)


def figure2():
    # Primary model: the item sets kept after the wording review (results/refined.json).
    grp = json.loads((RESULTS / "refined.json").read_text())["variants"]["primary"]["contrasts"]
    keys = ["TQ->SA", "TQ->ML", "SA->SL", "ML->SL", "SN->SL"]
    labels = ["Training quality → skill acquisition", "Training quality → market linkages",
              "Skill acquisition → livelihood", "Market linkages → livelihood", "Support networks → livelihood"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), dpi=300, sharey=True)
    for ax, cname, names in [(axes[0], "gender", ("Women", "Men")), (axes[1], "residence", ("Rural", "Urban"))]:
        P = grp[cname]["paths"]
        for i, k in enumerate(keys):
            y = len(keys) - 1 - i
            for off, side, colour, marker, name in [(0.14, "focal", C1, "o", names[0]),
                                                    (-0.14, "reference", C2, "s", names[1])]:
                ax.plot([P[k][f"{side}_lo"], P[k][f"{side}_hi"]], [y + off] * 2, color=colour, lw=2,
                        solid_capstyle="round")
                ax.plot(P[k][side], y + off, marker=marker, ms=6, color=colour, mec="white", mew=1.2,
                        label=name if i == 0 else None)
        ax.axvline(0, color=GRID, lw=1, zorder=0)
        ax.set_xlim(-0.2, 1.0)
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels(labels[::-1], fontsize=8.5)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Path coefficient (95% bootstrap interval)", fontsize=8.5)
        ax.set_title(f"{names[0]} (n = {grp[cname]['n_focal']}) and {names[1].lower()} (n = {grp[cname]['n_reference']})",
                     fontsize=9, color=TEXT)
        ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, "figure2-group-paths.png", "Figure2.tif")
    plt.close(fig)


if __name__ == "__main__":
    figure1()
    if (RESULTS / "refined.json").exists():
        figure2()
    print("figures written to", FIGS)
