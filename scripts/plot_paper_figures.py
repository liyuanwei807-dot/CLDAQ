"""Generate paper figures: framework, bit allocation, accuracy-bit scatter."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def plot_bit_allocation() -> Path:
    cfg = json.loads((ROOT / "outputs/cifar100_resnet18/bit_config_ep120.json").read_text(encoding="utf-8"))
    stages = list(cfg["stage_bits"].keys())
    bits = [cfg["stage_bits"][s] for s in stages]
    fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=160)
    colors = ["#1f4e79" if b == 8 else "#c45c26" for b in bits]
    ax.bar(stages, bits, color=colors, width=0.6)
    ax.set_ylabel("Weight bit-width")
    ax.set_xlabel("ResNet-18 stage")
    ax.set_ylim(0, 10)
    ax.set_title("CLDAQ final bit allocation (B≈5)")
    ax.axhline(5.0, color="#666666", ls="--", lw=1, label="avg budget B=5")
    ax.legend(frameon=False, loc="upper right")
    for s, b in zip(stages, bits):
        ax.text(s, b + 0.25, str(b), ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    path = OUT / "fig_bit_allocation.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_accuracy_bit() -> Path:
    points = [
        ("FP", 32, 77.82, "#888888"),
        ("Teacher", 32, 77.37, "#aaaaaa"),
        ("W8", 8.0, 77.96, "#5b8c5a"),
        ("KD+W8", 8.0, 78.34, "#2a9d8f"),
        ("SemCKD+W8", 8.0, 78.88, "#264653"),
        ("W4", 4.0, 76.77, "#c45c26"),
        ("iso-bit", 5.01, 78.42, "#7a9e9f"),
        ("Ours", 5.01, 78.46, "#1f4e79"),
    ]
    fig, ax = plt.subplots(figsize=(5.4, 3.4), dpi=160)
    for name, bit, acc, c in points:
        if name == "Ours":
            ax.errorbar([bit], [acc], yerr=[0.20], fmt="o", color=c, markersize=9, capsize=3, label="Ours ±std")
        else:
            ax.scatter([bit], [acc], s=55, c=c, label=name)
        ax.annotate(name, (bit, acc), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("Average weight bits")
    ax.set_ylabel("CIFAR-100 Top-1 (%)")
    ax.set_title("Accuracy–bit trade-off")
    ax.set_xlim(0, 36)
    ax.set_ylim(76.2, 79.1)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    path = OUT / "fig_accuracy_bit.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_framework() -> Path:
    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=160)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("CLDAQ Framework", fontsize=13, pad=8)

    def box(x, y, w, h, text, fc):
        p = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.15",
            facecolor=fc,
            edgecolor="#1f4e79",
            linewidth=1.2,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="->",
                mutation_scale=12,
                color="#333333",
                lw=1.1,
            )
        )

    box(0.3, 7.2, 3.2, 1.8, "Input\nimage", "#f7f7f7")
    box(4.0, 7.2, 3.6, 1.8, "Teacher FP\nfeatures F_T", "#d9e8d4")
    box(4.0, 4.2, 3.6, 1.8, "Student QAT\nfeatures F_S", "#f3e2d0")
    box(8.5, 5.5, 3.8, 2.2, "Shared sensitivity\ns_l (EMA distortion)", "#fff2cc")
    box(13.0, 7.2, 6.2, 1.8, "Cross-layer attention a_ij\n-> L_FD (+ L_KD, L_CE)", "#d9e8d4")
    box(13.0, 4.2, 6.2, 1.8, "Mixed-precision bits b_l\nunder budget B~5", "#f3e2d0")
    box(8.5, 1.5, 6.5, 1.6, "Periodic feedback every K epochs\nupdate {b_l} from s_l", "#e8eef5")

    arrow(3.5, 8.1, 4.0, 8.1)
    arrow(3.5, 5.1, 4.0, 5.1)
    arrow(7.6, 8.0, 8.5, 6.8)
    arrow(7.6, 5.0, 8.5, 6.2)
    arrow(12.3, 6.8, 13.0, 8.0)
    arrow(12.3, 6.2, 13.0, 5.2)
    arrow(11.5, 5.5, 11.5, 3.1)
    arrow(15.0, 4.2, 13.5, 3.1)

    path = OUT / "fig_framework.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    paths = [plot_framework(), plot_bit_allocation(), plot_accuracy_bit()]
    (OUT / "figure_captions.md").write_text(
        "\n".join(
            [
                "# Figure captions",
                "",
                "**Fig.1** Overview of CLDAQ. A shared sensitivity score drives cross-layer FD and mixed-precision allocation under budget B, with periodic feedback.",
                "",
                "**Fig.2** Final stage bit allocation of CLDAQ on ResNet-18 (CIFAR-100).",
                "",
                "**Fig.3** Accuracy–bit trade-off. Ours reports mean±std over 3 seeds.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    for x in paths:
        print("Wrote", x)


if __name__ == "__main__":
    main()
