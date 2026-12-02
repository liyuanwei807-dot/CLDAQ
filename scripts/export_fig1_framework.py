"""Export Fig.1 CLDAQ framework: text clipped inside boxes, no edge labels."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "figures" / "fig_framework.png"

_TITLE_FP = FontProperties(weight="bold")
_BODY_FP = FontProperties(weight="normal")


def box(ax, xy, wh, lines, fc, ec, fontsize=8.2, lw=1.4, title_weight="bold"):
    """Draw a rounded box; first line is bold title; text stays inside."""
    x, y = xy
    w, h = wh
    pad_y = 0.10
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.03",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
        zorder=2,
        clip_on=False,
    )
    ax.add_patch(p)

    n = len(lines)
    top = y + h - pad_y
    bot = y + pad_y
    span = max(top - bot, 1e-6)
    for i, (txt, weight) in enumerate(lines):
        yi = (top + bot) / 2 if n == 1 else top - (i + 0.5) * (span / n)
        is_title = i == 0 or weight == "bold"
        fp = _TITLE_FP if is_title else _BODY_FP
        t = ax.text(
            x + w / 2,
            yi,
            txt,
            ha="center",
            va="center",
            fontsize=(fontsize + 0.8) if is_title else fontsize,
            color="#1A202C",
            fontproperties=fp,
            zorder=3,
            clip_on=True,
        )
        t.set_clip_path(p)
        # force bold again (Windows backends sometimes ignore FontProperties alone)
        if is_title:
            t.set_fontweight("bold")
    return (x, y, w, h)


def edge(ax, pts, color="#2D3748", lw=1.35, ls="-"):
    for i in range(len(pts) - 1):
        ax.plot(
            [pts[i][0], pts[i + 1][0]],
            [pts[i][1], pts[i + 1][1]],
            color=color,
            lw=lw,
            ls=ls,
            solid_capstyle="round",
            zorder=1,
        )
    ax.annotate(
        "",
        xy=pts[-1],
        xytext=pts[-2],
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=11),
        zorder=1,
    )


def main():
    fig, ax = plt.subplots(figsize=(12.4, 7.8), dpi=220)
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 7.8)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(6.2, 7.5, "CLDAQ Framework", ha="center", va="center", fontsize=15, fontweight="bold", color="#1A365D")
    ax.text(
        6.2,
        7.18,
        "Shared sensitivity couples cross-layer distillation and mixed-precision QAT under a bit budget",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#4A5568",
    )

    # Larger boxes + shorter lines so text never exceeds bounds
    inp = box(
        ax,
        (0.45, 3.55),
        (1.45, 0.95),
        [("Input image", "bold"), ("(batch training)", "normal")],
        "#EDF2F7",
        "#4A5568",
        fontsize=8.5,
    )
    teacher = box(
        ax,
        (2.15, 5.25),
        (2.05, 1.35),
        [
            ("Teacher (full precision)", "bold"),
            ("ResNet-34, frozen", "normal"),
            ("Multi-stage features", "normal"),
            ("+ classification logits", "normal"),
        ],
        "#C6F6D5",
        "#276749",
    )
    student = box(
        ax,
        (2.15, 1.95),
        (2.05, 1.45),
        [
            ("Student (QAT)", "bold"),
            ("ResNet-18 / MobileNetV2", "normal"),
            ("Fake quantization (W & A)", "normal"),
            ("Multi-stage features + logits", "normal"),
        ],
        "#FEEBC8",
        "#C05621",
    )
    sens = box(
        ax,
        (4.50, 3.35),
        (2.45, 1.60),
        [
            ("Shared sensitivity", "bold"),
            ("(coupling core)", "normal"),
            ("Feature distortion + EMA", "normal"),
            ("Higher score: more sensitive", "normal"),
        ],
        "#FEFCBF",
        "#B7791F",
        lw=2.0,
        fontsize=8.0,
    )
    fd = box(
        ax,
        (7.20, 5.20),
        (2.90, 1.50),
        [
            ("Cross-layer distillation", "bold"),
            ("SemCKD-style attention", "normal"),
            ("1x1 projectors + matching", "normal"),
            ("Optionally reweighted", "normal"),
        ],
        "#C6F6D5",
        "#276749",
        fontsize=8.0,
    )
    bits = box(
        ax,
        (7.20, 3.35),
        (2.90, 1.50),
        [
            ("Mixed-precision bit allocation", "bold"),
            ("Candidates: 4-bit / 8-bit", "normal"),
            ("Average budget ~ 5 bits", "normal"),
            ("Raise sensitive stages first", "normal"),
        ],
        "#FEEBC8",
        "#C05621",
        fontsize=8.0,
    )
    loss = box(
        ax,
        (7.25, 1.90),
        (2.75, 1.15),
        [
            ("Joint training objective", "bold"),
            ("Task loss + logit distillation", "normal"),
            ("+ cross-layer feature loss", "normal"),
        ],
        "#EBF8FF",
        "#2B6CB0",
        lw=2.0,
    )
    fb = box(
        ax,
        (2.15, 0.45),
        (7.85, 0.70),
        [
            ("Periodic feedback every K epochs", "bold"),
            ("Refresh bits from sensitivity, then re-quantize student", "normal"),
        ],
        "#BEE3F8",
        "#2B6CB0",
        fontsize=8.0,
    )

    ax.text(
        6.2,
        0.15,
        "Legend: green = teacher / distillation · orange = student / bits · yellow = sensitivity · blue = objective / feedback\n"
        "Solid = forward path · Dashed = feedback / auxiliary paths (outer channels only)",
        ha="center",
        va="center",
        fontsize=7.2,
        color="#2D3748",
    )

    G1, G2 = 4.35, 7.05
    TOP, BOT, LEFT, RIGHT = 6.90, 1.55, 0.25, 10.70
    FB_Y, BITMAP_Y = 1.30, 1.68

    edge(ax, [(inp[0] + inp[2], inp[1] + inp[3] * 0.7), (2.0, inp[1] + inp[3] * 0.7), (2.0, teacher[1] + teacher[3] * 0.35), (teacher[0], teacher[1] + teacher[3] * 0.35)])
    edge(ax, [(inp[0] + inp[2], inp[1] + inp[3] * 0.3), (2.0, inp[1] + inp[3] * 0.3), (2.0, student[1] + student[3] * 0.7), (student[0], student[1] + student[3] * 0.7)])

    edge(
        ax,
        [(teacher[0] + teacher[2], teacher[1] + teacher[3] * 0.3), (G1, teacher[1] + teacher[3] * 0.3), (G1, sens[1] + sens[3] * 0.72), (sens[0], sens[1] + sens[3] * 0.72)],
        color="#276749",
    )
    edge(
        ax,
        [(student[0] + student[2], student[1] + student[3] * 0.65), (G1, student[1] + student[3] * 0.65), (G1, sens[1] + sens[3] * 0.28), (sens[0], sens[1] + sens[3] * 0.28)],
        color="#C05621",
    )

    edge(
        ax,
        [(sens[0] + sens[2], sens[1] + sens[3] * 0.72), (G2, sens[1] + sens[3] * 0.72), (G2, fd[1] + fd[3] * 0.5), (fd[0], fd[1] + fd[3] * 0.5)],
        color="#B7791F",
        lw=1.6,
    )
    edge(
        ax,
        [(sens[0] + sens[2], sens[1] + sens[3] * 0.28), (G2, sens[1] + sens[3] * 0.28), (G2, bits[1] + bits[3] * 0.5), (bits[0], bits[1] + bits[3] * 0.5)],
        color="#B7791F",
        lw=1.6,
    )

    edge(
        ax,
        [(fd[0] + fd[2], fd[1] + fd[3] * 0.5), (RIGHT, fd[1] + fd[3] * 0.5), (RIGHT, loss[1] + loss[3] * 0.5), (loss[0] + loss[2], loss[1] + loss[3] * 0.5)],
        color="#2B6CB0",
    )

    edge(
        ax,
        [
            (teacher[0] + teacher[2] * 0.7, teacher[1] + teacher[3]),
            (teacher[0] + teacher[2] * 0.7, TOP),
            (RIGHT + 0.2, TOP),
            (RIGHT + 0.2, loss[1] + loss[3] + 0.1),
            (loss[0] + loss[2] * 0.75, loss[1] + loss[3] + 0.1),
            (loss[0] + loss[2] * 0.75, loss[1] + loss[3]),
        ],
        color="#276749",
        ls="--",
        lw=1.1,
    )

    edge(
        ax,
        [
            (student[0] + student[2] * 0.35, student[1]),
            (student[0] + student[2] * 0.35, BOT),
            (loss[0] + loss[2] * 0.25, BOT),
            (loss[0] + loss[2] * 0.25, loss[1]),
        ],
        color="#C05621",
        ls="--",
        lw=1.1,
    )

    edge(
        ax,
        [
            (bits[0] + bits[2], bits[1] + bits[3] * 0.2),
            (RIGHT, bits[1] + bits[3] * 0.2),
            (RIGHT, BITMAP_Y),
            (student[0] + student[2] * 0.75, BITMAP_Y),
            (student[0] + student[2] * 0.75, student[1]),
        ],
        color="#C05621",
        ls="--",
        lw=1.2,
    )

    edge(
        ax,
        [
            (sens[0], sens[1] + sens[3] * 0.85),
            (LEFT, sens[1] + sens[3] * 0.85),
            (LEFT, FB_Y),
            (fb[0] + fb[2] * 0.2, FB_Y),
            (fb[0] + fb[2] * 0.2, fb[1] + fb[3]),
        ],
        color="#2B6CB0",
        ls="--",
        lw=1.1,
    )
    edge(
        ax,
        [
            (bits[0] + bits[2], bits[1] + 0.05),
            (RIGHT + 0.25, bits[1] + 0.05),
            (RIGHT + 0.25, FB_Y),
            (fb[0] + fb[2] * 0.85, FB_Y),
            (fb[0] + fb[2] * 0.85, fb[1] + fb[3]),
        ],
        color="#2B6CB0",
        ls="--",
        lw=1.1,
    )
    edge(
        ax,
        [
            (fb[0], fb[1] + fb[3] * 0.5),
            (LEFT, fb[1] + fb[3] * 0.5),
            (LEFT, student[1] - 0.15),
            (student[0] + 0.25, student[1] - 0.15),
            (student[0] + 0.25, student[1]),
        ],
        color="#2B6CB0",
        ls="--",
        lw=1.35,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
