"""
Create a team-safe visual explaining the stereo depth anti-spoof pipeline.

Output:
  research/stereo_matching/figs/stereo_depth_method_visual.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


OUT = Path(__file__).resolve().parent / "figs" / "stereo_depth_method_visual.png"


def add_box(ax, xy, w, h, title, body, fc="#ffffff", ec="#243447"):
    box = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        linewidth=1.6,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(box)
    ax.text(xy[0] + w / 2, xy[1] + h * 0.68, title, ha="center", va="center", fontsize=13, weight="bold")
    ax.text(xy[0] + w / 2, xy[1] + h * 0.34, body, ha="center", va="center", fontsize=9.5, linespacing=1.2)
    return box


def add_arrow(ax, start, end, color="#243447", lw=2.0, ms=14):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=ms,
            linewidth=lw,
            color=color,
            shrinkA=2,
            shrinkB=2,
        )
    )


def draw_geometry(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.02, 0.95, "1) Stereo capture geometry", fontsize=17, weight="bold", color="#17212b")
    ax.text(0.02, 0.905, "Two parallel cameras observe the same face from slightly different x positions.", fontsize=10.5)

    cam_l = (0.18, 0.16)
    cam_r = (0.43, 0.16)
    face_center = (0.31, 0.70)
    nose = (0.31, 0.62)
    cheek_l = (0.22, 0.68)
    cheek_r = (0.40, 0.68)

    for x, y, label in [(cam_l[0], cam_l[1], "Camera L"), (cam_r[0], cam_r[1], "Camera R")]:
        ax.add_patch(Rectangle((x - 0.045, y - 0.04), 0.09, 0.06, fc="#1d4ed8", ec="#0f172a", lw=1.4))
        ax.add_patch(Rectangle((x - 0.023, y + 0.02), 0.046, 0.03, fc="#60a5fa", ec="#0f172a", lw=1.0))
        ax.add_patch(Circle((x, y - 0.01), 0.018, fc="#020617", ec="#e2e8f0", lw=0.8))
        ax.text(x, y - 0.075, label, ha="center", va="top", fontsize=10, weight="bold")

    ax.plot([cam_l[0], cam_r[0]], [0.08, 0.08], color="#0f172a", lw=2)
    ax.text((cam_l[0] + cam_r[0]) / 2, 0.045, "Baseline B = 100 mm", ha="center", fontsize=11, weight="bold")

    ax.add_patch(Circle(face_center, 0.135, fc="#f5c7a9", ec="#7c2d12", lw=1.4))
    ax.add_patch(Polygon([[0.285, 0.71], [0.335, 0.71], [0.31, 0.60]], closed=True, fc="#d97706", ec="#7c2d12", lw=1.0))
    ax.add_patch(Circle((0.265, 0.73), 0.012, fc="#111827"))
    ax.add_patch(Circle((0.355, 0.73), 0.012, fc="#111827"))
    ax.plot([0.27, 0.35], [0.58, 0.58], color="#7c2d12", lw=1.2)
    ax.text(0.31, 0.84, "3D face", ha="center", fontsize=11, weight="bold")

    for point, color, label in [(nose, "#dc2626", "nose: closer"), (cheek_l, "#059669", "cheeks: farther"), (cheek_r, "#059669", "")]:
        ax.plot([cam_l[0], point[0]], [cam_l[1], point[1]], color=color, lw=1.5, alpha=0.9)
        ax.plot([cam_r[0], point[0]], [cam_r[1], point[1]], color=color, lw=1.5, alpha=0.9, ls="--")
        if label:
            ax.text(point[0] - 0.17, point[1] + 0.015, label, fontsize=9.5, color=color, weight="bold")

    ax.text(
        0.60,
        0.70,
        "Same 3D point appears at\nslightly different x positions:",
        fontsize=11,
        weight="bold",
        color="#17212b",
    )
    ax.text(0.62, 0.60, "disparity d = x_left - x_right", fontsize=12, color="#111827")
    ax.text(0.62, 0.52, "Depth estimate:", fontsize=11, weight="bold")
    ax.text(0.64, 0.44, "Z = f * B / d", fontsize=22, weight="bold", color="#b91c1c")
    ax.text(0.62, 0.34, "larger disparity -> closer surface\nsmaller disparity -> farther surface", fontsize=10.5)


def draw_pipeline(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.02, 0.95, "2) Processing pipeline", fontsize=17, weight="bold", color="#17212b")

    xs = [0.03, 0.22, 0.41, 0.60, 0.79]
    w, h = 0.15, 0.18
    boxes = [
        ("Stereo frames", "left + right\nB ~= 100 mm", "#eff6ff"),
        ("Face mask", "MediaPipe\nlandmarks", "#f0fdf4"),
        ("Stereo match", "RAFT / HITNet\nor SGBM", "#fff7ed"),
        ("Disparity", "x-shift per\nface point", "#fef2f2"),
        ("Depth relief", "relative map\nfor liveness", "#f5f3ff"),
    ]

    for i, (title, body, color) in enumerate(boxes):
        add_box(ax, (xs[i], 0.66), w, h, title, body, color)
        if i < len(boxes) - 1:
            add_arrow(ax, (xs[i] + w + 0.012, 0.75), (xs[i + 1] - 0.012, 0.75))

    # Mini disparity/depth visualization.
    xx, yy = np.meshgrid(np.linspace(-1, 1, 170), np.linspace(-1, 1, 140))
    mask = (xx / 0.78) ** 2 + (yy / 0.95) ** 2 <= 1
    relief = 0.55 + 0.18 * np.exp(-((xx / 0.18) ** 2 + ((yy + 0.05) / 0.32) ** 2))
    relief += 0.08 * np.exp(-(((xx - 0.22) / 0.25) ** 2 + ((yy + 0.05) / 0.45) ** 2))
    relief += 0.08 * np.exp(-(((xx + 0.22) / 0.25) ** 2 + ((yy + 0.05) / 0.45) ** 2))
    relief -= 0.22 * np.abs(xx)
    relief[~mask] = np.nan

    ax.imshow(relief, extent=(0.10, 0.34, 0.18, 0.55), cmap="turbo", origin="lower", aspect="auto")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.22, 0.58, "Relative depth / relief", ha="center", fontsize=11, weight="bold")
    ax.text(0.22, 0.14, "center/nose region closer\nface boundary farther", ha="center", fontsize=9.5)

    ax.text(0.48, 0.50, "Decision output", fontsize=13, weight="bold", color="#17212b")
    add_box(ax, (0.46, 0.29), 0.18, 0.14, "3D liveness", "live / spoof /\nuncertain", "#ecfdf5")
    add_box(ax, (0.70, 0.29), 0.20, 0.14, "Identity", "ArcFace stays\nseparate", "#eef2ff")
    add_arrow(ax, (0.64, 0.36), (0.70, 0.36), color="#64748b")
    ax.text(
        0.47,
        0.19,
        "Stereo depth is used for anti-spoofing.\nIt does not replace face identity matching.",
        fontsize=10.5,
        color="#334155",
    )


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(16, 9), dpi=180)
    fig.patch.set_facecolor("#f8fafc")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.06)

    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    draw_geometry(ax1)
    draw_pipeline(ax2)

    fig.suptitle("Stereo 3D Anti-Spoof: from two parallel cameras to a relative depth map", fontsize=20, weight="bold", y=0.985)
    fig.text(
        0.5,
        0.02,
        "Current research status: relative depth only. Metric millimeter depth requires stereo calibration and rectification.",
        ha="center",
        fontsize=10.5,
        color="#475569",
    )
    fig.savefig(OUT, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(OUT)


if __name__ == "__main__":
    main()

