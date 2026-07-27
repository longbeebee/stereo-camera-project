# -*- coding: utf-8 -*-
"""
12_visualize_rig.py - MO HINH TRUC QUAN CHI TIET cho rig stereo (de tuong tuong).

Ve 5 panel:
  A) NHIN TU TREN (lon, chi tiet): 2 cam co bieu tuong, FOV, truc quang, diem hoi tu,
     baseline B, khoang cach Z, goc toe-in, mat that (mui nho) vs anh phang,
     2 tia ngam toi dinh mui -> goc parallax, cong thuc B/Z.
  B) MAT CAT DO SAU: profile z(x) cua mat that (relief mui/ma tinh bang mm).
  C) 2 CAM THAY GI: landmark chieu xuong 2 view + vector do lech (parallax).
  D) TIN HIEU KHOI 3D: sai so sau khi ep 1 homography (vung mui sang = co do sau).
  E) QUY TAC B/Z: cua so baseline theo khoang cach + vi tri cau hinh hien tai.

Font Arial de hien tieng Viet co dau.

Chay:
    py 12_visualize_rig.py
    py 12_visualize_rig.py --baseline 160 --z 450 --toe 8 --nose 28 --out figs
"""
import argparse
import importlib.util
import math
import pathlib

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, Polygon, Rectangle, Circle
from matplotlib.transforms import Affine2D

plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rig = _load("rig_sweep", "11_rig_sweep.py")

# Tieu cu + khung anh (giong 11): FOV nua-goc = atan(320/700) ~ 24.6 do
FOCAL_PX = 700.0
IMG_W = 640.0
HALF_FOV = math.degrees(math.atan((IMG_W / 2) / FOCAL_PX))


def draw_camera_icon(ax, x, y, angle_deg, color, scale=1.0):
    """Ve bieu tuong camera (than + ong kinh) tai (x,y), xoay angle_deg (0 = nhin len +Z)."""
    w, h = 26 * scale, 18 * scale
    body = Rectangle((-w / 2, -h / 2), w, h, facecolor=color, edgecolor="black", lw=1.4, zorder=6)
    lens = Rectangle((-6 * scale, h / 2), 12 * scale, 7 * scale, facecolor="#263238",
                     edgecolor="black", lw=1.2, zorder=6)
    tr = Affine2D().rotate_deg(angle_deg).translate(x, y) + ax.transData
    body.set_transform(tr)
    lens.set_transform(tr)
    ax.add_patch(body)
    ax.add_patch(lens)


def top_down(ax, B, Z, TOE, NOSE):
    """Panel A: so do nhin tu tren chi tiet."""
    xL, xR = -B / 2, B / 2

    # --- FOV cones (chum nhin) cho tung cam, xoay theo toe-in ---
    reach = Z * 1.28
    for xoff, sign, col in [(xL, +1.0, "#1565c0"), (xR, -1.0, "#2e7d32")]:
        axis_ang = math.radians(sign * TOE)          # huong truc quang (0 = +Z)
        for edge in (-1, +1):
            a = axis_ang + edge * math.radians(HALF_FOV)
            ax.plot([xoff, xoff + math.sin(a) * reach],
                    [0, math.cos(a) * reach], color=col, lw=0.8, alpha=0.35, zorder=1)
        # to mau chum nhin
        a1 = axis_ang - math.radians(HALF_FOV)
        a2 = axis_ang + math.radians(HALF_FOV)
        cone = Polygon([[xoff, 0],
                        [xoff + math.sin(a1) * reach, math.cos(a1) * reach],
                        [xoff + math.sin(a2) * reach, math.cos(a2) * reach]],
                       closed=True, facecolor=col, alpha=0.06, edgecolor="none", zorder=0)
        ax.add_patch(cone)
        # truc quang (dashed) toi diem hoi tu
        ax.plot([xoff, xoff + math.sin(axis_ang) * reach],
                [0, math.cos(axis_ang) * reach], color=col, ls=(0, (6, 4)), lw=1.3, alpha=0.9, zorder=2)

    # --- diem hoi tu (verge) khi toe-in > 0 ---
    if TOE > 1e-6:
        z_verge = (B / 2) / math.tan(math.radians(TOE))
        ax.plot([0], [z_verge], marker="*", ms=15, color="#6a1b9a", zorder=7)
        ax.annotate(f"điểm hội tụ\n(verge)  Z≈{z_verge:.0f}mm", (0, z_verge),
                    xytext=(-B * 0.95, z_verge + 30), fontsize=8.5, color="#6a1b9a",
                    ha="center", arrowprops=dict(arrowstyle="->", color="#6a1b9a", lw=1))

    # --- 2 camera ---
    draw_camera_icon(ax, xL, 0, +TOE, "#1565c0")
    draw_camera_icon(ax, xR, 0, -TOE, "#2e7d32")
    ax.text(xL, -30, "CAM TRÁI", ha="center", fontsize=9.5, fontweight="bold", color="#1565c0")
    ax.text(xR, -30, "CAM PHẢI", ha="center", fontsize=9.5, fontweight="bold", color="#2e7d32")

    # --- goc toe-in (cung) tai moi cam ---
    if TOE > 1e-6:
        ax.add_patch(Arc((xL, 0), 46, 46, angle=90, theta1=-TOE, theta2=0,
                         color="#1565c0", lw=1.4))
        ax.text(xL + 30, 22, f"{TOE:.0f}°", fontsize=8.5, color="#1565c0")

    # --- mat that (profile cong, mui nho ve cam) vs anh phang ---
    xs = np.linspace(-58, 58, 80)
    prof = -NOSE * np.exp(-(xs / 35.0) ** 2)          # am = gan cam hon (Z nho hon)
    ax.plot(xs, Z + prof, color="#e65100", lw=3, label="Mặt THẬT (mũi nhô ra)", zorder=5)
    ax.plot(xs, [Z] * len(xs), color="#c62828", lw=2, ls="--", label="Ảnh PHẲNG (spoof)", zorder=4)
    # to mui
    ax.fill_between(xs, Z + prof, Z, where=(prof < 0), color="#ffcc80", alpha=0.5, zorder=3)
    ax.annotate(f"mũi gần cam hơn ~{NOSE:.0f}mm\n(chính là độ sâu 3D)",
                (0, Z - NOSE), xytext=(24, Z - NOSE - 78),
                arrowprops=dict(arrowstyle="->", color="#e65100", lw=1.3),
                fontsize=9, color="#bf360c")

    # --- 2 tia ngam toi dinh mui -> minh hoa parallax ---
    nose_tip = (0.0, Z - NOSE)
    for cam_x, col in [(xL, "#1565c0"), (xR, "#2e7d32")]:
        ax.plot([cam_x, nose_tip[0]], [0, nose_tip[1]], color=col, lw=1.1, alpha=0.55, zorder=2)
    # goc parallax = goc giua 2 tia ngam tu 2 cam toi mui
    aL = math.atan2(nose_tip[0] - xL, nose_tip[1])
    aR = math.atan2(nose_tip[0] - xR, nose_tip[1])
    par_deg = abs(math.degrees(aL - aR))
    ax.annotate(f"góc parallax ≈ {par_deg:.1f}°\n(2 cam nhìn mũi lệch nhau)",
                nose_tip, xytext=(-B * 0.55, Z * 0.52), fontsize=8.5, color="#4a148c",
                ha="center", arrowprops=dict(arrowstyle="->", color="#4a148c", lw=1))

    # --- kich thuoc baseline B ---
    y_b = -52
    ax.annotate("", xy=(xR, y_b), xytext=(xL, y_b),
                arrowprops=dict(arrowstyle="<->", color="#c2185b", lw=2))
    ax.plot([xL, xL], [0, y_b], color="#c2185b", ls=":", lw=0.8)
    ax.plot([xR, xR], [0, y_b], color="#c2185b", ls=":", lw=0.8)
    ax.text(0, y_b - 15, f"baseline  B = {B:.0f} mm", ha="center", fontsize=10,
            fontweight="bold", color="#c2185b")

    # --- kich thuoc Z ---
    x_z = xR + 46
    ax.annotate("", xy=(x_z, Z), xytext=(x_z, 0),
                arrowprops=dict(arrowstyle="<->", color="#00695c", lw=2))
    ax.plot([xR, x_z], [0, 0], color="#00695c", ls=":", lw=0.8)
    ax.plot([0, x_z], [Z, Z], color="#00695c", ls=":", lw=0.8)
    ax.text(x_z + 10, Z / 2, f"khoảng cách  Z = {Z:.0f} mm", fontsize=10, fontweight="bold",
            color="#00695c", rotation=90, va="center")

    # --- hop cong thuc B/Z (onset da kiem chung bang classify()) ---
    bz = B / Z
    if bz >= 0.45:
        verdict = "LIVE (sparse landmark)"
        box_col = "#c8e6c9"
    elif bz >= 0.12:
        verdict = "chỉ LIVE nếu khớp DENSE\n(sparse: false-reject SPOOF)"
        box_col = "#bbdefb"
    else:
        verdict = "quá nhỏ: SPOOF cả 2 cách khớp"
        box_col = "#ffcdd2"
    ax.text(-B * 1.02, Z * 1.14,
            f"B / Z = {B:.0f}/{Z:.0f} = {bz:.2f}\n{verdict}",
            fontsize=10.5, fontweight="bold", ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=box_col, edgecolor="#f9a825", lw=1.8))

    ax.set_xlim(-B * 1.05, x_z + 90)
    ax.set_ylim(-78, Z * 1.22)
    ax.set_xlabel("Ngang X (mm)")
    ax.set_ylabel("Khoảng cách Z (mm)  — camera ở Z=0, nhìn lên")
    ax.set_title(f"A) NHÌN TỪ TRÊN XUỐNG:  2 cam, toe-in {TOE:.0f}°, FOV {2*HALF_FOV:.0f}°",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25)


def side_profile(ax, NOSE):
    """Panel B: mat cat do sau z(x) cua mat that (relief tinh bang mm)."""
    xs = np.linspace(-55, 55, 120)
    prof = NOSE * np.exp(-(xs / 35.0) ** 2)     # duong: mui cao nhat
    ax.plot(xs, prof, color="#e65100", lw=2.5)
    ax.fill_between(xs, prof, 0, color="#ffcc80", alpha=0.5)
    ax.axhline(0, color="#c62828", ls="--", lw=1.5, label="Mặt phẳng (spoof: relief = 0)")
    ax.annotate(f"đỉnh mũi\n{NOSE:.0f}mm", (0, NOSE), xytext=(20, NOSE * 0.72),
                arrowprops=dict(arrowstyle="->", color="#bf360c"), fontsize=9, color="#bf360c")
    ax.annotate("gò má\n(relief nhỏ)", (-38, prof[np.argmin(np.abs(xs + 38))]),
                xytext=(-52, NOSE * 0.55), fontsize=8, color="#8d6e00",
                arrowprops=dict(arrowstyle="->", color="#8d6e00"))
    ax.set_xlabel("Ngang X trên mặt (mm)")
    ax.set_ylabel("Độ nhô về phía cam (mm)")
    ax.set_title("B) MẶT CẮT ĐỘ SÂU: cấu trúc 3D thật", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)


def cameras_see(ax, face_world, cams):
    """Panel C: 2 view + vector do lech (parallax) cho mot so diem."""
    pL = rig.project(face_world, *cams[0])
    pR = rig.project(face_world, *cams[1])
    ax.scatter(pL[:, 0], pL[:, 1], s=14, c="#1565c0", label="Cam TRÁI thấy", zorder=3)
    ax.scatter(pR[:, 0], pR[:, 1], s=14, c="#2e7d32", marker="x", label="Cam PHẢI thấy", zorder=3)
    # vector do lech cho ~14 diem (thua bot cho de nhin)
    idx = np.linspace(0, len(pL) - 1, 14).astype(int)
    for i in idx:
        ax.annotate("", xy=(pR[i, 0], pR[i, 1]), xytext=(pL[i, 0], pL[i, 1]),
                    arrowprops=dict(arrowstyle="->", color="#9e9e9e", lw=0.8, alpha=0.8))
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("pixel X"); ax.set_ylabel("pixel Y")
    ax.set_title("C) 2 CAM THẤY GÌ: mũi tên = độ lệch (parallax)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)


def h_residual(ax, fig, face_world, cams):
    """Panel D: sai so sau khi ep 1 homography (vung mui sang = khoi 3D)."""
    pL = rig.project(face_world, *cams[0])
    pR = rig.project(face_world, *cams[1])
    H, _ = cv2.findHomography(pL, pR, cv2.RANSAC, 3.0)
    proj = cv2.perspectiveTransform(pL.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(proj - pR, axis=1)
    sc = ax.scatter(pR[:, 0], pR[:, 1], c=err, cmap="hot", s=48, zorder=3)
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="datalim")
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("sai số sau homography (px)", fontsize=8)
    ax.set_xlabel("pixel X"); ax.set_ylabel("pixel Y")
    ax.set_title("D) TÍN HIỆU 3D: vùng MŨI sáng = không khớp mặt phẳng",
                 fontsize=11, fontweight="bold")


def bz_rule(ax, B, Z):
    """Panel E: onset LIVE (da kiem chung bang classify()) theo khop sparse vs dense.

    SUA (session doi chieu may thuong mai): vung '0.3-0.5' cu la separation heuristic
    tu 11_rig_sweep (tautology ao - xem memory). Onset THAT do bang 17.classify():
      - sparse landmark (tau=2% IOD): onset B/Z ~ 0.45  -> can B >= 0.45*Z
      - dense disparity sub-pixel (tau=0.5%): onset B/Z ~ 0.12 -> baseline nho du dung
    Duoi onset: mat THAT bi false-reject SPOOF."""
    Zs = np.linspace(250, 800, 100)
    BZ_SPARSE, BZ_DENSE = 0.45, 0.12
    # vung LIVE cua sparse (tren duong onset sparse)
    ax.fill_between(Zs, BZ_SPARSE * Zs, 0.8 * Zs, color="#c8e6c9", alpha=0.5,
                    label="Sparse LIVE (B/Z ≥ 0.45)")
    # vung dense mo rong xuong baseline nho
    ax.fill_between(Zs, BZ_DENSE * Zs, BZ_SPARSE * Zs, color="#bbdefb", alpha=0.4,
                    label="Chỉ DENSE mới LIVE (0.12–0.45)")
    ax.plot(Zs, BZ_SPARSE * Zs, color="#2e7d32", lw=2, label="Onset sparse (τ=2%)")
    ax.plot(Zs, BZ_DENSE * Zs, color="#1565c0", lw=2, ls="--", label="Onset dense (τ=0.5%)")
    # vach module thuong mai 60mm
    ax.axhline(60, color="#6a1b9a", lw=1.3, ls=":", label="Module 60mm (bán sẵn)")

    bz = B / Z
    in_live = bz >= BZ_SPARSE
    col = "#2e7d32" if in_live else "#c62828"
    ax.scatter([Z], [B], s=130, color=col, zorder=6, marker="D",
               label=f"Cấu hình hiện tại (B={B:.0f}, Z={Z:.0f})")
    verdict = "LIVE (sparse)" if in_live else "DƯỚI onset → false-reject SPOOF!"
    ax.annotate(f"B/Z={bz:.2f}\n{verdict}", (Z, B), xytext=(Z - 210, B + 70),
                fontsize=8.5, color=col, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=col, lw=1.2))
    ax.set_xlabel("Khoảng cách Z (mm)"); ax.set_ylabel("Baseline B (mm)")
    ax.set_title("E) ONSET LIVE (đã kiểm chứng): sparse vs dense", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_ylim(0, 400)
    ax.grid(alpha=0.25)


def main():
    ap = argparse.ArgumentParser(description="Ve mo hinh truc quan CHI TIET rig stereo")
    ap.add_argument("--baseline", type=float, default=160.0)
    ap.add_argument("--z", type=float, default=450.0)
    ap.add_argument("--toe", type=float, default=8.0)
    ap.add_argument("--nose", type=float, default=28.0)
    ap.add_argument("--out", default="figs")
    args = ap.parse_args()

    B, Z, TOE, NOSE = args.baseline, args.z, args.toe, args.nose

    face_pts, _ = rig.face_surface(NOSE)
    face_world = face_pts + np.array([0, 0, Z])
    cams = rig.build_rig(2, B, TOE)

    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.5, 1], hspace=0.32, wspace=0.30)

    ax_top = fig.add_subplot(gs[0, :])
    top_down(ax_top, B, Z, TOE, NOSE)

    side_profile(fig.add_subplot(gs[1, 0]), NOSE)
    cameras_see(fig.add_subplot(gs[1, 1]), face_world, cams)
    ax_e = fig.add_subplot(gs[1, 2])
    bz_rule(ax_e, B, Z)

    fig.suptitle(
        f"MÔ HÌNH RIG STEREO CHI TIẾT   (N=2, B={B:.0f}mm, Z={Z:.0f}mm, "
        f"toe-in={TOE:.0f}°, độ sâu mũi {NOSE:.0f}mm,  B/Z={B/Z:.2f})",
        fontsize=14, fontweight="bold")

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "rig_visual.png"
    fig.savefig(p, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    bz = B / Z
    onset = "LIVE(sparse)" if bz >= 0.45 else ("chi DENSE" if bz >= 0.12 else "SPOOF ca 2")
    print(f"Da luu: {p}")
    print(f"  B/Z = {bz:.2f}  -> onset: {onset}  (sparse tau=2% onset 0.45; dense tau=0.5% onset 0.12)")


if __name__ == "__main__":
    main()

