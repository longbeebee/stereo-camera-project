"""
14_viz_distance_angle.py - Ban do NHIET: separation & visibility theo (khoang cach x goc cam).

Muc dich: nhin MOT LAN thay het method manh/yeu o dau trong khong gian
(khoang cach Z) x (goc toe-in). Dung DE CHON vung van hanh truoc khi dong rig.

Ve 3 panel:
  A) Heatmap SEPARATION over (goc x Z): o cang sang = tach biet cang tot.
     O nao camera khong thay du mat (visibility thap) -> to XAM (khong dung duoc).
  B) Heatmap VISIBILITY over (goc x Z): thay ro "vung chet" khi goc lon.
  C) Duong SEPARATION vs khoang cach (o goc tot) - minh hoa luat 1/Z^2.

Co dinh: N=2, baseline 120mm, nhieu landmark 1px (thuc te MediaPipe).

Chay:
    py 14_viz_distance_angle.py
    py 14_viz_distance_angle.py --baseline 120 --noise-px 1.0 --out figs
"""
import argparse
import importlib.util
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rig = _load("rig_sweep", "11_rig_sweep.py")


def main():
    ap = argparse.ArgumentParser(description="Ban do nhiet separation/visibility theo khoang cach x goc")
    ap.add_argument("--zs", type=float, nargs="+",
                    default=[300, 350, 400, 450, 500, 600, 700], help="cac khoang cach Z (mm)")
    ap.add_argument("--angles", type=float, nargs="+",
                    default=[0, 5, 10, 15, 20, 25], help="cac goc toe-in (do)")
    ap.add_argument("--baseline", type=float, default=120.0)
    ap.add_argument("--noise-px", type=float, default=1.0)
    ap.add_argument("--nose", type=float, default=28.0)
    ap.add_argument("--trials", type=int, default=24)
    ap.add_argument("--grazing-deg", type=float, default=70.0)
    ap.add_argument("--vis-thresh", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="figs")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    Zs, angles = args.zs, args.angles
    sep = np.full((len(angles), len(Zs)), np.nan)
    vis = np.full((len(angles), len(Zs)), np.nan)

    print("=== BAN DO SEPARATION / VISIBILITY theo (goc x khoang cach) ===")
    print(f"N=2, baseline {args.baseline:.0f}mm, nhieu {args.noise_px}px, mui {args.nose:.0f}mm\n")

    for i, a in enumerate(angles):
        for j, Z in enumerate(Zs):
            r = rig.eval_config(2, args.baseline, a, Z, args.noise_px, args.trials,
                                args.grazing_deg, args.nose, rng,
                                min_pair_vis=max(0.5, args.vis_thresh - 0.05))
            sep[i, j] = r["sep"]
            vis[i, j] = r["min_vis"]

    # Bang text
    header = "goc\\Z  " + "".join(f"{int(z):>7}" for z in Zs)
    print(header)
    for i, a in enumerate(angles):
        row = f"{int(a):>4}   "
        for j in range(len(Zs)):
            ok = vis[i, j] >= args.vis_thresh
            row += f"{sep[i,j]:>6.1f}{'*' if ok else ' '}"
        print(row)
    print("(* = visibility >= nguong, dung duoc; khong sao = camera mat mat)")

    # Separation chi tinh o cac o dung duoc
    sep_usable = np.where(vis >= args.vis_thresh, sep, np.nan)

    # ---------------- ve ----------------
    fig = plt.figure(figsize=(15, 5))

    # A) heatmap separation
    axA = fig.add_subplot(1, 3, 1)
    cmapA = plt.cm.viridis.copy(); cmapA.set_bad("lightgray")
    imA = axA.imshow(sep_usable, cmap=cmapA, aspect="auto", origin="lower")
    axA.set_xticks(range(len(Zs))); axA.set_xticklabels([int(z) for z in Zs])
    axA.set_yticks(range(len(angles))); axA.set_yticklabels([int(a) for a in angles])
    axA.set_xlabel("Khoang cach Z (mm)"); axA.set_ylabel("Goc toe-in (do)")
    axA.set_title("A) SEPARATION (that/phang)\nxam = camera mat mat")
    for i in range(len(angles)):
        for j in range(len(Zs)):
            ok = vis[i, j] >= args.vis_thresh
            txt = f"{sep[i,j]:.1f}" if ok else "X"
            axA.text(j, i, txt, ha="center", va="center",
                     color="white" if ok else "dimgray", fontsize=9, fontweight="bold")
    fig.colorbar(imA, ax=axA, label="separation")

    # B) heatmap visibility
    axB = fig.add_subplot(1, 3, 2)
    imB = axB.imshow(vis, cmap="RdYlGn", aspect="auto", origin="lower", vmin=0, vmax=1)
    axB.set_xticks(range(len(Zs))); axB.set_xticklabels([int(z) for z in Zs])
    axB.set_yticks(range(len(angles))); axB.set_yticklabels([int(a) for a in angles])
    axB.set_xlabel("Khoang cach Z (mm)"); axB.set_ylabel("Goc toe-in (do)")
    axB.set_title(f"B) VISIBILITY (mat thay bao nhieu)\nxanh = tot, do = mat mat")
    for i in range(len(angles)):
        for j in range(len(Zs)):
            axB.text(j, i, f"{vis[i,j]:.2f}", ha="center", va="center",
                     color="black", fontsize=8)
    fig.colorbar(imB, ax=axB, label="ti le mat nhin thay")

    # C) separation vs Z tai goc tot nhat (0 do)
    axC = fig.add_subplot(1, 3, 3)
    row0 = sep_usable[0, :]  # goc = angles[0]
    axC.plot(Zs, row0, marker="o", color="tab:blue", label=f"do (toe {int(angles[0])}°)")
    # duong tham chieu 1/Z^2 (chuan hoa qua diem dau)
    finite = ~np.isnan(row0)
    if finite.any():
        z0 = np.array(Zs)[finite][0]; s0 = row0[finite][0]
        ref = s0 * (z0 ** 2) / (np.array(Zs) ** 2)
        axC.plot(Zs, ref, ls="--", color="gray", label="tham chieu ~1/Z²")
    axC.axhline(1.0, color="k", alpha=.3, label="1x (khong phan biet)")
    axC.set_xlabel("Khoang cach Z (mm)"); axC.set_ylabel("Separation")
    axC.set_title("C) Cang GAN cang manh (luat 1/Z²)")
    axC.legend(); axC.grid(True, alpha=.3)

    out_dir = pathlib.Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "distance_angle_map.png"
    fig.suptitle(f"BAN DO METHOD theo KHOANG CACH x GOC CAM  (N=2, baseline {args.baseline:.0f}mm, nhieu {args.noise_px}px)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(p, dpi=120); plt.close(fig)

    # tim o tot nhat trong vung dung duoc
    if np.isfinite(sep_usable).any():
        bi, bj = np.unravel_index(np.nanargmax(sep_usable), sep_usable.shape)
        print(f"\nManh nhat trong vung dung duoc: goc {int(angles[bi])}°, Z {int(Zs[bj])}mm "
              f"-> separation {sep_usable[bi,bj]:.1f}x")
    print(f"Da luu: {p}")


if __name__ == "__main__":
    main()

