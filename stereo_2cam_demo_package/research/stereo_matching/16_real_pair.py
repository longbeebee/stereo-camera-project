"""
16_real_pair.py - Chay pipeline LIVENESS thật tren CAP ANH THAT (khong mo phong).

Day la lan dau chay day du tren du lieu that:
  1. MediaPipe (Tasks API) detect 478 landmark tren CA HAI anh.
  2. Ghep landmark tuong ung (cung chi so = cung diem giai phau).
  3. Fit MOT homography L->R (RANSAC), do sai so tai chieu = planarity residual.
  4. Chuan hoa theo inter-ocular distance.
  5. So residual thuc te voi SAN NHIEU do duoc o buoc 15 (~0.27px -> ~0.5% IOD).

Y NGHIA:
  - Homography khu het khac biet POSE toan cuc (xoay/dich/scale) giua 2 anh.
  - Phan CON LAI (residual) = cau truc 3D that cua mat (mui nho, ma lom...).
  - Neu residual >> san nhieu -> co khoi 3D -> tin hieu liveness THAT.

GIOI HAN THANH THAT (ghi ro):
  - 2 anh nay co ve la 2 lan chup roi (phone), KHONG phai 2 cam dong bo.
    => Giua 2 lan chup mat co the nhuc nhich / doi bieu cam -> them residual
       KHONG phai do parallax. Nen residual do duoc la CAN TREN, thuc te (rig
       dong bo) co the thap hon. Van la con so THAT dau tien, dang giá.

Chay:
    py 16_real_pair.py --left C:/Users/ADMIN/Desktop/1.jpg --right C:/Users/ADMIN/Desktop/2.jpg
"""
import argparse
import importlib.util
import pathlib

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


liveness = _load("liveness_planar", "03_liveness_planar.py")


def make_landmarker(model_path):
    base = mp_python.BaseOptions(model_asset_path=model_path)
    opts = mp_vision.FaceLandmarkerOptions(base_options=base, num_faces=1)
    return mp_vision.FaceLandmarker.create_from_options(opts)


def detect_px(landmarker, img_bgr):
    h, w = img_bgr.shape[:2]
    mpimg = mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    res = landmarker.detect(mpimg)
    if not res.face_landmarks:
        return None
    lms = res.face_landmarks[0]
    return np.array([(p.x * w, p.y * h) for p in lms], dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(description="Liveness tren cap anh that")
    ap.add_argument("--left", default="C:/Users/ADMIN/Desktop/1.jpg")
    ap.add_argument("--right", default="C:/Users/ADMIN/Desktop/2.jpg")
    ap.add_argument("--model", default="models/face_landmarker.task")
    ap.add_argument("--noise-floor", type=float, default=0.5,
                    help="san nhieu do duoc o buoc 15 (%% IOD), mac dinh 0.5%%")
    ap.add_argument("--out", default="figs")
    args = ap.parse_args()

    imgL = cv2.imread(args.left)
    imgR = cv2.imread(args.right)
    if imgL is None or imgR is None:
        raise SystemExit("Khong doc duoc mot trong hai anh.")

    lm = make_landmarker(args.model)
    ptsL = detect_px(lm, imgL)
    ptsR = detect_px(lm, imgR)
    if ptsL is None or ptsR is None:
        raise SystemExit(f"Khong phat hien mat: L={'OK' if ptsL is not None else 'FAIL'} "
                         f"R={'OK' if ptsR is not None else 'FAIL'}")

    print("=== LIVENESS TREN CAP ANH THAT ===")
    print(f"Trai : {args.left}  ({imgL.shape[1]}x{imgL.shape[0]}) - {len(ptsL)} landmark")
    print(f"Phai : {args.right} ({imgR.shape[1]}x{imgR.shape[0]}) - {len(ptsR)} landmark\n")

    # Fit homography + residual (dung ham THAT tu 03)
    r = liveness.planarity_residual(ptsL, ptsR)
    if r is None:
        raise SystemExit("Khong fit duoc homography.")

    iod = r["iod_px"]
    mean_norm = r["mean_norm"]
    p95_norm = r["p95_norm"]
    inlier = r["inlier_ratio"]

    # Residual tung diem de ve heatmap
    H, mask = cv2.findHomography(ptsL, ptsR, cv2.RANSAC, 3.0)
    proj = cv2.perspectiveTransform(ptsL.reshape(-1, 1, 2), H).reshape(-1, 2)
    err_px = np.linalg.norm(proj - ptsR, axis=1)
    err_norm = err_px / iod

    print(f"Inter-ocular (phai)      : {iod:.1f} px")
    print(f"Ti le inlier homography  : {inlier:.2f}")
    print(f"Residual chuan hoa TB    : {mean_norm*100:.2f}% IOD  ({r['mean_px']:.2f} px)")
    print(f"Residual chuan hoa p95   : {p95_norm*100:.2f}% IOD")
    print(f"San nhieu (buoc 15)      : {args.noise_floor:.2f}% IOD")

    separation = mean_norm * 100 / max(args.noise_floor, 1e-6)
    print(f"\n  Ti le residual/san nhieu : {separation:.1f}x")

    # CONG CHAN 1: inlier qua thap -> homography KHONG fit -> separation vo nghia.
    # Mat gan phang + goc lech nho thi inlier phai cao (~1.0). Inlier thap nghia la
    # 2 anh lech pose/bieu cam qua xa hoac khong dong bo: residual la RAC, khong phai
    # tin hieu 3D. Khong duoc tin separation trong truong hop nay.
    INLIER_MIN = 0.60
    if inlier < INLIER_MIN:
        verdict = (f"KHONG KET LUAN: inlier={inlier:.2f} < {INLIER_MIN:.2f} -> RANSAC khong fit "
                   f"noi mot homography. Residual {mean_norm*100:.1f}% la sai lech POSE/bieu cam "
                   f"(goc lech qua lon hoac 2 anh khong dong bo), KHONG phai khoi 3D. Bo qua "
                   f"separation {separation:.1f}x. Can cap anh cung mat, lech goc NHO (~5-15do), "
                   f"dong bo (rig 2 cam hoac chup lien tiep giu yen mat).")
    # CONG CHAN 2: residual qua lon (>~5% IOD) cung la dau hieu pose lech, khong phai relief mat.
    elif mean_norm * 100 > 5.0:
        verdict = (f"NGHI NGO: residual {mean_norm*100:.1f}% IOD qua lon so voi relief mat that "
                   f"(~1-3%). Nhieu kha nang do goc lech pose lon, khong phai khoi 3D sach. "
                   f"Can lech goc nho hon.")
    elif separation >= 4:
        verdict = ("MANH: residual mat that cao gap nhieu lan san nhieu -> co khoi 3D ro rang. "
                   "Anh phang (residual ~ san nhieu) se bi phan biet de dang.")
    elif separation >= 2:
        verdict = ("KHA: residual noi tren san nhieu ~2-4x. Phan biet duoc nhung bien mong, "
                   "can nguong tinh chinh ky.")
    else:
        verdict = ("YEU: residual gan san nhieu. Kho phan biet that/phang o cau hinh nay "
                   "(co the do 2 anh khong dong bo / goc lech qua nho).")
    print(f"\n=> VERDICT: {verdict}")

    # ---------- BAO CAO ANH ----------
    out_dir = pathlib.Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(15, 9))

    def rgb(img):
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # A: anh trai + landmark
    axA = fig.add_subplot(2, 3, 1)
    axA.imshow(rgb(imgL)); axA.scatter(ptsL[:, 0], ptsL[:, 1], s=3, c="lime")
    axA.set_title("A) Anh TRAI + 478 landmark"); axA.axis("off")

    # B: anh phai + landmark
    axB = fig.add_subplot(2, 3, 2)
    axB.imshow(rgb(imgR)); axB.scatter(ptsR[:, 0], ptsR[:, 1], s=3, c="red")
    axB.set_title("B) Anh PHAI + 478 landmark"); axB.axis("off")

    # C: heatmap residual tren anh phai
    axC = fig.add_subplot(2, 3, 3)
    axC.imshow(cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY), cmap="gray")
    sc = axC.scatter(ptsR[:, 0], ptsR[:, 1], c=err_norm * 100, cmap="hot", s=14)
    fig.colorbar(sc, ax=axC, label="residual (% IOD)")
    axC.set_title("C) Sau khi ep 1 homography:\nsang = khong khop = khoi 3D"); axC.axis("off")

    # D: histogram residual
    axD = fig.add_subplot(2, 3, 4)
    axD.hist(err_norm * 100, bins=30, color="tab:purple", alpha=0.8)
    axD.axvline(mean_norm * 100, color="r", ls="--", label=f"TB {mean_norm*100:.2f}%")
    axD.axvline(args.noise_floor, color="g", ls=":", label=f"san nhieu {args.noise_floor:.1f}%")
    axD.set_xlabel("residual (% IOD)"); axD.set_ylabel("so landmark")
    axD.set_title("D) Phan bo residual vs san nhieu"); axD.legend()

    # E: so sanh cot
    axE = fig.add_subplot(2, 3, 5)
    bars = axE.bar(["San nhieu\n(anh phang)", "Mat THAT\n(do duoc)"],
                   [args.noise_floor, mean_norm * 100],
                   color=["#bbbbbb", "#d62728"])
    for rect, val in zip(bars, [args.noise_floor, mean_norm * 100]):
        axE.text(rect.get_x() + rect.get_width()/2, val + 0.05,
                 f"{val:.2f}%", ha="center", fontweight="bold")
    axE.set_ylabel("residual (% IOD)")
    axE.set_title(f"E) Tach biet = {separation:.1f}x")

    # F: verdict text
    axF = fig.add_subplot(2, 3, 6); axF.axis("off")
    lines = [
        "KET QUA DO THAT (cap anh that)",
        "",
        f"  Landmark khop   : {len(ptsL)} cap",
        f"  IOD             : {iod:.0f} px",
        f"  Inlier RANSAC   : {inlier*100:.0f}%",
        "",
        f"  Residual mat that: {mean_norm*100:.2f}% IOD",
        f"  San nhieu        : {args.noise_floor:.2f}% IOD",
        f"  => Tach biet     : {separation:.1f}x",
        "",
        "GHI CHU THANH THAT:",
        "  2 anh nay la 2 lan chup phone,",
        "  KHONG dong bo. Mat co the nhuc",
        "  nhich giua 2 lan -> residual la",
        "  CAN TREN. Rig dong bo se cho so",
        "  sach hon (co the thap hon chut).",
    ]
    axF.text(0.02, 0.98, "\n".join(lines), va="top", ha="left",
             fontsize=10, family="monospace", transform=axF.transAxes)

    fig.suptitle("LIVENESS DO PHANG - CHAY THAT TREN CAP ANH CUA BAN",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p = out_dir / "real_pair_report.png"
    fig.savefig(p, dpi=120); plt.close(fig)
    print(f"\nDa luu bao cao: {p}")


if __name__ == "__main__":
    main()

