"""
20_baseline_vs_noisefloor.py - TAI SAO MAY THUONG MAI DAT CAMERA GAN/BASELINE NHO VAN CHAY.

Cau hoi cua user: may diem danh (Hikvision v.v.) dat 2 cam RGB rat gan nhau,
sao baseline cua minh (17_epipolar) lai can B/Z lon (~0.5) moi ra LIVE?

Kiem chung bang chinh mo hinh vat ly cua 19_physical_camera_sweep:
  - Onset LIVE (B/Z lam H sup duoi nguong SPOOF) bi chi phoi boi NGUONG RANSAC tau (tau).
    17 chot cung tau = 2% IOD vi landmark THUA cua MediaPipe nhieu (~0.3-0.9% IOD + bias).
  - Neu ha duoc tau (khop DAY DAC sub-pixel nhu stereo thuong mai) -> onset B/Z tut ->
    baseline NHO du dung. Day la don bay that, KHONG phai "Z nho" don thuan.

Quet tau x B/Z, do inlierH, tim onset B/Z (inlierH cross 0.70 va 0.40),
roi quy doi ra BASELINE can thiet @ Z=500mm va @ Z=300mm.

Chay:
    py 20_baseline_vs_noisefloor.py --ref C:/Users/ADMIN/Desktop/1.jpg
"""
import argparse
import importlib.util
import pathlib

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263

W_IOD_MM = 63.0
D_RELIEF_MM = 25.0

INLIER_SPOOF = 0.70   # inlierH >= -> H fit -> SPOOF (nguong cua 17)
INLIER_STRONG = 0.40  # inlierH <  -> H fail han -> LIVE manh (nguong cua 17)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


phys = _load("phys", "19_physical_camera_sweep.py")


def inlier_H(ptsL, ptsR, tau_frac):
    """Fit homography voi nguong RANSAC = tau_frac * IOD, tra ve ti le inlier."""
    iod = np.linalg.norm(ptsR[RIGHT_EYE_OUTER] - ptsR[LEFT_EYE_OUTER])
    thr = tau_frac * iod
    H, mask = cv2.findHomography(ptsL, ptsR, cv2.RANSAC, thr)
    if H is None:
        return 1.0
    return float(mask.mean())


def onset_bz(cloud, f_px, Z_work, cx, cy, tau_frac, jitter, rng, bz_grid, cross):
    """Tim B/Z nho nhat de inlierH tut xuong DUOI 'cross' (H bat dau fail)."""
    for bz in bz_grid:
        B = bz * Z_work
        ptsL, ptsR = phys.project_pair(cloud, f_px, Z_work, B, cx, cy)
        if jitter > 0:
            ptsL = ptsL + rng.normal(0, jitter, ptsL.shape)
            ptsR = ptsR + rng.normal(0, jitter, ptsR.shape)
        cv2.setRNGSeed(0)
        if inlier_H(ptsL, ptsR, tau_frac) < cross:
            return bz
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="C:/Users/ADMIN/Desktop/1.jpg")
    ap.add_argument("--model", default="models/face_landmarker.task")
    ap.add_argument("--zwork", type=float, default=500.0)
    ap.add_argument("--focal", type=float, default=1500.0)
    args = ap.parse_args()

    lm = phys.make_landmarker(args.model)
    img = cv2.imread(args.ref)
    if img is None:
        raise SystemExit(f"Khong doc duoc {args.ref}")
    got = phys.detect_face_mm(lm, img)
    if got is None:
        raise SystemExit("Khong detect duoc mat.")
    cloud_mm, iod_px, depth_native, w = got
    cx, cy = w / 2.0, img.shape[0] / 2.0
    cloud = phys.build_face(cloud_mm, D_RELIEF_MM)

    rng = np.random.RandomState(0)
    bz_grid = np.round(np.arange(0.01, 1.201, 0.01), 3)

    # tau (nguong RANSAC, % IOD) va sàn nhieu jitter DIEN HINH tuong ung:
    #   sparse MediaPipe: jitter ~0.3px @ IOD 189px ~ 0.16%, + bias -> can tau ~2%
    #   dense sub-pixel stereo: sub-pixel ~0.1px @ IOD lon -> san nhieu ~0.02-0.05% -> tau ~0.5%
    scenarios = [
        ("Sparse landmark (17 hien tai)", 0.020, 0.30),
        ("Trung gian",                    0.010, 0.10),
        ("Dense disparity (sub-pixel)",   0.005, 0.05),
    ]

    print("=" * 92)
    print("ONSET LIVE theo NGUONG KHOP tau  (mo hinh vat ly, do sau mat that 25mm, f doc lap)")
    print(f"IOD anh goc {iod_px:.0f}px | Z_work {args.zwork:.0f}mm | onset = B/Z lam inlierH sup")
    print("=" * 92)
    print(f"{'Kich ban khop':>30} | {'tau':>5} {'jitter':>6} | "
          f"{'onset SPOOF->LIVE':>17} {'B@500':>6} {'B@300':>6} | {'strong LIVE':>11} {'B@500':>6}")
    print("-" * 92)

    for name, tau, jit in scenarios:
        bz_on = onset_bz(cloud, args.focal, args.zwork, cx, cy, tau, jit, rng, bz_grid, INLIER_SPOOF)
        bz_st = onset_bz(cloud, args.focal, args.zwork, cx, cy, tau, jit, rng, bz_grid, INLIER_STRONG)
        def bmm(bz, z):
            return f"{bz*z:.0f}mm" if bz is not None else "  -"
        on_s = f"{bz_on:.2f}" if bz_on is not None else " -"
        st_s = f"{bz_st:.2f}" if bz_st is not None else " -"
        print(f"{name:>30} | {tau*100:>4.1f}% {jit:>5.2f}px | "
              f"{on_s:>17} {bmm(bz_on,500):>6} {bmm(bz_on,300):>6} | "
              f"{st_s:>11} {bmm(bz_st,500):>6}")

    print("-" * 92)
    print("DOC BANG:")
    print("  * 'onset SPOOF->LIVE' = B/Z nho nhat de mat that thoat SPOOF (H bat dau fail).")
    print("  * B@500 / B@300 = baseline vat ly can thiet @ Z=500mm / 300mm cho onset do.")
    print("  * Ha tau (khop day dac sub-pixel) -> onset B/Z tut -> BASELINE NHO du dung.")
    print("    Do la vi sao may thuong mai dat cam gan nhau van chay: chung ha SAN NHIEU")
    print("    bang dense disparity, KHONG phai dung nguyen ly khac.")
    print("  * Gioi han: tau khong the < san nhieu khop. Sparse MediaPipe ket o tau~2%.")
    print("=" * 92)

    # Neu co dinh baseline 60mm (module thuong mai) -> can Z bao nhieu cho moi tau?
    print("\nNEU DUNG BASELINE 60mm (module stereo ban san): can Z <= ? de dat onset")
    for name, tau, jit in scenarios:
        bz_on = onset_bz(cloud, args.focal, args.zwork, cx, cy, tau, jit, rng, bz_grid, INLIER_SPOOF)
        if bz_on is None:
            print(f"  {name:>30}: khong dat onset trong dai quet.")
            continue
        z_need = 60.0 / bz_on
        feasible = "kha thi" if z_need >= 200 else "PHI THUC TE (<20cm sat mat)"
        print(f"  {name:>30}: onset B/Z={bz_on:.2f} -> Z <= {z_need:.0f}mm  ({feasible})")


if __name__ == "__main__":
    main()

