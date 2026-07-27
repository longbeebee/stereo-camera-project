"""
18_operating_region.py - Do VUNG HOAT DONG cua discriminator H-vs-F (17).

MUC DICH:
  Discriminator 17 KHONG hoat dong o moi cau hinh. No co VUNG HOAT DONG 2 truc:
    - Truc DO SAU (fake phai co bao nhieu relief 3D moi lot thanh LIVE?)
    - Truc BASELINE (camera phai dich bao nhieu moi phan biet duoc mat that?)
  Script nay quet ca 2 truc de ve ranh gioi, tra loi 2 cau:
    1. Fake can >~? % do sau mat that moi vuot thanh LIVE (nguong chong spoof).
    2. Camera can dich >~? do moi tranh false-reject mat that (dieu kien chup).

PHUONG PHAP (THANH THAT: TONG HOP, khong phai lan chup thu 2 that):
  Lay landmark 2D + z-estimate cua MediaPipe tren 1 anh that -> coi la mo hinh mat.
  Chieu qua mo hinh pinhole 2 camera (L goc 0, R xoay yaw + dich tx) -> tao "cap anh".
  Scale z de mo phong fake nong/sau. Day la MO HINH mat, KHONG phai anh chup that,
  nen ket qua la huong dan BAC DO LON, chua phai nguong hieu chinh. Chi nhanh LIVE
  (do tren cap anh that 1.jpg/2.jpg) moi la so do that.

  Xem: stereo-liveness-epipolar-breakthrough (memory) de biet vai tro H vs F.

Chay:
    py 18_operating_region.py --ref C:/Users/ADMIN/Desktop/1.jpg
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


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


epi = _load("epi", "17_epipolar_liveness.py")


def make_landmarker(model_path):
    base = mp_python.BaseOptions(model_asset_path=model_path)
    opts = mp_vision.FaceLandmarkerOptions(base_options=base, num_faces=1)
    return mp_vision.FaceLandmarker.create_from_options(opts)


def detect_xyz(landmarker, img_bgr):
    """Tra ve (xy px, z px, iod). z chuan hoa theo chieu rong anh (nhu MediaPipe)."""
    h, w = img_bgr.shape[:2]
    mpimg = mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    res = landmarker.detect(mpimg)
    if not res.face_landmarks:
        return None
    lms = res.face_landmarks[0]
    xy = np.array([(p.x * w, p.y * h) for p in lms], dtype=np.float64)
    z = np.array([p.z * w for p in lms], dtype=np.float64)
    z = z - z.mean()
    iod = np.linalg.norm(xy[RIGHT_EYE_OUTER] - xy[LEFT_EYE_OUTER])
    return xy, z, iod


def make_projector(xy, w):
    """Tra ve ham project(Z, yaw_deg, tx, Zc) -> (ptsL, ptsR) qua 2 camera pinhole."""
    cx, cy = xy[:, 0].mean(), xy[:, 1].mean()
    X = xy[:, 0] - cx
    Y = xy[:, 1] - cy
    f = 1.2 * w

    def project(Z, yaw_deg, tx, Zc):
        P = np.stack([X, Y, Zc + Z], axis=1)

        def cam(yaw, t):
            a = np.radians(yaw)
            R = np.array([[np.cos(a), 0, np.sin(a)],
                          [0, 1, 0],
                          [-np.sin(a), 0, np.cos(a)]])
            Pc = (R @ P.T).T + np.array([t, 0, 0])
            return np.stack([f * Pc[:, 0] / Pc[:, 2] + cx,
                             f * Pc[:, 1] / Pc[:, 2] + cy], axis=1)

        return cam(0, 0), cam(yaw_deg, tx)

    return project


def sweep_depth(project, z_face, w, iod, rng):
    """Co dinh baseline LON, quet do sau 0 (phang) -> 1 (mat that)."""
    print("\n=== QUET DO SAU (baseline co dinh: yaw 20, dich 0.40w) ===")
    print("Fake can bao nhieu relief 3D moi lot thanh LIVE?\n")
    print(f"{'scale':>6} {'depth px':>9} {'H inl':>6} {'H res%':>7} {'F inl':>6} {'Samp%':>6}  verdict")
    print("-" * 64)
    full = z_face.max() - z_face.min()
    boundary = None
    for s in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]:
        pL, pR = project(z_face * s, 20, 0.40 * w, 1.5 * w)
        pL += rng.normal(0, 0.3, pL.shape)
        pR += rng.normal(0, 0.3, pR.shape)
        r = epi.classify(pL, pR)
        print(f"{s:>6.2f} {full*s:>9.0f} {r['inlierH']:>6.2f} {r['resH_pct']:>7.2f} "
              f"{r['inlierF']:>6.2f} {r['sampson_pct']:>6.2f}  {r['verdict']}")
        if boundary is None and r["verdict"].startswith("LIVE"):
            boundary = s
    if boundary is not None:
        print(f"\n  -> Ranh gioi ~ {boundary*100:.0f}% do sau mat that "
              f"(~{full*boundary:.0f}px). Fake nong hon bi chan SPOOF.")


def sweep_baseline(project, z_face, w, rng):
    """Co dinh do sau = mat that, quet goc xoay camera (baseline)."""
    print("\n=== QUET BASELINE (do sau co dinh: mat that 100%) ===")
    print("Camera can dich bao nhieu moi tranh false-reject mat that?\n")
    print(f"{'yaw':>5} {'dich':>6} {'H inl':>6} {'H res%':>7} {'F inl':>6} {'Samp%':>6}  verdict")
    print("-" * 60)
    boundary = None
    for yaw in [2, 5, 8, 12, 16, 20, 25, 30]:
        tx = yaw / 50 * w  # dich ti le goc (quy dao quanh mat)
        pL, pR = project(z_face, yaw, tx, 1.5 * w)
        pL += rng.normal(0, 0.3, pL.shape)
        pR += rng.normal(0, 0.3, pR.shape)
        r = epi.classify(pL, pR)
        print(f"{yaw:>4}d {tx/w:>6.2f} {r['inlierH']:>6.2f} {r['resH_pct']:>7.2f} "
              f"{r['inlierF']:>6.2f} {r['sampson_pct']:>6.2f}  {r['verdict']}")
        if boundary is None and r["verdict"].startswith("LIVE"):
            boundary = yaw
    if boundary is not None:
        print(f"\n  -> Ranh gioi ~ yaw {boundary}d (dich ~{boundary/50:.2f}w). "
              f"Duoi nguong nay mat THAT bi false-reject SPOOF.")


def main():
    ap = argparse.ArgumentParser(description="Do vung hoat dong discriminator H-vs-F")
    ap.add_argument("--ref", default="C:/Users/ADMIN/Desktop/1.jpg",
                    help="anh tham chieu de lay mo hinh mat (landmark + z)")
    ap.add_argument("--model", default="models/face_landmarker.task")
    args = ap.parse_args()

    lm = make_landmarker(args.model)
    img = cv2.imread(args.ref)
    if img is None:
        raise SystemExit(f"Khong doc duoc {args.ref}")
    got = detect_xyz(lm, img)
    if got is None:
        raise SystemExit("Khong detect duoc mat tren anh tham chieu.")
    xy, z_face, iod = got
    w = img.shape[1]

    print("=" * 64)
    print("VUNG HOAT DONG DISCRIMINATOR H-vs-F  (TONG HOP tu mo hinh mat)")
    print("=" * 64)
    print(f"Anh tham chieu : {args.ref}")
    print(f"IOD            : {iod:.0f} px")
    print(f"Do sau mat that: {z_face.max()-z_face.min():.0f} px (z-estimate MediaPipe)")
    print("\nLUU Y: day la mo hinh mat chieu qua 2 camera ao, KHONG phai lan chup")
    print("thu 2 that. Ket qua la huong dan bac do lon, chua phai nguong hieu chinh.")

    project = make_projector(xy, w)
    rng = np.random.RandomState(0)
    sweep_depth(project, z_face, w, iod, rng)
    sweep_baseline(project, z_face, w, rng)

    print("\n" + "=" * 64)
    print("TOM TAT: discriminator can DONG THOI:")
    print("  - Fake co < ~50% do sau mat that  -> chan SPOOF dung")
    print("  - Camera dich > ~12 do / ~0.2w    -> tranh false-reject mat that")
    print("Ngoai vung nay: baseline nho -> moi thu SPOOF (false reject);")
    print("fake sau ~mat that (mat na duc) -> lot LIVE (gioi han co huu).")


if __name__ == "__main__":
    main()

