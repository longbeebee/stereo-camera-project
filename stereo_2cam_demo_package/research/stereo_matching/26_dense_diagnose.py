# -*- coding: utf-8 -*-
"""
26_dense_diagnose.py - CHAN DOAN: phase correlation hong hay da mat that su it van?

25_ cho dense ~5.7px KHONG DOI qua moi muc nhieu -> nghi phep do hong (patch 48px
qua nho). Test lai:
  A) Patch lon dan {48,96,128,192} px -> neu sai so giam manh => 48px la loi.
  B) Kiem RESPONSE cua phaseCorrelate (0..1): thap = khong bam duoc.
  C) So vung IT van (ma) vs NHIEU van (mat/may) -> da mat co du van cho dense?
  D) Kiem convention dau bang shift 0 (phai ra ~0).
"""
import importlib.util
import pathlib
import cv2
import numpy as np

REF = "C:/Users/ADMIN/Desktop/1.jpg"
LEFT_EYE, RIGHT_EYE = 33, 263
# landmark index vung mat/may (nhieu van) va ma (it van)
EYE_IDXS = [33, 133, 159, 145, 263, 362, 386, 374, 70, 105, 300, 334]
CHEEK_IDXS = [50, 101, 280, 330, 205, 425]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


phys = _load("phys", "19_physical_camera_sweep.py")


def shift_sub(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def measure_at(gray, centers, size, iod, noise, rng, n_trial=15):
    han = cv2.createHanningWindow((size, size), cv2.CV_32F)
    errs, resps = [], []
    half = size // 2
    for (cx, cy) in centers:
        a, b = int(cx - half), int(cy - half)
        if a < 0 or b < 0 or a + size > gray.shape[1] or b + size > gray.shape[0]:
            continue
        base = gray[b:b + size, a:a + size]
        if base.std() < 8:
            continue
        for _ in range(n_trial):
            dx, dy = rng.uniform(-4, 4), rng.uniform(-4, 4)
            sh = shift_sub(base, dx, dy)
            n1 = base + rng.normal(0, noise, base.shape)
            n2 = sh + rng.normal(0, noise, sh.shape)
            (rx, ry), resp = cv2.phaseCorrelate(n1 * han, n2 * han)
            errs.append(np.hypot(-rx - dx, -ry - dy))
            resps.append(resp)
    if not errs:
        return None
    e = np.array(errs)
    return e.mean(), np.percentile(e, 95), np.mean(resps), e.mean() / iod * 100


def main():
    lm = phys.make_landmarker("models/face_landmarker.task")
    img = cv2.imread(REF)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    import mediapipe as mp
    mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    res = lm.detect(mpimg)
    pts = np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], dtype=np.float64)
    iod = np.linalg.norm(pts[RIGHT_EYE] - pts[LEFT_EYE])
    rng = np.random.RandomState(0)

    print("=" * 76)
    print(f"CHAN DOAN DENSE  |  IOD={iod:.0f}px, anh {w}x{h}, nhieu 2px 8-bit")
    print("=" * 76)

    # D) convention: shift 0 phai ra ~0
    han = cv2.createHanningWindow((128, 128), cv2.CV_32F)
    cx, cy = pts[EYE_IDXS[0]]
    a, b = int(cx - 64), int(cy - 64)
    base = gray[b:b + 128, a:a + 128]
    (rx, ry), resp = cv2.phaseCorrelate(base * han, base.copy() * han)
    print(f"[D] Shift 0 kiem tra: phaseCorrelate=({rx:+.3f},{ry:+.3f}) resp={resp:.3f} "
          f"(phai ~0, resp~1)\n")

    # A) patch lon dan, tren toan vung mat
    x0, y0, x1, y1 = pts[:,0].min(), pts[:,1].min(), pts[:,0].max(), pts[:,1].max()
    grid = [(x0 + (x1-x0)*i/6, y0 + (y1-y0)*j/8) for i in range(1,6) for j in range(1,8)]
    print("[A] Sai so dense theo KICH THUOC patch (toan mat, nhieu 2px):")
    print(f"{'patch(px)':>10} | {'err TB':>8} {'p95':>7} {'resp':>6} | {'%IOD TB':>8}")
    print("-" * 60)
    for size in [48, 96, 128, 192]:
        r = measure_at(gray, grid, size, iod, 2.0, np.random.RandomState(1))
        if r:
            print(f"{size:>10} | {r[0]:>6.3f}px {r[1]:>6.3f} {r[2]:>6.3f} | {r[3]:>7.3f}%")

    # C) it van (ma) vs nhieu van (mat/may), patch 128
    print("\n[C] Vung IT van (ma) vs NHIEU van (mat/may), patch 128px, nhieu 2px:")
    eye_c = [tuple(pts[i]) for i in EYE_IDXS]
    cheek_c = [tuple(pts[i]) for i in CHEEK_IDXS]
    for name, cen in [("mat/may (nhieu van)", eye_c), ("ma (it van)", cheek_c)]:
        r = measure_at(gray, cen, 128, iod, 2.0, np.random.RandomState(2), n_trial=25)
        if r:
            print(f"  {name:>22}: err {r[0]:.3f}px (p95 {r[1]:.3f}) resp {r[2]:.3f} "
                  f"-> {r[3]:.3f}% IOD")
        else:
            print(f"  {name:>22}: khong du patch co van")

    print("\n" + "=" * 76)
    print("DOC: resp cao (>0.3) + err nho + err GIAM khi patch lon => dense CHAY THAT.")
    print("     resp thap + err~bien dich => phep do hong / vung khong du van.")
    print("=" * 76)


if __name__ == "__main__":
    main()

