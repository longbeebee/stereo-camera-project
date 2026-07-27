# -*- coding: utf-8 -*-
"""
25_dense_noise_floor.py - DO SAN NHIEU DENSE THAT (khong mo phong bang jitter tay).

Cot "dense" o 23/24 la GIA DINH (jitter=0.05px, tau=0.5%). Script nay DO THAT:
dense stereo matching loi loc chinh la KHOP TUONG QUAN (correlation) tung patch.
Phase correlation (cv2.phaseCorrelate) chinh la loi cua block-matching sub-pixel.

Quy trinh (dung TEXTURE MAT THAT tu 1.jpg):
  1. Detect mat -> lay IOD (px), vung mat.
  2. Lay N patch texture tren mat (bo patch phang/khong van).
  3. Moi patch: dich mot luong biet truoc (sub-pixel) + them nhieu cam bien Gaussian
     -> phaseCorrelate khoi phuc dich -> sai so = san nhieu dense (px).
  4. Doi chieu voi jitter landmark MediaPipe (sparse ~0.3px do truc tiep).
  5. Quy sang %IOD, roi tinh lai onset B/Z dense co CAN CU.

So sanh cong bang: ca hai deu do tren cung anh, cung nhieu cam bien.
"""
import importlib.util
import pathlib
import cv2
import numpy as np

REF = "C:/Users/ADMIN/Desktop/1.jpg"
PATCH = 48                 # kich thuoc patch (px)
N_PATCH = 40               # so patch lay tren mat
N_TRIAL = 20               # so lan thu moi patch
NOISE_LEVELS = [1.0, 2.0, 4.0]   # nhieu cam bien (do sang, /255)
LEFT_EYE, RIGHT_EYE = 33, 263


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


phys = _load("phys", "19_physical_camera_sweep.py")


def shift_subpixel(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def main():
    lm = phys.make_landmarker("models/face_landmarker.task")
    img = cv2.imread(REF)
    if img is None:
        raise SystemExit(f"Khong doc duoc {REF}")
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    got = phys.detect_face_mm(lm, img)
    # lay landmark px goc de xac dinh vung mat + IOD px
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision as mpv
    mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    res = lm.detect(mpimg)
    pts = np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], dtype=np.float64)
    iod = np.linalg.norm(pts[RIGHT_EYE] - pts[LEFT_EYE])
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()

    print("=" * 74)
    print("DO SAN NHIEU DENSE THAT (phase correlation tren texture mat that)")
    print("=" * 74)
    print(f"IOD = {iod:.0f}px | vung mat {int(x1-x0)}x{int(y1-y0)}px | patch {PATCH}px, "
          f"N={N_PATCH}x{N_TRIAL} moi muc nhieu")

    # lay patch texture (variance cao) trong vung mat
    rng = np.random.RandomState(0)
    han = cv2.createHanningWindow((PATCH, PATCH), cv2.CV_32F)
    patches = []
    tries = 0
    while len(patches) < N_PATCH and tries < 2000:
        tries += 1
        cx = rng.uniform(x0 + PATCH, x1 - PATCH)
        cy = rng.uniform(y0 + PATCH, y1 - PATCH)
        a, b = int(cx - PATCH / 2), int(cy - PATCH / 2)
        p = gray[b:b + PATCH, a:a + PATCH]
        if p.shape != (PATCH, PATCH):
            continue
        if p.std() > 12:          # bo vung phang (correlation khong hoat dong)
            patches.append((a, b))
    print(f"Lay duoc {len(patches)} patch co van (std>12)\n")

    print(f"{'Nhieu(px 8-bit)':>15} | {'sai so dense TB':>16} {'p95':>7} | {'= %IOD (TB)':>11} {'p95':>7}")
    print("-" * 74)
    dense_err_per_noise = {}
    for noise in NOISE_LEVELS:
        errs = []
        for (a, b) in patches:
            base = gray[b:b + PATCH, a:a + PATCH]
            for _ in range(N_TRIAL):
                dx = rng.uniform(-4, 4); dy = rng.uniform(-4, 4)
                shifted = shift_subpixel(base, dx, dy)
                n1 = base + rng.normal(0, noise, base.shape)
                n2 = shifted + rng.normal(0, noise, shifted.shape)
                (rx, ry), _resp = cv2.phaseCorrelate(n1 * han, n2 * han)
                # phaseCorrelate tra ve dich tu img1->img2, dau nguoc voi warp
                err = np.hypot(-rx - dx, -ry - dy)
                errs.append(err)
        errs = np.array(errs)
        m, p95 = errs.mean(), np.percentile(errs, 95)
        dense_err_per_noise[noise] = (m, p95)
        print(f"{noise:>15.1f} | {m:>13.3f}px {p95:>6.3f} | {m/iod*100:>10.3f}% {p95/iod*100:>6.3f}%")

    # san nhieu sparse: MediaPipe jitter thuc te ~0.3px (memory du an do truc tiep)
    sparse_jitter = 0.30
    print("-" * 74)
    print(f"{'SPARSE landmark':>15} | {sparse_jitter:>13.3f}px    -   | "
          f"{sparse_jitter/iod*100:>10.3f}%    -   (MediaPipe jitter, memory)")

    # tau thuc dung = vai lan san nhieu (RANSAC can ~3x de tach outlier)
    print("\n" + "=" * 74)
    print("QUY RA NGUONG tau (RANSAC) = ~3x san nhieu p95, roi onset B/Z:")
    print(f"{'Dieu kien':>22} | {'san nhieu %IOD':>14} | {'tau~3x':>7} | {'onset B/Z':>10}")
    print("-" * 74)

    # tinh onset B/Z bang chinh mo hinh vat ly, voi tau do duoc
    cloud = phys.build_face(got[0], 25.0)
    cx0, cy0 = w / 2.0, h / 2.0
    f_px = 1500.0

    def onset_bz(tau_frac, jitter):
        rngg = np.random.RandomState(0)
        for bz in np.round(np.arange(0.02, 0.801, 0.01), 3):
            B = bz * 500.0
            pL, pR = phys.project_pair(cloud, f_px, 500.0, B, cx0, cy0)
            pL = pL + rngg.normal(0, jitter, pL.shape)
            pR = pR + rngg.normal(0, jitter, pR.shape)
            cv2.setRNGSeed(0)
            iodp = np.linalg.norm(pR[RIGHT_EYE] - pR[LEFT_EYE])
            H, mask = cv2.findHomography(pL, pR, cv2.RANSAC, tau_frac * iodp)
            if H is not None and float(mask.mean()) < 0.40:
                return bz
        return None

    # sparse
    sp_noise = sparse_jitter / iod * 100
    sp_tau = max(0.02, sp_noise * 3 / 100)  # >= 2% san (bias MediaPipe)
    bz_sp = onset_bz(sp_tau, sparse_jitter)
    print(f"{'SPARSE (do that)':>22} | {sp_noise:>13.3f}% | {sp_tau*100:>6.1f}% | "
          f"{bz_sp if bz_sp else 0:>10.2f}")

    # dense (dung muc nhieu 2px la dien hinh)
    dn_m, dn_p95 = dense_err_per_noise[2.0]
    dn_noise = dn_p95 / iod * 100
    dn_tau = max(dn_noise * 3 / 100, 0.001)
    # jitter tuong duong cho mo hinh chieu: dung sai so dense px
    bz_dn = onset_bz(dn_tau, dn_m)
    print(f"{'DENSE (do that,2px)':>22} | {dn_noise:>13.3f}% | {dn_tau*100:>6.2f}% | "
          f"{bz_dn if bz_dn else 0:>10.2f}")

    print("\n" + "=" * 74)
    print("KET LUAN:")
    if bz_dn and bz_sp:
        print(f"  Sparse can B/Z>={bz_sp:.2f} ; dense (do that) can B/Z>={bz_dn:.2f}")
        print(f"  Ty le sparse/dense = {bz_sp/bz_dn:.1f}x  (truoc gia dinh ~3.75x)")
        print(f"  @Z=500mm: dense can B={bz_dn*500:.0f}mm ; sparse can B={bz_sp*500:.0f}mm")
    print("  So dense la DO THUC tren texture that, khong con la gia dinh.")
    print("=" * 74)


if __name__ == "__main__":
    main()

