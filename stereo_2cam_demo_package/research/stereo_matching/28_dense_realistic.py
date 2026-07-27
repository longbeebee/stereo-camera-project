# -*- coding: utf-8 -*-
"""
28_dense_realistic.py - STRESS-TEST dense duoi dieu kien THUC TE cua rig 2 cam.

27_ do dense ~0.14px nhung LY TUONG HOA (cung anh dich + chi nhieu cam bien).
Rig that con co:
  (1) Chenh SANG/GAIN giua 2 sensor (phoi sang khac nhau) - rat pho bien.
  (2) Sai so RECTIFICATION (xoay nho + lech doc) - can chinh khong hoan hao.
  (3) Nhoe/blur khac nhau giua 2 cam.
Test tung yeu to + gop het, xem san nhieu 0.14px co giu duoc khong.
Neu giu -> ket luan "100mm chay duoc voi dense" VUNG.
Neu sup -> phai doi khuyen nghi.
"""
import importlib.util
import pathlib
import cv2
import numpy as np

REF = "C:/Users/ADMIN/Desktop/1.jpg"
LEFT_EYE, RIGHT_EYE = 33, 263
SIZE = 128


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


phys = _load("phys", "19_physical_camera_sweep.py")


def shift_sub(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def rotate(img, deg):
    c = (img.shape[1] / 2, img.shape[0] / 2)
    M = cv2.getRotationMatrix2D(c, deg, 1.0)
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def measure(gray, centers, iod, degrade, rng, n_trial=15):
    """degrade(patch2, rng) -> patch2 da bi lam hong theo dieu kien thuc te."""
    han = cv2.createHanningWindow((SIZE, SIZE), cv2.CV_32F)
    errs, resps = [], []
    half = SIZE // 2
    for (gx, gy) in centers:
        a, b = int(gx - half), int(gy - half)
        if a < 0 or b < 0 or a + SIZE > gray.shape[1] or b + SIZE > gray.shape[0]:
            continue
        base = gray[b:b + SIZE, a:a + SIZE]
        if base.std() < 8:
            continue
        for _ in range(n_trial):
            dx, dy = rng.uniform(-4, 4), rng.uniform(-4, 4)
            sh = shift_sub(base, dx, dy)
            # cam 1: nhieu co ban 2px
            n1 = base + rng.normal(0, 2, base.shape)
            # cam 2: dich + nhieu + degrade thuc te
            n2 = sh + rng.normal(0, 2, sh.shape)
            n2 = degrade(n2, rng)
            (rx, ry), resp = cv2.phaseCorrelate(n1 * han, n2 * han)
            errs.append(np.hypot(rx - dx, ry - dy))
            resps.append(resp)
    e = np.array(errs)
    return e.mean(), np.percentile(e, 95), np.mean(resps)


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
    x0, y0, x1, y1 = pts[:,0].min(), pts[:,1].min(), pts[:,0].max(), pts[:,1].max()
    grid = [(x0+(x1-x0)*i/6, y0+(y1-y0)*j/8) for i in range(1,6) for j in range(1,8)]

    print("=" * 78)
    print(f"STRESS-TEST DENSE duoi dieu kien rig THUC TE  |  IOD={iod:.0f}px")
    print("=" * 78)

    # cac kich ban degrade
    scenarios = [
        ("Ly tuong (chi nhieu 2px)", lambda p, r: p),
        ("Chenh gain 20% (1 cam sang hon)", lambda p, r: p * 1.2),
        ("Chenh sang +25 (offset)", lambda p, r: p + 25),
        ("Gain 20% + offset +25", lambda p, r: p * 1.2 + 25),
        ("Rectification: xoay 0.5 do", lambda p, r: rotate(p, 0.5)),
        ("Rectification: xoay 1.0 do", lambda p, r: rotate(p, 1.0)),
        ("1 cam nhoe hon (blur 1.5)", lambda p, r: cv2.GaussianBlur(p, (0,0), 1.5)),
        ("GOP HET: gain+offset+xoay0.5+blur", lambda p, r:
            cv2.GaussianBlur(rotate(p*1.2+25, 0.5), (0,0), 1.2)),
    ]

    print(f"{'Dieu kien rig':>36} | {'err TB':>8} {'p95':>7} {'resp':>6} | {'%IOD p95':>9}")
    print("-" * 78)
    p95_ideal = None
    results = {}
    for name, deg in scenarios:
        m, p95, resp = measure(gray, grid, iod, deg, np.random.RandomState(1))
        pid = p95 / iod * 100
        results[name] = pid
        if p95_ideal is None:
            p95_ideal = p95
        flag = ""
        if p95 > 5 * p95_ideal:
            flag = "  <-- SAN NHIEU SUP!"
        elif p95 > 2 * p95_ideal:
            flag = "  <- tang dang ke"
        print(f"{name:>36} | {m:>6.3f}px {p95:>6.3f} {resp:>6.3f} | {pid:>8.4f}%{flag}")

    # onset B/Z voi san nhieu XAU NHAT (gop het)
    print("\n" + "=" * 78)
    worst = results["GOP HET: gain+offset+xoay0.5+blur"]
    worst_px = worst / 100 * iod
    print(f"Voi dieu kien GOP HET (xau nhat thuc te): san nhieu p95 = {worst:.4f}% IOD")

    cloud = phys.build_face(phys.detect_face_mm(lm, img)[0], 25.0)
    cx0, cy0, f_px = w/2.0, h/2.0, 1500.0
    def onset(tau, jit):
        rngg = np.random.RandomState(0)
        for bz in np.round(np.arange(0.01,0.601,0.005),3):
            B = bz*500.0
            pL,pR = phys.project_pair(cloud, f_px, 500.0, B, cx0, cy0)
            pL=pL+rngg.normal(0,jit,pL.shape); pR=pR+rngg.normal(0,jit,pR.shape)
            cv2.setRNGSeed(0)
            iodp=np.linalg.norm(pR[RIGHT_EYE]-pR[LEFT_EYE])
            H,mask=cv2.findHomography(pL,pR,cv2.RANSAC,tau*iodp)
            if H is not None and float(mask.mean())<0.40: return bz
        return None

    tau_worst = max(worst/100, 0.001)
    bz_worst = onset(tau_worst, worst_px)
    print(f"tau = p95 = {tau_worst*100:.3f}% -> onset B/Z (dieu kien xau) = {bz_worst}")
    if bz_worst:
        print(f"\n  @Z=500mm: dense (xau nhat) can B = {bz_worst*500:.0f}mm")
        print(f"  100mm baseline (B/Z=0.20): {'VAN CHAY' if 0.20 >= bz_worst else 'KHONG DU'}")
        print(f"  80mm  baseline (B/Z=0.16): {'VAN CHAY' if 0.16 >= bz_worst else 'KHONG DU'}")
        print(f"  60mm  baseline (B/Z=0.12): {'VAN CHAY' if 0.12 >= bz_worst else 'KHONG DU'}")
    print("=" * 78)


if __name__ == "__main__":
    main()

