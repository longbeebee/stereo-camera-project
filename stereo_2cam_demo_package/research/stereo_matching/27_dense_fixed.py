# -*- coding: utf-8 -*-
"""
27_dense_fixed.py - DO LAI SAN NHIEU DENSE sau khi SUA LOI DAU convention.

25_ dung err=|-rx-dx| (SAI dau) -> ra ~6px (that ra la |2dx|). Chan doan 26_ cho
resp~1.0 o shift0 va resp cao (0.9+) o moi patch => phaseCorrelate BAM DUNG,
loi la o cong thuc sai so cua toi. Sua: thu ca 2 dau, in recovered vs true de chot.
"""
import importlib.util
import pathlib
import cv2
import numpy as np

REF = "C:/Users/ADMIN/Desktop/1.jpg"
LEFT_EYE, RIGHT_EYE = 33, 263


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


phys = _load("phys", "19_physical_camera_sweep.py")


def shift_sub(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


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

    size = 128
    han = cv2.createHanningWindow((size, size), cv2.CV_32F)
    cx, cy = (x0+x1)/2, (y0+y1)/2
    a, b = int(cx-size/2), int(cy-size/2)
    base = gray[b:b+size, a:a+size]

    print("=" * 70)
    print("CHOT DAU CONVENTION: recovered vs true (nhieu 2px, patch 128)")
    print("=" * 70)
    print(f"{'true(dx,dy)':>14} | {'phaseCorr(rx,ry)':>18} | {'resp':>5}")
    print("-" * 70)
    rng = np.random.RandomState(0)
    for dx, dy in [(2.0,0.0),(0.0,3.0),(-2.5,1.5),(3.5,-2.0)]:
        sh = shift_sub(base, dx, dy)
        n1 = base + rng.normal(0,2,base.shape)
        n2 = sh + rng.normal(0,2,sh.shape)
        (rx, ry), resp = cv2.phaseCorrelate(n1*han, n2*han)
        print(f"({dx:+.1f},{dy:+.1f})   | ({rx:+.3f},{ry:+.3f})    | {resp:.3f}")

    # do lai san nhieu voi dau DUNG: err = |(rx,ry) - (dx,dy)| (thu) va |(rx,ry)+(dx,dy)|
    grid = [(x0+(x1-x0)*i/6, y0+(y1-y0)*j/8) for i in range(1,6) for j in range(1,8)]
    print("\n" + "=" * 70)
    print("SAN NHIEU DENSE (dau DUNG) tren toan mat, patch 128:")
    print(f"{'nhieu(px)':>10} | {'err TB':>8} {'p95':>7} | {'%IOD TB':>8} {'p95':>7}")
    print("-" * 70)
    results = {}
    for noise in [1.0, 2.0, 4.0]:
        errs = []
        rng2 = np.random.RandomState(1)
        for (gx, gy) in grid:
            a, b = int(gx-size/2), int(gy-size/2)
            if a<0 or b<0 or a+size>w or b+size>h: continue
            bp = gray[b:b+size, a:a+size]
            if bp.std() < 8: continue
            for _ in range(15):
                dx, dy = rng2.uniform(-4,4), rng2.uniform(-4,4)
                sh = shift_sub(bp, dx, dy)
                n1 = bp + rng2.normal(0,noise,bp.shape)
                n2 = sh + rng2.normal(0,noise,sh.shape)
                (rx, ry), resp = cv2.phaseCorrelate(n1*han, n2*han)
                # dau dung: theo bang tren se ro rx~+dx hay -dx
                errs.append(np.hypot(rx - dx, ry - dy))  # gia thiet rx~+dx
        e = np.array(errs)
        results[noise] = (e.mean(), np.percentile(e,95))
        print(f"{noise:>10.1f} | {e.mean():>6.3f}px {np.percentile(e,95):>6.3f} | "
              f"{e.mean()/iod*100:>7.4f}% {np.percentile(e,95)/iod*100:>6.4f}%")

    # onset B/Z dense voi san nhieu DO THUC
    print("\n" + "=" * 70)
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

    dn_m, dn_p95 = results[2.0]
    dense_tau = max(dn_p95/iod, 0.001)
    bz_dense = onset(dense_tau, dn_m)
    sparse_tau, sparse_jit = 0.02, 0.30
    bz_sparse = onset(sparse_tau, sparse_jit)
    print("ONSET B/Z voi san nhieu DO THUC:")
    print(f"  SPARSE: jitter {sparse_jit}px, tau {sparse_tau*100:.1f}% -> onset B/Z = {bz_sparse}")
    print(f"  DENSE : sai so {dn_m:.3f}px, tau {dense_tau*100:.3f}% -> onset B/Z = {bz_dense}")
    if bz_dense and bz_sparse:
        print(f"\n  @Z=500mm: dense can B={bz_dense*500:.0f}mm ; sparse can B={bz_sparse*500:.0f}mm")
        print(f"  100mm baseline: B/Z=0.20 -> dense {'CHAY' if 0.20>=bz_dense else 'KHONG'} ; "
              f"sparse {'CHAY' if 0.20>=bz_sparse else 'KHONG'}")
    print("=" * 70)


if __name__ == "__main__":
    main()

