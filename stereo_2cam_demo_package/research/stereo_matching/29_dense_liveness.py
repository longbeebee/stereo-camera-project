# -*- coding: utf-8 -*-
"""
29_dense_liveness.py - LIVENESS bang DENSE correspondence (thay landmark thua cua 17).

San sang cam thuc: --left L.jpg --right R.jpg (2 anh tu 2 cam cach ~100mm).
Pipeline:
  1. Detect vung mat (MediaPipe) tren anh trai -> biet cho lay diem.
  2. Lay LUOI DAY diem tren mat; moi diem: phaseCorrelate patch trai vs phai
     -> disparity sub-pixel -> ptsL=(x,y), ptsR=(x+dx,y+dy). Loc theo response.
  3. Dua ptsL,ptsR vao CHINH classify() cua 17 (so mo hinh H vs F).
     Dense -> hang nghin correspondence, san nhieu thap -> chay o baseline nho.

--selftest: TONG HOP anh cam phai tu 1.jpg qua mesh 468 diem (warp theo do sau
  that) cho B=100mm, va anh PHANG (spoof). Chay end-to-end de chung minh pipeline
  dense tren ANH (khong chi tren patch le) phan biet dung LIVE vs SPOOF.
"""
import argparse
import importlib.util
import pathlib
import cv2
import numpy as np

REF = "C:/Users/ADMIN/Desktop/1.jpg"
LEFT_EYE, RIGHT_EYE = 33, 263
PATCH = 96
GRID_STEP = 24
MIN_RESP = 0.30


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


phys = _load("phys", "19_physical_camera_sweep.py")
epi = _load("epi", "17_epipolar_liveness.py")


def detect_landmarks_px(lm, img):
    import mediapipe as mp
    h, w = img.shape[:2]
    mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    res = lm.detect(mpimg)
    if not res.face_landmarks:
        return None
    return np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], dtype=np.float64)


def dense_correspondences(left_gray, right_gray, bbox, step=GRID_STEP, patch=PATCH):
    """Luoi day diem trong bbox mat; phaseCorrelate moi patch -> disparity."""
    x0, y0, x1, y1 = bbox
    han = cv2.createHanningWindow((patch, patch), cv2.CV_32F)
    half = patch // 2
    ptsL, ptsR, resps = [], [], []
    H, W = left_gray.shape
    for gy in range(int(y0), int(y1), step):
        for gx in range(int(x0), int(x1), step):
            a, b = gx - half, gy - half
            if a < 0 or b < 0 or a + patch > W or b + patch > H:
                continue
            pl = left_gray[b:b + patch, a:a + patch]
            pr = right_gray[b:b + patch, a:a + patch]
            if pl.std() < 8:              # bo vung phang, correlation vo nghia
                continue
            (dx, dy), resp = cv2.phaseCorrelate(pl * han, pr * han)
            if resp < MIN_RESP:
                continue
            ptsL.append((gx, gy))
            ptsR.append((gx + dx, gy + dy))
            resps.append(resp)
    return np.array(ptsL, np.float64), np.array(ptsR, np.float64), np.array(resps)


def run_verdict(imgL, imgR, lm, tag):
    gl = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gr = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pts = detect_landmarks_px(lm, imgL)
    if pts is None:
        print(f"[{tag}] khong detect duoc mat"); return
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    ptsL, ptsR, resps = dense_correspondences(gl, gr, (x0, y0, x1, y1))
    if len(ptsL) < 20:
        print(f"[{tag}] qua it correspondence ({len(ptsL)})"); return
    r = epi.classify(ptsL, ptsR)
    print(f"[{tag}] dense corr = {len(ptsL)} diem (resp TB {resps.mean():.2f}) | "
          f"Hinl {r['inlierH']:.2f} resH {r['resH_pct']:.2f}% | "
          f"Finl {r['inlierF']:.2f} Samp {r['sampson_pct']:.2f}% | => {r['verdict']}")
    return r


def synth_right(img, pts_src, pts_dst):
    """Warp img tu pts_src -> pts_dst bang mesh Delaunay (piecewise affine)."""
    h, w = img.shape[:2]
    # them 4 goc + trung diem canh (giu nen dung cho)
    corners = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1],
                        [w//2,0],[w//2,h-1],[0,h//2],[w-1,h//2]], np.float64)
    src = np.vstack([pts_src, corners])
    dst = np.vstack([pts_dst, corners])
    # Delaunay tren dst
    sub = cv2.Subdiv2D((0, 0, w, h))
    for p in dst:
        sub.insert((float(np.clip(p[0],0,w-1)), float(np.clip(p[1],0,h-1))))
    out = img.copy()
    for t in sub.getTriangleList():
        tri = [(t[0],t[1]),(t[2],t[3]),(t[4],t[5])]
        idx = []
        ok = True
        for vx, vy in tri:
            d = np.hypot(dst[:,0]-vx, dst[:,1]-vy)
            j = int(d.argmin())
            if d[j] > 2.0: ok = False; break
            idx.append(j)
        if not ok or len(set(idx)) < 3:
            continue
        src_tri = src[idx].astype(np.float32)
        dst_tri = dst[idx].astype(np.float32)
        rs = cv2.boundingRect(src_tri); rd = cv2.boundingRect(dst_tri)
        if rs[2]<=0 or rs[3]<=0 or rd[2]<=0 or rd[3]<=0: continue
        src_off = (src_tri - [rs[0], rs[1]]).astype(np.float32)
        dst_off = (dst_tri - [rd[0], rd[1]]).astype(np.float32)
        M = cv2.getAffineTransform(src_off, dst_off)
        patch = img[rs[1]:rs[1]+rs[3], rs[0]:rs[0]+rs[2]]
        if patch.size == 0: continue
        warped = cv2.warpAffine(patch, M, (rd[2], rd[3]),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mask = np.zeros((rd[3], rd[2], 3), np.uint8)
        cv2.fillConvexPoly(mask, dst_off.astype(np.int32), (1,1,1))
        y2, x2 = rd[1], rd[0]
        roi = out[y2:y2+rd[3], x2:x2+rd[2]]
        if roi.shape[:2] != mask.shape[:2]: continue
        out[y2:y2+rd[3], x2:x2+rd[2]] = roi*(1-mask) + warped*mask
    return out


def selftest(lm):
    img = cv2.imread(REF)
    h, w = img.shape[:2]
    pts = detect_landmarks_px(lm, img)
    cloud, iod_px, _, _ = phys.detect_face_mm(lm, img)
    cx, cy, f_px, B, Z = w/2.0, h/2.0, 1500.0, 100.0, 500.0

    print("=" * 78)
    print(f"SELFTEST dense tren ANH tong hop  |  B={B:.0f}mm Z={Z:.0f}mm (B/Z={B/Z:.2f})")
    print("=" * 78)

    for tag, relief in [("MAT THAT (mui 25mm)", 25.0), ("ANH PHANG (spoof)", 0.0)]:
        c = phys.build_face(cloud, relief)
        pL, pR = phys.project_pair(c, f_px, Z, B, cx, cy)
        # disparity landmark = pR-pL; ap vao vi tri landmark px goc de tao anh phai
        disp = pR - pL
        pts_dst = pts + disp
        right_img = synth_right(img, pts, pts_dst)
        run_verdict(img, right_img, lm, tag)

    print("-" * 78)
    print("KY VONG: mat that -> LIVE (H fail, dense doc duoc parallax mui);")
    print("         anh phang -> SPOOF (H fit, khong parallax). Chung minh dense/anh dung.")
    print("=" * 78)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left"); ap.add_argument("--right")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", default="models/face_landmarker.task")
    args = ap.parse_args()
    lm = phys.make_landmarker(args.model)
    if args.selftest:
        selftest(lm); return
    if args.left and args.right:
        imgL, imgR = cv2.imread(args.left), cv2.imread(args.right)
        if imgL is None or imgR is None:
            raise SystemExit("Khong doc duoc anh trai/phai.")
        run_verdict(imgL, imgR, lm, "CAP THAT")
    else:
        print("Dung: --selftest  HOAC  --left L.jpg --right R.jpg")


if __name__ == "__main__":
    main()

