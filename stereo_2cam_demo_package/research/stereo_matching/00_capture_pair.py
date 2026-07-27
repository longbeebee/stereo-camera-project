"""
Cau noi tu ANH TINH sang CAMERA: chup mot cap anh trai/phai tu 2 webcam.

Dung de tao du lieu test cho 01/02/03 ma chua phai lo phan dong bo realtime.
Nguoi dung dung yen, nhan SPACE de chup ca 2 cam cung luc, ESC de thoat.

Vi sao tach rieng: dong bo realtime la rui ro lon nhat cua 2 webcam USB. O
buoc nay ta chi chup TINH (nguoi dung yen) -> loai bo van de dong bo, kiem chung
toan bo phan hinh hoc truoc. Sau khi 01/02/03 chay tot tren cap anh that, moi
chuyen sang luong video realtime (task Live).

Chay:
    py 00_capture_pair.py                  # cam 0 (trai) + cam 1 (phai)
    py 00_capture_pair.py --left 1 --right 2 --out pairs
    py 00_capture_pair.py --left http://192.168.1.21:8080/video --right http://192.168.1.22:8080/video
"""

import argparse
import os
import sys

import cv2


def parse_source(value: str):
    try:
        return int(value)
    except ValueError:
        return value


def main():
    ap = argparse.ArgumentParser(description="Chup cap anh trai/phai tu 2 webcam")
    ap.add_argument("--left", default="0", help="index/URL cam trai")
    ap.add_argument("--right", default="1", help="index/URL cam phai")
    ap.add_argument("--out", default="pairs", help="thu muc luu anh")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    left_source = parse_source(args.left)
    right_source = parse_source(args.right)

    # CAP_DSHOW: backend on dinh tren Windows cho webcam USB.
    if isinstance(left_source, int):
        capL = cv2.VideoCapture(left_source, cv2.CAP_DSHOW)
    else:
        capL = cv2.VideoCapture(left_source)
    if isinstance(right_source, int):
        capR = cv2.VideoCapture(right_source, cv2.CAP_DSHOW)
    else:
        capR = cv2.VideoCapture(right_source)
    if not capL.isOpened() or not capR.isOpened():
        sys.exit(f"Khong mo duoc cam {left_source} va/hoac {right_source}. "
                 f"Thu doi index/URL --left/--right.")

    print("SPACE = chup cap anh | ESC = thoat")
    n = 0
    while True:
        okL, frL = capL.read()
        okR, frR = capR.read()
        if not (okL and okR):
            print("Mat frame tu mot cam, thu lai...")
            continue

        # Ghep canh nhau de xem truc tiep.
        h = min(frL.shape[0], frR.shape[0])
        view = cv2.hconcat([
            cv2.resize(frL, (int(frL.shape[1] * h / frL.shape[0]), h)),
            cv2.resize(frR, (int(frR.shape[1] * h / frR.shape[0]), h)),
        ])
        cv2.putText(view, "SPACE=chup  ESC=thoat", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Trai | Phai", view)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:           # ESC
            break
        if key == 32:           # SPACE
            pl = os.path.join(args.out, f"left_{n:03d}.jpg")
            pr = os.path.join(args.out, f"right_{n:03d}.jpg")
            cv2.imwrite(pl, frL)
            cv2.imwrite(pr, frR)
            print(f"Da luu {pl} + {pr}")
            n += 1

    capL.release()
    capR.release()
    cv2.destroyAllWindows()
    print(f"Xong. Da chup {n} cap anh trong '{args.out}'.")


if __name__ == "__main__":
    main()

