"""
Module dung chung cho NHAN DIEN DANH TINH bang InsightFace (ArcFace, embedding 512-d).

Vi sao tach rieng: tai model InsightFace ton ~vai giay, nen load mot lan roi dung lai.
Embedding 512 chieu + cosine similarity la chuan cong nghiep cho nhan dien khuon mat.

Cai dat:
    py -m pip install insightface onnxruntime

Lan dau chay se tu dong tai model pack 'buffalo_l' (~280MB) ve ~/.insightface.
"""

import sys

import numpy as np

try:
    from insightface.app import FaceAnalysis
except ImportError:
    sys.exit("Thieu insightface. Cai: py -m pip install insightface onnxruntime")


_APP = None  # cache toan cuc, load 1 lan


def get_app(det_size=640):
    """Tra ve FaceAnalysis da load (lazy, cache). CPU-only cho giai doan nghien cuu."""
    global _APP
    if _APP is None:
        app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=(det_size, det_size))
        _APP = app
    return _APP


def largest_face(faces):
    """Chon khuon mat to nhat (gan camera nhat) khi anh co nhieu mat."""
    if not faces:
        return None
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def get_embedding(image_bgr):
    """
    Tra ve embedding 512-d (da chuan hoa L2) cua khuon mat to nhat trong anh,
    hoac None neu khong thay mat.
    """
    app = get_app()
    faces = app.get(image_bgr)
    face = largest_face(faces)
    if face is None:
        return None
    emb = face.normed_embedding  # da chuan hoa L2 san
    return np.asarray(emb, dtype=np.float32)


def cosine_similarity(a, b):
    """Do tuong dong cosine giua 2 embedding. Voi embedding da chuan hoa = tich vo huong."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

