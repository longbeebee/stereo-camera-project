from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from edge.attendance import AttendanceStore


def _empty_identity(status: str, reason: str) -> dict[str, Any]:
    return {
        "status": status,
        "matched": False,
        "userId": None,
        "displayName": None,
        "score": None,
        "reason": reason,
    }


def _yunet_face_row(detection: dict[str, Any]) -> np.ndarray | None:
    box = detection.get("box")
    landmarks = detection.get("landmarks") or []
    if box is None or len(landmarks) < 5:
        return None
    x, y, width, height = box
    values: list[float] = [float(x), float(y), float(width), float(height)]
    for point in landmarks[:5]:
        values.extend([float(point[0]), float(point[1])])
    values.append(float(detection.get("confidence") or 1.0))
    return np.asarray(values, dtype=np.float32)


class LocalIdentityService:
    def __init__(self, config: dict, store: AttendanceStore):
        self.config = config
        self.store = store
        self.enabled = bool(config.get("enabled", False))
        self.backend = str(config.get("backend", "sface"))
        self.model_path = str(config.get("model_path", "models/face_recognition_sface_2021dec_int8bq.onnx"))
        self.model_name = str(config.get("model_name", Path(self.model_path).name))
        self.match_threshold = float(config.get("match_threshold", 0.363))
        self._recognizer = None
        self._unavailable_reason: str | None = None

        if not self.enabled:
            return
        if self.backend != "sface":
            self._unavailable_reason = f"unsupported_identity_backend:{self.backend}"
            return
        if not hasattr(cv2, "FaceRecognizerSF"):
            self._unavailable_reason = "opencv_facerecognizersf_unavailable"
            return
        if not Path(self.model_path).exists():
            self._unavailable_reason = "identity_model_not_found"
            return

        self._recognizer = cv2.FaceRecognizerSF.create(self.model_path, "")

    def available(self) -> bool:
        return self.enabled and self._recognizer is not None

    def status(self) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "available": False, "reason": "identity_disabled"}
        if self._recognizer is None:
            return {"enabled": True, "available": False, "reason": self._unavailable_reason}
        return {
            "enabled": True,
            "available": True,
            "backend": self.backend,
            "modelName": self.model_name,
            "matchThreshold": self.match_threshold,
        }

    def extract_embedding(self, frame: np.ndarray, detection: dict[str, Any]) -> tuple[np.ndarray | None, str | None]:
        if not self.enabled:
            return None, "identity_disabled"
        if self._recognizer is None:
            return None, self._unavailable_reason or "identity_unavailable"

        face_row = _yunet_face_row(detection)
        if face_row is None:
            return None, "identity_requires_yunet_landmarks"

        aligned = self._recognizer.alignCrop(frame, face_row)
        feature = self._recognizer.feature(aligned)
        embedding = np.asarray(feature, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(embedding))
        if norm <= 1e-6:
            return None, "empty_identity_embedding"
        return embedding / norm, None

    def enroll(
        self,
        user_id: str,
        display_name: str,
        frame: np.ndarray,
        detection: dict[str, Any],
    ) -> dict[str, Any]:
        embedding, reason = self.extract_embedding(frame, detection)
        if embedding is None:
            return {
                "status": "FAILED",
                "reason": reason,
                "userId": user_id,
                "displayName": display_name,
                "embeddingId": None,
            }

        self.store.upsert_user(user_id, display_name, active=True)
        embedding_id = self.store.add_embedding(user_id, embedding, self.model_name)
        return {
            "status": "ENROLLED",
            "userId": user_id,
            "displayName": display_name,
            "embeddingId": embedding_id,
            "modelName": self.model_name,
        }

    def match(self, frame: np.ndarray, detection: dict[str, Any]) -> dict[str, Any]:
        embedding, reason = self.extract_embedding(frame, detection)
        if embedding is None:
            status = "DISABLED" if reason == "identity_disabled" else "UNAVAILABLE"
            return _empty_identity(status, reason or "identity_unavailable")

        candidates = self.store.load_active_embeddings(self.model_name)
        if not candidates:
            return _empty_identity("NO_ENROLLED_USERS", "no_active_embeddings")

        best: dict[str, Any] | None = None
        best_score = -1.0
        for candidate in candidates:
            candidate_embedding = candidate["embedding"]
            candidate_norm = float(np.linalg.norm(candidate_embedding))
            if candidate_norm <= 1e-6:
                continue
            score = float(np.dot(embedding, candidate_embedding / candidate_norm))
            if score > best_score:
                best_score = score
                best = candidate

        if best is None:
            return _empty_identity("NO_MATCH", "no_usable_embeddings")
        if best_score < self.match_threshold:
            return {
                "status": "NO_MATCH",
                "matched": False,
                "userId": best["userId"],
                "displayName": best["displayName"],
                "score": round(best_score, 4),
                "reason": "identity_score_below_threshold",
            }

        return {
            "status": "MATCHED",
            "matched": True,
            "userId": best["userId"],
            "displayName": best["displayName"],
            "score": round(best_score, 4),
            "embeddingId": best["embeddingId"],
            "reason": "identity_matched",
        }
