from __future__ import annotations

import sqlite3
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from edge.utils import now_ms


def _connect(db_path: str) -> sqlite3.Connection:
    path = Path(db_path)
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def _embedding_to_blob(embedding: np.ndarray) -> bytes:
    return np.asarray(embedding, dtype="<f4").reshape(-1).tobytes()


def _blob_to_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4").astype(np.float32)


class AttendanceStore:
    def __init__(self, db_path: str, cooldown_seconds: int = 60):
        self.db_path = db_path
        self.cooldown_ms = int(cooldown_seconds) * 1000
        self.ensure_schema()

    def ensure_schema(self) -> None:
        with _connect(self.db_path) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at_ms INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS face_embeddings (
                    embedding_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at_ms INTEGER NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(user_id)
                );

                CREATE TABLE IF NOT EXISTS attendance_events (
                    event_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    identity_score REAL,
                    capture_score REAL,
                    liveness_score REAL,
                    reason TEXT,
                    sync_status TEXT NOT NULL DEFAULT 'LOCAL_ONLY',
                    created_at_ms INTEGER NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(user_id)
                );
                """
            )

    def upsert_user(self, user_id: str, display_name: str, active: bool = True) -> dict[str, Any]:
        timestamp_ms = now_ms()
        with _connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO users(user_id, display_name, active, created_at_ms)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    active = excluded.active
                """,
                (user_id, display_name, 1 if active else 0, timestamp_ms),
            )
        return {
            "userId": user_id,
            "displayName": display_name,
            "active": active,
        }

    def add_embedding(self, user_id: str, embedding: np.ndarray, model_name: str) -> str:
        embedding_id = str(uuid.uuid4())
        with _connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO face_embeddings(embedding_id, user_id, model_name, embedding, created_at_ms)
                VALUES (?, ?, ?, ?, ?)
                """,
                (embedding_id, user_id, model_name, _embedding_to_blob(embedding), now_ms()),
            )
        return embedding_id

    def load_active_embeddings(self, model_name: str) -> list[dict[str, Any]]:
        with _connect(self.db_path) as connection:
            rows = connection.execute(
                """
                SELECT
                    u.user_id,
                    u.display_name,
                    e.embedding_id,
                    e.embedding
                FROM users u
                JOIN face_embeddings e ON e.user_id = u.user_id
                WHERE u.active = 1 AND e.model_name = ?
                """,
                (model_name,),
            ).fetchall()
        return [
            {
                "userId": row["user_id"],
                "displayName": row["display_name"],
                "embeddingId": row["embedding_id"],
                "embedding": _blob_to_embedding(row["embedding"]),
            }
            for row in rows
        ]

    def list_users(self) -> list[dict[str, Any]]:
        with _connect(self.db_path) as connection:
            rows = connection.execute(
                """
                SELECT
                    u.user_id,
                    u.display_name,
                    u.active,
                    u.created_at_ms,
                    COUNT(e.embedding_id) AS embedding_count
                FROM users u
                LEFT JOIN face_embeddings e ON e.user_id = u.user_id
                GROUP BY u.user_id
                ORDER BY u.display_name
                """
            ).fetchall()
        return [
            {
                "userId": row["user_id"],
                "displayName": row["display_name"],
                "active": bool(row["active"]),
                "createdAtMs": row["created_at_ms"],
                "embeddingCount": row["embedding_count"],
            }
            for row in rows
        ]

    def record_attendance(
        self,
        user_id: str,
        device_id: str,
        identity_score: float,
        capture_score: float,
        liveness_score: float,
        reason: str = "identity_matched",
    ) -> dict[str, Any]:
        timestamp_ms = now_ms()
        with _connect(self.db_path) as connection:
            previous = connection.execute(
                """
                SELECT event_id, created_at_ms
                FROM attendance_events
                WHERE user_id = ?
                ORDER BY created_at_ms DESC
                LIMIT 1
                """,
                (user_id,),
            ).fetchone()
            if previous is not None and timestamp_ms - int(previous["created_at_ms"]) < self.cooldown_ms:
                return {
                    "status": "SKIPPED",
                    "reason": "cooldown_active",
                    "eventId": previous["event_id"],
                    "cooldownSeconds": int(self.cooldown_ms / 1000),
                }

            event_id = str(uuid.uuid4())
            connection.execute(
                """
                INSERT INTO attendance_events(
                    event_id,
                    user_id,
                    device_id,
                    decision,
                    identity_score,
                    capture_score,
                    liveness_score,
                    reason,
                    created_at_ms
                )
                VALUES (?, ?, ?, 'CHECK_IN_ACCEPTED', ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    user_id,
                    device_id,
                    float(identity_score),
                    float(capture_score),
                    float(liveness_score),
                    reason,
                    timestamp_ms,
                ),
            )
        return {
            "status": "RECORDED",
            "eventId": event_id,
            "userId": user_id,
            "deviceId": device_id,
            "createdAtMs": timestamp_ms,
            "syncStatus": "LOCAL_ONLY",
        }

    def list_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with _connect(self.db_path) as connection:
            rows = connection.execute(
                """
                SELECT
                    e.event_id,
                    e.user_id,
                    u.display_name,
                    e.device_id,
                    e.decision,
                    e.identity_score,
                    e.capture_score,
                    e.liveness_score,
                    e.reason,
                    e.sync_status,
                    e.created_at_ms
                FROM attendance_events e
                LEFT JOIN users u ON u.user_id = e.user_id
                ORDER BY e.created_at_ms DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [
            {
                "eventId": row["event_id"],
                "userId": row["user_id"],
                "displayName": row["display_name"],
                "deviceId": row["device_id"],
                "decision": row["decision"],
                "identityScore": row["identity_score"],
                "captureScore": row["capture_score"],
                "livenessScore": row["liveness_score"],
                "reason": row["reason"],
                "syncStatus": row["sync_status"],
                "createdAtMs": row["created_at_ms"],
            }
            for row in rows
        ]
