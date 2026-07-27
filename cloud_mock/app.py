from __future__ import annotations

from fastapi import FastAPI, File, Form, UploadFile


app = FastAPI(title="RGB + IR Attendance Mock Cloud")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/verify")
async def verify(device_id: str = Form(...), files: list[UploadFile] = File(...)) -> dict:
    if len(files) < 2:
        return {
            "verified": False,
            "identityScore": 0.0,
            "livenessScore": 0.0,
            "spoofRisk": 1.0,
            "decision": "CHECK_IN_REJECTED",
            "reason": "missing_rgb_or_ir_file",
        }

    total_size = 0
    for upload in files:
        content = await upload.read()
        total_size += len(content)

    if total_size == 0:
        return {
            "verified": False,
            "identityScore": 0.0,
            "livenessScore": 0.0,
            "spoofRisk": 1.0,
            "decision": "CHECK_IN_REJECTED",
            "reason": "empty_files",
        }

    return {
        "verified": True,
        "deviceId": device_id,
        "identityScore": 0.78,
        "livenessScore": 0.72,
        "spoofRisk": 0.15,
        "decision": "CHECK_IN_ACCEPTED",
    }
