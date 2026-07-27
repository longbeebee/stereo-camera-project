# RGB + IR Attendance MVP

Laptop-first simulation of an IoT face attendance edge device using an RGB + active IR pipeline. It supports one webcam with simulated IR LED off/on frames, two camera/video inputs, local quality/liveness scoring, fusion decisions, optional mock cloud verification, and OpenCV preview.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Edge App

One webcam with Haar face detection and simulated active IR:

```bash
python -m edge.main --config configs/default.yaml
```

This simulates active IR by generating an `IR_off` and `IR_on` pair from the RGB frame.

One webcam with YuNet face detection:

```bash
python -m edge.main --config configs/yunet.yaml
```

The YuNet config uses `models/face_detection_yunet_2023mar.onnx`, detects on a `320x320` resized input, then scales the face box back to the original frame.
In preview, YuNet also draws 5 landmarks and shows the face confidence score.

Custom RGB source:

```bash
python -m edge.main --config configs/yunet.yaml --rgb 0
```

Two webcams:

```bash
python -m edge.main --config configs/default.yaml --rgb 0 --ir 1
```

With real IR hardware, configure `ir_led.enabled: true` and `ir_led.gpio_pin` on Raspberry Pi. The runtime captures:

```text
IR LED off -> IR_off frame
IR LED on  -> IR_on frame
IR_on - IR_off -> active IR delta score
```

Headless/no preview:

```bash
python -m edge.main --config configs/default.yaml --no-preview
```

Press `q` in the preview window to exit.

## Mock Cloud API

```bash
uvicorn cloud_mock.app:app --host 127.0.0.1 --port 8000
```

Set `cloud.enabled: true` in `configs/default.yaml` to let the edge app upload RGB/IR crops for `PASS` or `RETRY` local decisions.

## Pi 4 API for the iPhone camera simulator

Run the receiver on the Raspberry Pi:

```bash
python -m edge.api --host 0.0.0.0 --port 8080 --config configs/yunet.yaml
```

The iPhone app sends `multipart/form-data` to:

```text
POST /api/v1/camera/process
```

Required file fields are `rgb` and `ir_on`. An optional `ir_off` file enables
active-IR off/on delta scoring. Optional form fields are `request_id`,
`rgb_timestamp_ms`, and `ir_timestamp_ms`.

The response includes face detection, RGB quality metrics, IR liveness metrics,
frame synchronization, fusion decision, per-stage latency, guidance, identity
state, and attendance/cloud state.

For the TrueDepth iPhone simulator, use the implemented app contract:

```text
POST http://<PI_IP>:8080/iphone-frame
```

Send `rgb` as JPEG and optionally send `depth` as compact row-major little-endian
Float32 meters. When `depth` is present, `width`, `height`, and
`depth_format=float32_meters` are required. The server validates that the depth
payload is exactly `width * height * 4` bytes and returns face depth coverage,
median distance, p05/p95, estimated face relief, depth standard deviation,
liveness score, decision, processing latency, and input diagnostics.

For attendance, the TrueDepth flow uses a secure gate before identity matching:

```text
RGB + TrueDepth
-> face validation
-> depth liveness
-> temporal stable-live gate
-> SFace identity matching
-> SQLite attendance event
```

Embedding matching only runs when `secureGate.status=PASSED`. If the TrueDepth
liveness gate fails, identity is skipped and no attendance event is written.

The iPhone app can use the top-level `appResult` field for the user-facing
notification:

```json
{
  "appResult": {
    "status": "SUCCESS",
    "code": "ATTENDANCE_RECORDED",
    "title": "Attendance successful",
    "message": "Attendance recorded for Student 001.",
    "userId": "SV001",
    "displayName": "Student 001",
    "eventId": "...",
    "shouldContinueSending": false
  }
}
```

When liveness is still warming up, `appResult.status=PENDING` and
`shouldContinueSending=true`. When liveness passes but identity does not match,
`appResult.status=FAILED` with `shouldContinueSending=true`, so the app should
keep the recognition loop alive. The iPhone app should stop the capture/session
only when `appResult.status=SUCCESS`.

### Local attendance on Raspberry Pi

The attendance path is local-first and stores users, face embeddings, and events
in SQLite:

```text
data/attendance.sqlite3
```

The recommended Pi 4 identity model is OpenCV SFace int8 block-quantized:

```text
models/face_recognition_sface_2021dec_int8bq.onnx
```

If the SFace model is missing, the API still runs but `/health` reports
`identity.reason=identity_model_not_found`, enrollment fails, and attendance is
not recorded.

Enroll a user from a clear RGB face image:

```bash
curl -X POST http://<PI_IP>:8080/api/v1/users/enroll \
  -F user_id=SV001 \
  -F display_name="Student 001" \
  -F rgb=@student001.jpg
```

Inspect local users and attendance events:

```bash
curl http://<PI_IP>:8080/api/v1/users
curl http://<PI_IP>:8080/api/v1/attendance/events?limit=20
```

## Tests

```bash
python3 -m pytest
```

## Project Layout

```text
configs/default.yaml      Runtime thresholds, source settings, IR LED, identity, attendance
configs/yunet.yaml        Same runtime with OpenCV YuNet face detection
models/                   YuNet and optional SFace ONNX models
edge/                     Edge capture, scoring, identity, attendance, preview/API runtime
cloud_mock/app.py         FastAPI mock verification endpoint
tests/                    Synthetic unit tests, no camera required
docs/architecture.md      Architecture notes
```
