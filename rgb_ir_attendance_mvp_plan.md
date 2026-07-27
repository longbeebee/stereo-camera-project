# MVP Implementation Plan: RGB + IR Face Attendance Edge Simulation

## 1. Goal

Build an MVP simulation for an IoT face attendance device using an **RGB + IR camera pipeline**.

The MVP should run on a laptop first and simulate the intended Raspberry Pi 4 edge behavior.

The system should:

1. Capture RGB frames from a webcam or video file.
2. Capture IR frames from a second webcam/video file, or generate fake IR frames from RGB for simulation.
3. Detect face candidates.
4. Evaluate RGB frame quality.
5. Evaluate IR liveness/security signals.
6. Fuse RGB and IR scores.
7. Produce a local decision: `PASS`, `RETRY`, or `REJECT`.
8. Optionally send selected RGB + IR frame pairs to a mock cloud verification API.
9. Log results for debugging and later optimization.

This MVP does **not** need to implement production-grade face recognition or real anti-spoofing yet. The main goal is to validate the architecture and pipeline.

---

## 2. Target Architecture

```text
RGB Camera / Video
      |
      v
RGB Frame Capture
      |
      v
Face Detection
      |
      v
RGB Quality Scoring
      |
      v
RGB Face Crop
      |
      v
Fusion Decision Engine
      ^
      |
IR Liveness Scoring
      ^
      |
IR Face ROI
      ^
      |
IR Camera / Fake IR / Video
```

Optional cloud flow:

```text
Edge MVP
  |
  | selected RGB + IR crops
  v
Mock Cloud API
  |
  | identityScore, livenessScore, spoofRisk
  v
Edge Final Decision
```

---

## 3. MVP Scope

### In Scope

- Python implementation.
- OpenCV-based camera/video capture.
- Support three input modes:
  - Single webcam with fake IR generation.
  - Two webcams: RGB + simulated IR.
  - Two video files: RGB video + IR video.
- Face detection using Haar Cascade for quick prototype.
- Code structure that allows replacing Haar Cascade with OpenCV YuNet later.
- RGB quality scoring:
  - Face size.
  - Sharpness.
  - Brightness.
- IR liveness scoring:
  - IR face presence.
  - RGB/IR face alignment.
  - IR texture score.
  - IR brightness score.
- Fusion decision:
  - Combine RGB quality + IR liveness + sync score.
- Real-time preview window:
  - Left side: RGB.
  - Right side: IR or fake IR.
  - Overlay scores and decision.
- Configurable thresholds.
- Basic logging.
- Optional mock cloud API using FastAPI.

### Out of Scope for MVP

- Real face identity recognition.
- Real anti-spoofing model.
- Real IR hardware integration.
- Raspberry Pi deployment scripts.
- Production cloud API.
- User management.
- Attendance database.
- Mobile notification.
- Device certificate security.

---

## 4. Recommended Project Structure

```text
rgb-ir-attendance-mvp/
├── README.md
├── requirements.txt
├── configs/
│   └── default.yaml
├── edge/
│   ├── __init__.py
│   ├── main.py
│   ├── capture.py
│   ├── fake_ir.py
│   ├── face_detector.py
│   ├── quality.py
│   ├── liveness.py
│   ├── fusion.py
│   ├── visualization.py
│   └── utils.py
├── cloud_mock/
│   ├── __init__.py
│   └── app.py
├── tests/
│   ├── test_quality.py
│   ├── test_liveness.py
│   └── test_fusion.py
└── docs/
    └── architecture.md
```

---

## 5. Dependencies

Create `requirements.txt`:

```txt
opencv-python
numpy
pyyaml
requests
fastapi
uvicorn
python-multipart
pytest
```

Install:

```bash
pip install -r requirements.txt
```

---

## 6. Configuration

Create `configs/default.yaml`:

```yaml
device:
  id: "edge-rgb-ir-demo-001"

input:
  rgb_source: "0"
  ir_source: null
  use_fake_ir: true
  width: 640
  height: 480
  fps: 15

face_detection:
  backend: "haar"
  min_face_size: 80
  detection_interval_ms: 200

quality:
  min_brightness: 50
  max_brightness: 210
  sharpness_reference: 150.0
  target_face_area_ratio: 0.05

ir_liveness:
  min_brightness: 40
  max_brightness: 220
  texture_reference: 35.0
  max_alignment_distance_px: 120.0

fusion:
  rgb_quality_weight: 0.45
  ir_liveness_weight: 0.40
  sync_weight: 0.15
  pass_threshold: 0.70
  retry_threshold: 0.50
  min_ir_liveness_for_pass: 0.60

cloud:
  enabled: false
  verify_url: "http://127.0.0.1:8000/verify"
  upload_best_pairs: 3
  timeout_seconds: 10

runtime:
  show_preview: true
  log_interval_seconds: 1
```

---

## 7. Implementation Tasks for Codex

### Task 1: Bootstrap Project

Create the project structure.

Files to create:

```text
README.md
requirements.txt
configs/default.yaml
edge/main.py
edge/capture.py
edge/fake_ir.py
edge/face_detector.py
edge/quality.py
edge/liveness.py
edge/fusion.py
edge/visualization.py
edge/utils.py
cloud_mock/app.py
tests/test_quality.py
tests/test_liveness.py
tests/test_fusion.py
```

Acceptance criteria:

- Project imports successfully.
- `python -m edge.main --config configs/default.yaml` starts the application.
- Missing camera or config errors are handled clearly.

---

### Task 2: Implement Config Loader

File: `edge/utils.py`

Requirements:

- Load YAML config.
- Convert camera source strings into `int` when possible.
- Provide helper functions:
  - `load_config(path: str) -> dict`
  - `parse_video_source(value) -> int | str | None`
  - `now_ms() -> int`

Acceptance criteria:

- Config loads from `configs/default.yaml`.
- `rgb_source: "0"` becomes camera index `0`.
- `ir_source: null` is handled as `None`.

---

### Task 3: Implement Capture Module

File: `edge/capture.py`

Requirements:

- Implement `VideoSource` class.
- Support:
  - Webcam index.
  - Video file path.
  - Stream URL.
- Set width, height, and FPS.
- Return frames with timestamps.

Suggested interface:

```python
class VideoSource:
    def __init__(self, source, width: int, height: int, fps: int):
        ...

    def read(self):
        # returns: success: bool, frame: np.ndarray | None, timestamp_ms: int
        ...

    def release(self):
        ...
```

Acceptance criteria:

- Can open webcam index `0`.
- Can open video file path.
- Handles failed reads without crashing.
- Releases camera on exit.

---

### Task 4: Implement Fake IR Generator

File: `edge/fake_ir.py`

Requirements:

- Convert RGB frame into fake IR-like frame.
- Use grayscale, CLAHE contrast, and light blur.
- Return BGR image for visualization compatibility.

Suggested function:

```python
def create_fake_ir(rgb_frame: np.ndarray) -> np.ndarray:
    ...
```

Acceptance criteria:

- Output has same width/height as RGB.
- Output has 3 channels.
- Can be displayed side-by-side with RGB.

---

### Task 5: Implement Face Detector

File: `edge/face_detector.py`

Requirements:

- Implement simple Haar Cascade detector first.
- Return the largest face.
- Keep the class extensible for YuNet later.

Suggested interface:

```python
class FaceDetector:
    def __init__(self, backend: str = "haar", min_face_size: int = 80):
        ...

    def detect_largest(self, frame: np.ndarray):
        # returns: (x, y, w, h) or None
        ...
```

Acceptance criteria:

- Detects a face from webcam in normal lighting.
- Returns `None` when no face is found.
- Does not crash on empty frame.

Future extension:

```text
backend: "yunet"
```

---

### Task 6: Implement RGB Quality Scoring

File: `edge/quality.py`

Requirements:

Compute:

1. Sharpness score using Laplacian variance.
2. Brightness score using grayscale mean.
3. Face size score using face area / frame area.
4. Final RGB quality score.

Suggested functions:

```python
def crop_roi(frame, box):
    ...

def calc_sharpness(frame, box) -> float:
    ...

def calc_brightness(frame, box) -> float:
    ...

def calc_face_size_score(box, frame_shape, target_ratio: float) -> float:
    ...

def calc_rgb_quality(frame, box, config: dict) -> dict:
    ...
```

Return example:

```python
{
    "sharpness": 120.5,
    "brightness": 135.2,
    "face_size_score": 0.88,
    "sharpness_score": 0.80,
    "brightness_score": 1.0,
    "rgb_quality": 0.86
}
```

Acceptance criteria:

- Good face frame produces higher score than blurry/dark frame.
- Output values are bounded where appropriate.
- Unit tests cover bright, dark, and blurry inputs.

---

### Task 7: Implement IR Liveness Scoring

File: `edge/liveness.py`

Requirements:

Compute:

1. RGB/IR alignment score.
2. IR texture score.
3. IR brightness score.
4. Final IR liveness score.

Suggested functions:

```python
def calc_box_alignment_score(rgb_box, ir_box, max_distance_px: float) -> float:
    ...

def calc_ir_texture_score(ir_frame, ir_box, texture_reference: float) -> float:
    ...

def calc_ir_liveness(ir_frame, rgb_box, ir_box, config: dict) -> dict:
    ...
```

Return example:

```python
{
    "alignment_score": 0.92,
    "texture_score": 0.74,
    "brightness_score": 1.0,
    "ir_liveness": 0.84
}
```

Acceptance criteria:

- IR face box close to RGB face box produces high alignment score.
- Very distant boxes produce low alignment score.
- Flat IR image produces low texture score.
- Unit tests cover alignment and texture.

---

### Task 8: Implement Fusion Decision

File: `edge/fusion.py`

Requirements:

Combine:

```text
rgb_quality
ir_liveness
sync_score
```

Decision logic:

```text
if final_score >= pass_threshold and ir_liveness >= min_ir_liveness_for_pass:
    PASS
elif final_score >= retry_threshold:
    RETRY
else:
    REJECT
```

Suggested interface:

```python
def make_decision(rgb_quality: float, ir_liveness: float, sync_score: float, config: dict) -> dict:
    ...
```

Return example:

```python
{
    "final_score": 0.78,
    "decision": "PASS",
    "reason": "score_passed"
}
```

Acceptance criteria:

- High RGB + high IR returns `PASS`.
- High RGB + low IR does not return `PASS`.
- Medium score returns `RETRY`.
- Low score returns `REJECT`.

---

### Task 9: Implement Visualization

File: `edge/visualization.py`

Requirements:

- Draw face boxes.
- Draw RGB quality.
- Draw IR liveness.
- Draw final decision.
- Show side-by-side RGB and IR frames.

Suggested functions:

```python
def draw_face_box(frame, box, label, color):
    ...

def build_preview(rgb_frame, ir_frame, rgb_box, ir_box, scores) -> np.ndarray:
    ...
```

Acceptance criteria:

- Preview shows RGB on the left and IR on the right.
- Decision text appears at top.
- Pressing `q` exits the app.

---

### Task 10: Implement Main Edge Runtime

File: `edge/main.py`

Requirements:

- Parse `--config`.
- Load config.
- Open RGB source.
- Open IR source if configured.
- Use fake IR if `ir_source` is null.
- Read frames continuously.
- Detect face on RGB and IR.
- Calculate RGB quality.
- Calculate IR liveness.
- Calculate fusion decision.
- Visualize result.
- Print periodic logs.

Suggested command:

```bash
python -m edge.main --config configs/default.yaml
```

Acceptance criteria:

- Runs with one webcam and fake IR.
- Runs with two webcams if available.
- Handles no-face case.
- Handles RGB face but no IR face case.
- Cleanly exits on `q` or Ctrl+C.

---

### Task 11: Implement Mock Cloud API

File: `cloud_mock/app.py`

Requirements:

- FastAPI endpoint: `POST /verify`
- Accept:
  - `device_id`
  - `files[]`
- Return mock response:

```json
{
  "verified": true,
  "identityScore": 0.78,
  "livenessScore": 0.72,
  "spoofRisk": 0.15,
  "decision": "CHECK_IN_ACCEPTED"
}
```

Suggested command:

```bash
uvicorn cloud_mock.app:app --host 127.0.0.1 --port 8000
```

Acceptance criteria:

- Endpoint accepts multipart images.
- Response is JSON.
- Invalid/missing files return safe failure.

---

### Task 12: Optional Cloud Upload from Edge

Add optional cloud upload to `edge/main.py`.

Requirements:

- If `cloud.enabled = true`, upload selected RGB + IR crops.
- Only upload when local decision is `PASS` or `RETRY`.
- Compress crops to JPEG quality 85.
- Respect cloud timeout.
- Handle network errors gracefully.

Acceptance criteria:

- Edge can call mock cloud.
- Network failure does not crash app.
- Logs show cloud response.

---

### Task 13: Add Unit Tests

Use `pytest`.

Tests:

```text
tests/test_quality.py
tests/test_liveness.py
tests/test_fusion.py
```

Acceptance criteria:

- `pytest` passes.
- Test core functions without requiring camera.
- Use synthetic NumPy images.

Suggested tests:

1. Bright image returns valid brightness score.
2. Dark image returns low brightness score.
3. Aligned boxes return high alignment score.
4. Distant boxes return low alignment score.
5. Fusion high/high returns `PASS`.
6. Fusion high/low returns `RETRY` or `REJECT`, not `PASS`.

---

## 8. Runtime Commands

### Run with one webcam and fake IR

```bash
python -m edge.main --config configs/default.yaml
```

### Run with custom RGB source

```bash
python -m edge.main --config configs/default.yaml --rgb 0
```

### Run with two webcams

```bash
python -m edge.main --config configs/default.yaml --rgb 0 --ir 1
```

### Run mock cloud

```bash
uvicorn cloud_mock.app:app --host 127.0.0.1 --port 8000
```

### Run tests

```bash
pytest
```

---

## 9. Performance Targets

Laptop simulation target:

```text
Resolution: 640x480
Preview FPS: 10-30 FPS depending on laptop
Detection FPS: 3-5 FPS
Decision latency: real-time preview
```

Raspberry Pi 4 target later:

```text
RGB capture: 640x480 @ 15 FPS
IR capture: 640x480 @ 15 FPS
Face detection: 3-5 FPS
IR liveness check: 3-5 FPS
Decision latency: 1.5-3.5 seconds
CPU average: 55-80%
RAM: 900MB-1.6GB
```

---

## 10. Threshold Defaults

Initial thresholds:

```text
RGB face min size: 80px
RGB brightness: 50-210
IR brightness: 40-220
Sharpness reference: 150
IR texture reference: 35
Alignment max distance: 120px
PASS threshold: 0.70
RETRY threshold: 0.50
Minimum IR liveness for PASS: 0.60
```

These values are only starting points. They must be tuned using real RGB + IR test data.

---

## 11. Future Upgrade Path

### Stage 1: Current MVP

```text
Haar Cascade
Fake IR / 2 webcam
Rule-based scoring
Local fusion decision
Mock cloud
```

### Stage 2: Better Edge Detection

Replace Haar Cascade with:

```text
OpenCV YuNet
```

### Stage 3: Add Local Identity Recognition

Add:

```text
OpenCV SFace
or MobileFaceNet int8 TFLite
SQLite user embeddings
Cosine similarity
```

### Stage 4: Real RGB + IR Hardware

On Raspberry Pi:

```text
RGB camera
NoIR camera
IR LED 850nm
Frame timestamp pairing
systemd service
SQLite event queue
```

### Stage 5: Real Cloud Security

Cloud should support:

```text
Face verification
RGB/IR consistency
Anti-spoofing model
Audit logs
Attendance event storage
Notification service
```

---

## 12. Definition of Done

The MVP is considered complete when:

1. The app runs on a laptop with one webcam and fake IR.
2. The app runs with two camera/video inputs.
3. It displays RGB and IR frames side by side.
4. It detects a face.
5. It calculates RGB quality score.
6. It calculates IR liveness score.
7. It produces `PASS`, `RETRY`, or `REJECT`.
8. It can optionally call a mock cloud API.
9. It includes unit tests for quality, liveness, and fusion logic.
10. The code is modular enough to replace Haar Cascade with YuNet later.
