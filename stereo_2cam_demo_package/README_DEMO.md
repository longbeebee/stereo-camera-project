# Stereo 2-Camera Demo Package

This package is for demonstrating the **2-camera stereo depth / face relief**
research workflow. The main goal is to let someone run a live two-camera demo and
see:

- left/right camera streams running side by side;
- timestamp skew between paired frames (`dt_ms`);
- saving left/right image pairs with metadata;
- a realtime SGBM disparity heatmap;
- research scripts for rig geometry, H-vs-F geometry checks, SGBM, HITNet, and RAFT trials.

This package is a **research/demo package**. It is not the production Detect V4.4
attendance runtime.

## 1. Environment Requirements

Recommended environment:

- Windows 10/11.
- Python 3.10+.
- Two cameras:
  - two Android phones running an IP Camera app, or
  - two USB webcams connected to the PC.
- If using Android IP cameras, the PC and both phones must be on the same LAN/Wi-Fi.

Minimal dependencies are listed in:

```text
requirements-demo.txt
```

`RUN_DEMO_2CAM.bat` automatically runs:

```bat
python -m pip install -r requirements-demo.txt
```

Optional dependencies:

- `mediapipe`: required for face ROI, landmark, and H-vs-F scripts.
- `onnxruntime`: required for HITNet/RAFT ONNX deep stereo trials.
- Deep stereo ONNX models are not included in this package.

## 2. Quick Start

Extract the zip file, open the extracted folder, and run:

```bat
RUN_DEMO_2CAM.bat
```

When prompted:

```text
Enter LEFT camera URL/index [default 0]:
Enter RIGHT camera URL/index [default 1]:
```

Example with two USB webcams:

```text
LEFT  = 0
RIGHT = 1
```

Example with two Android IP cameras:

```text
LEFT  = http://192.168.1.21:8080/video
RIGHT = http://192.168.1.22:8080/video
```

The Tkinter viewer will open and start the realtime heatmap.

## 3. Package Structure

```text
stereo_2cam_demo_package/
|
|-- RUN_DEMO_2CAM.bat
|   Main launcher for the live two-camera demo.
|
|-- README_DEMO.md
|   This guide: setup, structure, workflow, and troubleshooting.
|
|-- CODE_DEMO_LIST.md
|   List of packaged demo/research scripts.
|
|-- requirements-demo.txt
|   Minimal Python dependencies for the live demo.
|
|-- scripts/
|   |-- dual_ip_camera_tkinter.py
|   |   Main demo viewer: opens two cameras, previews frames, measures dt_ms,
|   |   saves pairs, auto-saves datasets, and shows realtime SGBM heatmap.
|   |
|   |-- dual_ip_camera_alignment_tkinter.py
|   |   Alignment tool for adjusting the camera rig before serious capture.
|   |
|   |-- stereo_dataset_smoke.py
|       Reads saved dataset metadata, summarizes dt_ok/labels, and runs SGBM smoke tests.
|
|-- research/stereo_matching/
|   |-- 00_capture_pair.py
|   |   CLI tool for capturing left/right pairs.
|   |
|   |-- 03_liveness_planar.py
|   |   Homography residual / planarity test.
|   |
|   |-- 13_temporal_average.py
|   |   Temporal averaging experiment for reducing landmark jitter.
|   |
|   |-- 15_measure_jitter.py
|   |   Measures MediaPipe landmark jitter.
|   |
|   |-- 17_epipolar_liveness.py
|   |   H-vs-F epipolar liveness check.
|   |
|   |-- 30_rig_geometry_calculator.py
|   |   Calculator for baseline B, distance Z, toe-in, and face relief signal.
|   |
|   |-- 31_deep_stereo_pipeline.py
|   |   SGBM or ONNX deep stereo pipeline.
|   |
|   |-- 32_pi_three_options_trial.py
|   |   Compares SGBM, HITNet, and RAFT reference.
|   |
|   |-- 34_synthetic_spoof_benchmark.py
|       Synthetic spoof benchmark.
|
|-- docs/
|   |-- android-ip-camera-demo.md
|   |-- stereo-camera-algorithms-limitations-report.md
|
|-- output/pdf/
    |-- stereo-camera-algorithms-limitations-report.pdf
```

Not included:

- `models/`
- `logs/`
- `database/`
- `.env`
- old datasets or real-person images
- HITNet/RAFT ONNX model files

## 4. How The Main Demo Works

The main launcher runs:

```bat
python scripts\dual_ip_camera_tkinter.py --left "<LEFT>" --right "<RIGHT>" --target-fps 6 --start-heatmap
```

Runtime flow:

```text
LEFT camera stream  ----\
                         -> Tkinter viewer
RIGHT camera stream ----/

Tkinter viewer:
  -> reads frames from both cameras using OpenCV VideoCapture
  -> keeps a recent-frame buffer for each camera
  -> chooses the closest timestamp pair from the recent buffers
  -> computes dt_ms = |time_left - time_right|
  -> previews left/right frames
  -> runs StereoSGBM to generate a disparity heatmap
  -> Save Pair writes left/right images and metadata JSON
```

Meaning of `dt_ms`:

- Lower `dt_ms` means the two received frames are closer in PC-side time.
- `dt_ok=true` when `dt_ms <= Max dt ms`.
- With Android IP cameras over Wi-Fi, `dt_ms` is based on PC receive time, not true hardware sync.

Meaning of the heatmap:

- The heatmap is a **relative disparity preview**, not metric depth.
- It helps visualize whether the stereo pair has visible parallax.
- Reliable depth in millimeters requires stereo calibration and rectification.

## 5. Important Viewer Controls

- `Start`: start both cameras.
- `Stop`: stop both cameras.
- `Save Pair`: save the current left/right pair.
- `Auto Save`: save multiple pairs using burst and interval settings.
- `Auto only dt_ok`: only auto-save pairs with `dt_ok=true`.
- `Run SGBM`: run the SGBM smoke pipeline on the latest saved pair.
- `Start Heatmap`: start the realtime SGBM heatmap.
- `Stop Heatmap`: stop the realtime SGBM heatmap.
- `Save Heatmap`: save the currently displayed heatmap.
- `Open Data`: open the saved dataset folder.
- `Open Preview`: open the latest SGBM preview image.

## 6. Output After Save Pair

Saved pairs are written to:

```text
tmp/dual_ip_camera_dataset/<label>/
```

Each sample usually contains:

```text
left_*.jpg
right_*.jpg
*.json
```

The package also appends rows to:

```text
tmp/dual_ip_camera_dataset/metadata.jsonl
```

Typical metadata fields:

- `id`
- `label`
- `subject`
- `left`
- `right`
- `dt_ms`
- `dt_ok`
- `baseline_mm`
- `distance_mm`
- `left_shape`
- `right_shape`
- `sync_strategy`

## 7. Useful Demo Commands

### 7.1. Run the viewer directly with Python

```powershell
python scripts/dual_ip_camera_tkinter.py `
  --left "http://192.168.1.21:8080/video" `
  --right "http://192.168.1.22:8080/video" `
  --target-fps 6 `
  --start-heatmap
```

If the machine is slow:

```powershell
python scripts/dual_ip_camera_tkinter.py `
  --left "http://192.168.1.21:8080/video" `
  --right "http://192.168.1.22:8080/video" `
  --sgbm-preset Fast `
  --sgbm-fps 0.5 `
  --sgbm-width 320
```

### 7.2. Run the camera alignment tool

```powershell
python scripts/dual_ip_camera_alignment_tkinter.py `
  --left "http://192.168.1.21:8080/video" `
  --right "http://192.168.1.22:8080/video"
```

### 7.3. Summarize saved dataset

```powershell
python scripts/stereo_dataset_smoke.py --summary
```

### 7.4. Run SGBM smoke test on the latest pair

```powershell
python scripts/stereo_dataset_smoke.py --latest --backend sgbm --with-face
```

Dry run:

```powershell
python scripts/stereo_dataset_smoke.py --latest --backend sgbm --with-face --dry-run
```

### 7.5. Compute rig geometry

```powershell
python research/stereo_matching/30_rig_geometry_calculator.py --z 500 --baselines 80 100 120
```

### 7.6. Capture a pair from CLI

```powershell
python research/stereo_matching/00_capture_pair.py `
  --left "http://192.168.1.21:8080/video" `
  --right "http://192.168.1.22:8080/video" `
  --out research/stereo_matching/pairs_demo
```

## 8. Recommended Demo Script

1. Run `RUN_DEMO_2CAM.bat`.
2. Enter two camera URLs or indexes `0`, `1`.
3. Confirm both left/right previews are visible.
4. Place a face near the center of both views.
5. Observe:
   - `Latest dt`;
   - realtime SGBM heatmap;
   - camera status.
6. Enter a label, for example:
   - `real_face_normal`
   - `phone_screen`
   - `printed_photo`
7. Click `Save Pair` or `Auto Save`.
8. Run:

```powershell
python scripts/stereo_dataset_smoke.py --summary
```

9. Run:

```powershell
python scripts/stereo_dataset_smoke.py --latest --backend sgbm --with-face
```

10. Open the preview/report in `logs/stereo_trials/`.

## 9. Algorithm Explanation For Demo

### 9.1. Why two cameras?

A flat printed photo or screen can usually be explained by a single planar transform.
A real face has 3D relief: nose, cheeks, eyes, and mouth are at different depths.
Two cameras see different parallax across those regions.

### 9.2. What is an SGBM heatmap?

SGBM estimates horizontal displacement between the left and right images. This
displacement is called `disparity`. Closer regions generally have different
disparity than farther regions.

### 9.3. Why is this not reliable metric depth yet?

Reliable metric depth requires:

- a fixed camera rig;
- stereo calibration;
- rectification;
- low frame skew;
- consistent exposure/focus;
- real live/spoof data for threshold selection.

This package is for demonstration and dataset collection.

## 10. Troubleshooting

### Camera does not open

- Check that the IP camera URL works in a browser or VLC.
- Make sure PC and phones are on the same network.
- Reduce camera resolution/FPS in the phone app.
- If using USB webcams, try `0`, `1`, `2`.

### Image is rotated

Use the rotation selector in the viewer:

- `90 CW`
- `None`
- `90 CCW`
- `180`

### Heatmap is slow

Try:

```powershell
--sgbm-preset Fast --sgbm-fps 0.5 --sgbm-width 320
```

### `dt_ms` is high

- Reduce camera FPS.
- Move both phones closer to the router.
- Close background apps on the phones.
- Use 5GHz Wi-Fi if available.
- For serious dataset capture, prefer pairs with `dt_ok=true`.

### Face ROI does not work

Face ROI requires `mediapipe` and `models/face_landmarker.task`. If the model is not
available, use `Full frame SGBM` or `Center crop SGBM`.

### HITNet/RAFT does not run

Deep stereo scripts require separate ONNX model files under:

```text
models/deep_stereo/
```

The models are not included because they are large.

## 11. Current Limitations

- No hardware sync.
- Android/IP cameras can have network jitter.
- The heatmap is not metric depth.
- No stereo calibration is included.
- No production threshold has been selected.
- Not integrated into Detect V4.4 production runtime.
