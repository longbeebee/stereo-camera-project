# Stereo Camera Algorithms And Current Limitations

## Goal

The stereo research branch tries to estimate relative face depth from two cameras.
The goal is to separate:

- real 3D faces with natural relief;
- flat spoof media such as printed photos and phone/laptop screens;
- mildly curved spoof surfaces.

This is research/demo work and is not integrated into the production Detect V4.4
runtime.

## Algorithm Directions

### Homography / Planarity Test

If the target is a plane, the right view can be explained from the left view by a
single Homography matrix `H`.

Pros:

- fast;
- light enough for Raspberry Pi 4;
- useful as an early gate.

Limitations:

- MediaPipe landmarks are semantic points, not perfect physical correspondences;
- small baseline or weak parallax can make a real face look too planar;
- curved spoof surfaces can produce residuals that mimic weak 3D structure;
- motion or camera desync can create false residuals.

### H-vs-F Epipolar Liveness

The current geometric idea is:

```text
If H fits well -> likely flat spoof
If H fails and F fits well -> likely 3D candidate
If both fail -> inconclusive
```

This order is important because Fundamental matrix `F` can be degenerate on planar
scenes. H must be checked first.

### Sparse Landmark Matching

Landmarks are lightweight and easy to debug, but they should be treated as a fast
gate only. They are not a final proof of 3D liveness.

### OpenCV StereoSGBM

SGBM is a CPU-friendly dense stereo baseline. It is useful for preview heatmaps and
fallback experiments. However, it depends heavily on calibration and rectification.
On unrectified pairs, disparity can be sparse and noisy.

### HITNet Lightweight Deep Stereo

HITNet is the strongest lightweight deep candidate currently considered for Pi-like
deployment. It can produce smoother disparity than SGBM, but it has not been
verified on Raspberry Pi 4 in this package.

### RAFT-Stereo

RAFT is a heavy reference model. It is useful offline for comparison and debugging,
but it is not the first runtime candidate for Raspberry Pi 4 CPU.

## Main Limitations

- no metric stereo calibration included;
- no guaranteed hardware synchronization;
- Android/IP cameras can have network jitter;
- no production threshold has been selected;
- no Pi 4 runtime benchmark is included;
- heatmap output is relative disparity, not reliable depth in millimeters.

## Recommended Research Flow

```text
Capture two frames
-> undistort + rectify
-> run landmark fast gate
-> if needed, run SGBM/HITNet on face ROI
-> compute center-edge disparity and plane residual
-> validate thresholds using real live/spoof data
```

