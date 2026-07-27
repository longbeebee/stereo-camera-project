# Stereo Matching Research

Status: active research, not production.

This workspace contains experiments for:

- left/right camera capture;
- landmark matching;
- homography residual checks;
- H-vs-F epipolar liveness;
- baseline/distance/toe-in sweeps;
- dense SGBM and deep stereo trials.

The production attendance runtime does not use these scripts directly.

## Before Production Integration

Record real evidence first:

- synchronized left/right captures from a fixed rig;
- camera calibration and rectification;
- dropped-frame, FPS, and jitter measurements;
- real/spoof separation on a small dataset;
- thresholds selected from real data, not synthetic-only runs.

