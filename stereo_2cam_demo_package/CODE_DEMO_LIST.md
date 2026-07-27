# Packaged Demo Code

## Direct Two-Camera Demo

- `RUN_DEMO_2CAM.bat`: main launcher.
- `scripts/dual_ip_camera_tkinter.py`: two-camera viewer, save pair, auto-save, realtime SGBM heatmap.
- `scripts/dual_ip_camera_alignment_tkinter.py`: camera/rig alignment tool.
- `scripts/stereo_dataset_smoke.py`: dataset summary and SGBM/depth smoke runner.
- `research/stereo_matching/00_capture_pair.py`: CLI pair capture.

## Geometry / Sparse Liveness

- `research/stereo_matching/03_liveness_planar.py`: Homography residual / planarity test.
- `research/stereo_matching/13_temporal_average.py`: temporal averaging.
- `research/stereo_matching/15_measure_jitter.py`: MediaPipe landmark jitter measurement.
- `research/stereo_matching/16_real_pair.py`: real stereo pair experiment.
- `research/stereo_matching/17_epipolar_liveness.py`: H-vs-F epipolar liveness.

## Rig / Baseline / Geometry

- `research/stereo_matching/11_rig_sweep.py`
- `research/stereo_matching/12_visualize_rig.py`
- `research/stereo_matching/14_viz_distance_angle.py`
- `research/stereo_matching/18_operating_region.py`
- `research/stereo_matching/20_baseline_vs_noisefloor.py`
- `research/stereo_matching/30_rig_geometry_calculator.py`

## Dense / Deep Stereo

- `research/stereo_matching/25_dense_noise_floor.py`
- `research/stereo_matching/26_dense_diagnose.py`
- `research/stereo_matching/27_dense_fixed.py`
- `research/stereo_matching/28_dense_realistic.py`
- `research/stereo_matching/29_dense_liveness.py`
- `research/stereo_matching/31_deep_stereo_pipeline.py`
- `research/stereo_matching/32_pi_three_options_trial.py`
- `research/stereo_matching/33_make_stereo_method_visual.py`
- `research/stereo_matching/34_synthetic_spoof_benchmark.py`

## Documents

- `README_DEMO.md`
- `docs/android-ip-camera-demo.md`
- `docs/stereo-camera-algorithms-limitations-report.md`
- `output/pdf/stereo-camera-algorithms-limitations-report.pdf`
- `research/stereo_matching/README.md`
- `research/stereo_matching/docs/rig_geometry.md`
- `research/stereo_matching/docs/deep_stereo_pipeline.md`

