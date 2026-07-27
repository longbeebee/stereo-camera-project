# Deep Stereo Trial Pipeline

Status: experimental research runner.

The script `31_deep_stereo_pipeline.py` is a temporary pipeline for producing a
disparity/depth visualization from a stereo pair.

## What it does

Input:

- left image
- right image
- optional ROI or face ROI
- backend:
  - `onnx`: generic deep stereo ONNX model runner
  - `sgbm`: OpenCV fallback for checking IO/output before a deep model is ready

Output:

- `left.png`, `right.png`
- `disparity.npy`
- `depth_mm.npy`
- `disparity_color.png`
- `depth_color.png`
- `preview.png`
- `report.json`

## Smoke test without a deep model

```bash
py research/stereo_matching/31_deep_stereo_pipeline.py \
  --left C:/Users/ADMIN/Desktop/1.jpg \
  --right C:/Users/ADMIN/Desktop/2.jpg \
  --backend sgbm \
  --face-roi \
  --out logs/stereo_trials/sgbm_face
```

This only verifies the file flow. It does not prove depth quality, especially if the
pair is not a calibrated/rectified stereo pair.

## ONNX deep stereo mode

Put the model under `models/deep_stereo/` or another gitignored path, then run:

```bash
py research/stereo_matching/31_deep_stereo_pipeline.py \
  --left left_rectified.png \
  --right right_rectified.png \
  --backend onnx \
  --model models/deep_stereo/model.onnx \
  --model-width 640 \
  --model-height 384 \
  --onnx-layout auto \
  --baseline-mm 100 \
  --out logs/stereo_trials/deep_pair
```

Supported ONNX input layouts:

- `two-input`: one left tensor and one right tensor
- `concat-channel`: one tensor with channels `[left_rgb, right_rgb]`
- `concat-batch`: one tensor with left/right stacked in batch
- `auto`: choose based on model input count/shape

## RAFT-Stereo ONNX trial

Current local trial model:

- `models/deep_stereo/raft_stereo_384x1280_r4.onnx`
- source family: AXERA RAFT-Stereo ONNX export
- input tensors: `x1`, `x2`, shape `[1,3,384,1280]`
- preprocessing: RGB NCHW with raw pixel scale `0..255`
- output postprocess: `abs(output)`

Example command used for the current face pair:

```bash
py research/stereo_matching/31_deep_stereo_pipeline.py \
  --left C:/Users/ADMIN/Desktop/z8013654214273_40a20ebfe004a3c1dda9a2818585e80f.jpg \
  --right C:/Users/ADMIN/Desktop/z8013654222189_e074ca6cfd163619021ca0e4007a09c0.jpg \
  --backend onnx \
  --model models/deep_stereo/raft_stereo_384x1280_r4.onnx \
  --model-width 1280 \
  --model-height 384 \
  --onnx-layout two-input \
  --input-scale raw255 \
  --disparity-postprocess abs \
  --face-roi \
  --face-mask \
  --face-expand 0.08 \
  --baseline-mm 100 \
  --out logs/stereo_trials/zalo_pair_raft_r4_union_masked
```

The script can also try uncalibrated rectification from face landmarks:

```bash
py research/stereo_matching/31_deep_stereo_pipeline.py \
  --left left.jpg \
  --right right.jpg \
  --backend onnx \
  --model models/deep_stereo/raft_stereo_384x1280_r4.onnx \
  --model-width 1280 \
  --model-height 384 \
  --onnx-layout two-input \
  --input-scale raw255 \
  --disparity-postprocess abs \
  --rectify-landmarks \
  --face-roi \
  --face-mask \
  --out logs/stereo_trials/raft_rectified
```

For the current real pair, the non-rectified RAFT r4 output is visually cleaner.
The rectified run reduced landmark y error, but introduced heavy image warping and
gave a worse face depth visualization.

## Trust boundary

The depth map is not trustworthy unless the pair is:

- fixed baseline
- calibrated
- rectified
- synchronized
- similar exposure/focus

Deep stereo can make a visually nice map from a bad pair, but that map may be
geometrically wrong. Always record calibration and capture conditions with results.

For the current pair, treat the output as a relative face relief visualization only.
The millimeter depth values are not reliable yet because focal length, distortion,
camera poses, and metric rectification are not calibrated.

## Pi-oriented three-option trial

Use `32_pi_three_options_trial.py` to compare the three deployment directions on
the same pair:

```bash
py research/stereo_matching/32_pi_three_options_trial.py \
  --left C:/Users/ADMIN/Desktop/z8013654214273_40a20ebfe004a3c1dda9a2818585e80f.jpg \
  --right C:/Users/ADMIN/Desktop/z8013654222189_e074ca6cfd163619021ca0e4007a09c0.jpg \
  --out logs/stereo_trials/pi_three_options_script \
  --baseline-mm 100
```

Previous result on the real pair used RAFT r1 as the smaller deep candidate.
After adding HITNet ONNX support, the current v2 result is:

- SGBM/OpenCV runtime candidate:
  - current config: `max_disp=192`, `block_size=9`, `work_scale=0.5`
  - desktop elapsed: about 1.08 s for this still-image subprocess run
  - face valid disparity ratio: about 0.36
  - still sparse/noisy, but much better than the first SGBM run
- lightweight deep candidate (`hitnet/eth3d/saved_model_240x320/model_float32.onnx`):
  - input: grayscale stereo pair, `[1,2,240,320]`, pixel scale `0..1`
  - desktop elapsed: about 1.57 s
  - face valid disparity ratio: about 0.53
  - visually close to the RAFT reference and much more Pi-relevant than RAFT r4
- deep reference (`raft_stereo_384x1280_r4.onnx`):
  - desktop elapsed: about 3.56 s
  - face valid disparity ratio: about 0.53
  - visually best current relative relief map, but too heavy to assume Pi runtime
- hybrid score:
  - optimized SGBM vs RAFT rough normalized correlation: about 0.80
  - use SGBM or HITNet on Pi for runtime scoring
  - use RAFT reference offline to develop/debug thresholds and label quality

Conclusion for Pi 4: HITNet is now the best lightweight deep candidate to test on
the actual Pi. Keep optimized SGBM as the fallback/hybrid baseline, and keep RAFT
r4 as an offline reference only. Do not try to ship the full RAFT reference model
as the first Pi runtime.

