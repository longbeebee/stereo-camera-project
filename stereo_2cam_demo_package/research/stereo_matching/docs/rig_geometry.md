# Rig Geometry For 2-Camera Face Relief

Status: design note for active research. This is not production behavior.

Current goal: set one fixed pair of cameras so their views cross at a controlled
working distance, then match the two views to recover the relative convex/concave
shape of the face for anti-spoofing.

## Key idea

A flat photo or screen is one plane. Two views of one plane can be explained by one
homography. A real face is not one plane: the nose, cheeks, eyes, and mouth have
different depths. After matching the two views, those depth differences should leave
a non-planar signal.

There are two possible measurements:

- Planarity test: fit one homography between the two views. Flat spoof should fit
  well; real face should leave structured residual.
- Relative depth reconstruction: calibrate/rectify the stereo pair and estimate a
  relative depth or disparity map across the face.

The second path is closer to "do loi lom cua khuon mat", but it requires better
correspondence than sparse face landmarks alone.

## Geometry

Definitions:

- `B`: baseline, distance between camera centers, in mm.
- `Z`: working distance from rig to face center, in mm.
- `D`: face relief to detect, for example nose-to-cheek depth, in mm.
- `f`: focal length in pixels.
- `sigma_d`: correspondence/disparity noise in pixels.

For a symmetric rig, put cameras at `-B/2` and `+B/2`, then aim both at the face
center `(0, Z)`.

Toe-in angle per camera:

```text
toe = atan((B / 2) / Z)
total convergence = 2 * toe
```

Approximate disparity at depth `Z`:

```text
disparity = f * B / Z
```

Approximate disparity signal caused by face relief `D`:

```text
relief_signal = f * B * (1 / (Z - D) - 1 / Z)
              ~= f * B * D / Z^2
```

Approximate depth uncertainty:

```text
sigma_Z ~= Z^2 / (f * B) * sigma_d
```

So the important product is not just angle. It is:

```text
B / Z
```

and the quality of the correspondence.

## Practical starting point

For an initial pilot:

- working distance `Z`: 450-550 mm
- baseline `B`: 80-120 mm
- target center distance: 500 mm
- toe-in per camera:
  - `B=80mm`, `Z=500mm` -> about 4.6 degrees per camera
  - `B=100mm`, `Z=500mm` -> about 5.7 degrees per camera
  - `B=120mm`, `Z=500mm` -> about 6.8 degrees per camera

Start with:

```text
B = 100mm
Z = 500mm
toe per camera ~= 5.7 degrees
total convergence ~= 11.4 degrees
```

This is a conservative physical rig: large enough to create measurable parallax,
small enough to avoid extreme side views and landmark self-occlusion.

Calculator examples at `Z=500mm`, `width=1280`, `HFOV=70deg`, `D=25mm`:

```text
dense-ish noise 0.5px, SNR target 6:
  B=80mm  -> toe/cam 4.6deg, relief signal ~7.7px, depth sigma ~1.7mm
  B=100mm -> toe/cam 5.7deg, relief signal ~9.6px, depth sigma ~1.4mm
  B=120mm -> toe/cam 6.8deg, relief signal ~11.5px, depth sigma ~1.1mm

sparse/noisy correspondence 2.0px, SNR target 6:
  required B is about 125mm at Z=500mm
```

Interpretation:

- `60-80mm` can be tested, but should be treated as dense-matching territory.
- `100-120mm` is the first practical pilot zone.
- `150mm` gives stronger signal, but increases occlusion and positioning demands.
- `200mm` is already aggressive for a face kiosk at 500mm because toe-in is above
  11 degrees per camera.

## Why not make the angle large?

Larger baseline or toe-in increases the depth signal, but it also increases:

- self-occlusion around nose/cheeks
- landmark mismatch between the two views
- different lighting/reflection per camera
- synchronization sensitivity if using two free-running USB cameras
- user positioning sensitivity

The goal is not maximum angle. The goal is enough parallax with stable matching.

## Dense vs sparse matching

Sparse landmark matching is easy, but the landmark locations can shift differently
between views. That can hide or fake the depth signal.

Dense/sub-pixel matching is harder, but it can use many face pixels and may work with
smaller baselines. This is why small commercial stereo modules can be plausible only
if the matching quality is good enough.

Research rule:

- Sparse landmark result is a first gate, not final proof.
- Dense matching or calibrated stereo should be the target for reconstructing face
  convexity/concavity.

## Immediate experiment plan

1. Build a rigid test mount with adjustable baseline around 80, 100, and 120 mm.
2. Aim both cameras to cross at `Z=500mm`.
3. Capture synchronized pairs for:
   - real face, neutral
   - real face, small head movement
   - printed photo
   - phone screen
   - laptop screen
4. Record exact baseline, toe angle, camera model, resolution, FPS, lighting, and
   distance.
5. Run:

```bash
py research/stereo_matching/30_rig_geometry_calculator.py --z 500 --baselines 80 100 120
py research/stereo_matching/00_capture_pair.py --left 0 --right 1 --out research/stereo_matching/pairs
```

6. Only after real pairs exist, tune thresholds. Do not use synthetic-only numbers as
   final anti-spoof thresholds.

