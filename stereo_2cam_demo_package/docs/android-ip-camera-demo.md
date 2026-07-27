# Two Android IP Camera Demo

Goal: use two Android phones as left/right cameras over Wi-Fi. This is a demo and
dataset capture path for stereo research. It is not the production attendance scan
runtime.

## Setup

1. Put the PC and both Android phones on the same LAN/Wi-Fi.
2. Install an Android app that exposes an MJPEG/HTTP or RTSP stream.
3. Give both phones stable IP addresses.
4. Recommended settings: 640x480 or 1280x720, 10-15 FPS, fixed focus if available.

## Quick Viewer

```powershell
python scripts/dual_ip_camera_tkinter.py `
  --left "http://192.168.1.21:8080/video" `
  --right "http://192.168.1.22:8080/video"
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

## Dataset Check

```powershell
python scripts/stereo_dataset_smoke.py --summary
python scripts/stereo_dataset_smoke.py --latest --backend sgbm --with-face
```

## Rig Notes

- Start with 80-120 mm camera baseline.
- Place the face around 450-700 mm away.
- Keep both phones stable and prevent screen rotation.
- Wireless cameras are not hardware-synchronized; use this path for demo and
  static-pair capture, not final metric depth validation.

