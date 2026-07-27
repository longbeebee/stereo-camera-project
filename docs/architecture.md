# Architecture

The MVP simulates the Raspberry Pi edge flow on a laptop and uses active IR rule-based liveness:

```text
RGB source -> face detection -> RGB quality scoring -> fusion decision
IR source or simulated IR:
  IR LED off -> IR_off
  IR LED on  -> IR_on
  IR_on - IR_off -> active IR liveness scoring -> fusion decision
```

The runtime keeps the detector and scoring modules independent. `configs/default.yaml` uses Haar Cascade, while `configs/yunet.yaml` uses OpenCV YuNet through `cv2.FaceDetectorYN`.

YuNet path:

```text
RGB frame
-> resize to 320x320 for detection
-> YuNet ONNX detector
-> scale face box back to source frame
-> RGB quality / IR ROI / active IR liveness
```

## Decision Inputs

- RGB quality: sharpness, brightness, and face-size score.
- IR liveness: active IR delta, RGB/IR box alignment, IR texture, and IR brightness.
- Sync score: timestamp proximity between RGB and IR frames.

The fusion engine returns `PASS`, `RETRY`, or `REJECT`. Optional cloud upload only happens for `PASS` and `RETRY`, and network failures are logged without crashing the edge loop.

On Raspberry Pi, the recommended setup is an RGB camera, a NoIR/IR camera, and an 850nm IR LED controlled through GPIO. The detector should primarily find the face on RGB; IR scoring can use the RGB ROI as fallback because IR images often have lower contrast than RGB.
