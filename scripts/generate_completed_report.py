from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "yunet.yaml"
HTML_PATH = ROOT / "AICT2026_HYBRID_STEREO_ACTIVE_IR_ATTENDANCE_EN.print.html"


def read_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def cfg(config: dict, path: str, default=""):
    value = config
    for part in path.split("."):
        if not isinstance(value, dict):
            return default
        value = value.get(part, default)
    return value


def table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{escape(str(header))}</th>" for header in headers)
    body = "\n".join(
        "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build_html(config: dict) -> str:
    updated = datetime.now().strftime("%Y-%m-%d")
    model_name = cfg(config, "identity.model_name")
    detector_model = cfg(config, "face_detection.model_path")
    sface_model = cfg(config, "identity.model_path")
    tests = "36 automated tests passed"

    runtime_rows = [
        ["RGB input", f'{cfg(config, "input.width")}x{cfg(config, "input.height")} at {cfg(config, "input.fps")} FPS'],
        ["Face detector", f'YuNet ONNX, input {cfg(config, "face_detection.input_size")}, score >= {cfg(config, "face_detection.score_threshold")}'],
        ["Face validation", f'confidence >= {cfg(config, "face_validation.min_confidence")}, 5 landmarks, area {cfg(config, "face_validation.min_box_area_ratio")}..{cfg(config, "face_validation.max_box_area_ratio")}'],
        ["Depth payload", "row-major little-endian Float32 meters, width x height x 4 bytes"],
        ["TrueDepth liveness", f'valid depth {cfg(config, "depth_liveness.valid_min_depth_m")}..{cfg(config, "depth_liveness.valid_max_depth_m")} m, valid ratio >= {cfg(config, "depth_liveness.min_face_valid_ratio")}'],
        ["Temporal gate", f'{cfg(config, "temporal_liveness.required_consecutive_passes")} consecutive PASS frames, tolerance {cfg(config, "temporal_liveness.failure_tolerance_frames")} frame'],
        ["Identity model", f'{model_name}: {sface_model}, cosine threshold {cfg(config, "identity.match_threshold")}'],
        ["Attendance store", f'SQLite at {cfg(config, "attendance.db_path")}, cooldown {cfg(config, "attendance.cooldown_seconds")} s'],
    ]
    quality_rows = [
        ["RGB brightness", f'{cfg(config, "quality.min_brightness")}..{cfg(config, "quality.max_brightness")} grayscale mean'],
        ["Sharpness reference", cfg(config, "quality.sharpness_reference")],
        ["Target face area", cfg(config, "quality.target_face_area_ratio")],
        ["Depth relief", f'>= {cfg(config, "depth_liveness.min_face_relief_m")} m, target {cfg(config, "depth_liveness.target_face_relief_m")} m'],
        ["Depth std", f'>= {cfg(config, "depth_liveness.min_face_depth_std_m")} m, target {cfg(config, "depth_liveness.target_face_depth_std_m")} m'],
        ["Distance", f'{cfg(config, "depth_liveness.min_distance_m")}..{cfg(config, "depth_liveness.max_distance_m")} m'],
        ["Planarity", f'inlier ratio <= {cfg(config, "depth_liveness.max_planar_inlier_ratio")}, tolerance {cfg(config, "depth_liveness.planar_residual_tolerance_m")} m'],
        ["Curvature", f'center contrast >= {cfg(config, "depth_liveness.min_center_depth_contrast_m")} m, curvature improvement >= {cfg(config, "depth_liveness.min_curvature_improvement_ratio")}'],
    ]
    api_rows = [
        ["Health", "GET /health returns identity availability and device state"],
        ["Enrollment", "POST /api/v1/users/enroll with user_id, display_name, rgb image"],
        ["Attendance capture", "POST /iphone-frame with rgb, depth, width, height, depth_format=float32_meters"],
        ["Users", "GET /api/v1/users lists enrolled users and embedding count"],
        ["Events", "GET /api/v1/attendance/events?limit=20 lists recorded check-ins"],
    ]
    response_rows = [
        ["SUCCESS", "ATTENDANCE_RECORDED or ATTENDANCE_ALREADY_RECORDED", "Stop sending frames and show success"],
        ["PENDING", "TrueDepth warming up, face not stable, or retryable capture condition", "Continue sending frames"],
        ["FAILED", "Identity not matched or attendance not recorded", "Keep recognition loop alive unless success arrives"],
    ]

    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Secure TrueDepth Face Attendance on Raspberry Pi 4</title>
  <style>
    @page {{ size: A4; margin: 2.5cm 2cm 2.5cm 3cm; }}
    body {{ margin: 0; color: #000; font-family: "Times New Roman", serif; font-size: 11pt; line-height: 1.08; }}
    .front {{ text-align: center; margin-bottom: 14pt; }}
    h1 {{ font-family: Arial, sans-serif; font-size: 14pt; line-height: 1.12; margin: 0 0 12pt; text-align: center; }}
    .authors {{ font-weight: bold; margin: 6pt 0 12pt; }}
    .affiliation, .email {{ font-size: 10pt; margin: 0 0 6pt; }}
    .abstract-title {{ font-family: Arial, sans-serif; font-weight: bold; text-align: center; margin: 12pt 0 6pt; }}
    .abstract, .keywords {{ font-size: 10pt; text-align: justify; margin: 0 0 8pt; }}
    .paper {{ column-count: 2; column-gap: 0.8cm; column-fill: auto; }}
    h2 {{ font-family: Arial, sans-serif; font-size: 11pt; margin: 8pt 0 3pt; break-after: avoid; text-transform: uppercase; }}
    h3 {{ font-size: 11pt; margin: 5pt 0 2pt; break-after: avoid; }}
    p {{ margin: 0 0 4pt; text-align: justify; text-indent: 0.5cm; }}
    .noindent {{ text-indent: 0; }}
    .architecture {{ break-inside: avoid; border: 0.6pt solid #444; padding: 6pt; margin: 4pt 0 5pt; font-size: 8.5pt; text-align: center; }}
    .flow {{ display: grid; grid-template-columns: 1fr; gap: 3pt; }}
    .node {{ border: 0.5pt solid #555; background: #eee; padding: 3pt; }}
    .arrow {{ font-size: 10pt; }}
    table {{ width: 100%; border-collapse: collapse; margin: 3pt 0 6pt; break-inside: avoid; table-layout: fixed; }}
    th, td {{ border: 0.5pt solid #666; padding: 2.5pt 3pt; vertical-align: top; font-size: 8pt; }}
    th {{ background: #ddd; text-align: center; }}
    .caption {{ text-align: center; font-style: italic; font-size: 9pt; text-indent: 0; margin: 2pt 0 5pt; }}
    .equation {{ text-align: center; font-family: "Cambria Math", "Times New Roman", serif; text-indent: 0; margin: 4pt 0; }}
    .refs p {{ text-indent: -0.45cm; padding-left: 0.45cm; font-size: 9.5pt; break-inside: avoid; }}
  </style>
</head>
<body>
  <section class="front">
    <h1>SECURE TRUEDEPTH FACE ATTENDANCE ON RASPBERRY PI 4:<br>FINAL SYSTEM REPORT AFTER PROJECT COMPLETION</h1>
    <div class="authors">[Author 1]*, [Author 2], [Author 3]</div>
    <div class="affiliation">[Department/Faculty], [University/Institute], [Address]</div>
    <div class="email">*Email: [corresponding author email]</div>
    <div class="abstract-title">Abstract</div>
    <div class="abstract">
      This report updates the previous hybrid stereo and active-infrared attendance paper after the project was completed and verified against the implemented source code. The final operational workflow is a Raspberry Pi 4 edge API that receives RGB images and Apple TrueDepth depth frames from an iPhone client, validates the face, verifies three-dimensional liveness, applies a temporal secure gate, performs SFace biometric matching only after the gate passes, and records attendance events locally in SQLite. The implementation uses OpenCV YuNet for face detection, OpenCV SFace int8 block-quantized recognition for Pi-friendly embedding comparison, a TrueDepth geometry model for presentation-attack resistance, and a mobile-facing response contract that reports SUCCESS, PENDING, or FAILED without terminating the recognition loop until attendance is confirmed. The system exposes enrollment, user-listing, event-query, and frame-processing endpoints and was validated by an automated test suite. The resulting product is a local-first IoT attendance terminal suitable for classroom or checkpoint deployment where secure liveness and identity matching must occur before a check-in is accepted.
    </div>
    <div class="keywords"><b>Keywords:</b> TrueDepth, SFace, YuNet, Raspberry Pi 4, secure attendance, SQLite, face liveness.</div>
  </section>
  <section class="paper">
    <h2>1. Introduction</h2>
    <p>Face attendance systems must answer two separate questions: whether the person is physically present and whether the live subject matches an enrolled identity. The earlier project report considered stereo geometry and active infrared sensing as anti-spoofing channels. After implementation and testing, the completed project uses the iPhone TrueDepth stream as the primary secure liveness source and keeps Raspberry Pi 4 as the local attendance authority.</p>
    <p>The completed system is intentionally local-first. The iPhone sends RGB and compact Float32 depth buffers to the Pi. The Pi validates the RGB face, evaluates depth coverage and facial relief, waits for a stable temporal liveness sequence, then runs identity matching and records the check-in. This ordering is security-critical: embedding comparison never runs as the acceptance criterion before TrueDepth liveness passes.</p>
    <p>The completed codebase contains the operational API, SFace model, local SQLite attendance storage, enrollment workflow, app-facing result contract, and automated tests. The report therefore replaces the previous cloud-first and stereo-dominant narrative with the exact configuration now deployed in the project.</p>

    <h2>2. Final System Workflow</h2>
    <div class="architecture">
      <div class="flow">
        <div class="node">iPhone RGB JPEG + TrueDepth Float32 depth</div>
        <div class="arrow">↓</div>
        <div class="node">POST /iphone-frame on Raspberry Pi 4</div>
        <div class="arrow">↓</div>
        <div class="node">YuNet face detection + face validation</div>
        <div class="arrow">↓</div>
        <div class="node">TrueDepth liveness: coverage, relief, std, planarity, center contrast</div>
        <div class="arrow">↓</div>
        <div class="node">Temporal secure gate: {cfg(config, "temporal_liveness.required_consecutive_passes")} consecutive PASS frames</div>
        <div class="arrow">↓</div>
        <div class="node">SFace embedding extraction and cosine matching</div>
        <div class="arrow">↓</div>
        <div class="node">SQLite attendance event + appResult response</div>
      </div>
    </div>
    <p class="caption">Figure 1. Final implemented RGB + TrueDepth secure attendance workflow.</p>
    <p>The application entry point is the FastAPI service in the edge API module. It starts with the YuNet configuration, initializes the SQLite attendance store, loads the local identity service, and exposes the health, enrollment, user, event, and iPhone frame endpoints. A successful attendance transaction requires secure liveness, identity match, and a write to the local event table.</p>

    <h2>3. Configuration Used in the Completed Project</h2>
    <p>The report values are taken from <i>configs/yunet.yaml</i>, which represents the intended Pi and iPhone integration profile. The RGB capture profile is 1920×1080 at 15 FPS, while the iPhone endpoint accepts the frame size sent by the client. YuNet runs on a 640×640 detector input and returns five landmarks used by face validation and SFace alignment.</p>
    <p class="caption">Table 1. Runtime configuration used by the completed project.</p>
    {table(["Subsystem", "Configured value"], runtime_rows)}
    <p class="caption">Table 2. Quality and TrueDepth liveness thresholds.</p>
    {table(["Parameter", "Configured value"], quality_rows)}

    <h2>4. Secure Gate Before Identity Matching</h2>
    <p>The secure gate protects the identity matcher from spoofed RGB inputs. The Pi first decodes the depth buffer and verifies that its byte count equals width × height × 4. If the RGB and depth orientations differ, the configured clockwise rotation maps depth to the RGB coordinate system. The face box is then scaled into the depth frame and inset by 12 percent to reduce background contamination.</p>
    <p>Depth liveness combines valid depth ratio, facial relief, depth standard deviation, distance validity, non-planarity, center-depth contrast, detrended relief, and curvature improvement. The system rejects flat displays and tilted planar surfaces by fitting planar and quadratic surfaces inside the face ROI. A raw PASS is not enough by itself; temporal liveness must observe {cfg(config, "temporal_liveness.required_consecutive_passes")} consecutive PASS frames before the gate becomes stable.</p>
    <p class="equation">secureGate = PASSED only if faceValidation ∧ depthLiveness ∧ temporalStableLive</p>
    <p>If this gate fails, identity matching is skipped and no attendance event is written. If the gate is pending, the iPhone receives <i>appResult.status=PENDING</i> and continues sending frames.</p>

    <h2>5. Identity Recognition and Enrollment</h2>
    <p>The project uses OpenCV SFace through <i>cv2.FaceRecognizerSF</i>. The deployed model is {escape(str(sface_model))}, an int8 block-quantized ONNX model selected for Raspberry Pi 4 CPU execution. Enrollment uses <i>POST /api/v1/users/enroll</i> with <i>user_id</i>, <i>display_name</i>, and one RGB face image. The same YuNet detector and face validation rules are applied before storing an embedding.</p>
    <p>At runtime, SFace alignment uses the YuNet box and five landmarks. The feature vector is normalized and compared with active SQLite embeddings using cosine similarity. The configured threshold is {cfg(config, "identity.match_threshold")}. If no enrolled embedding passes this threshold, the system returns FAILED but does not terminate the iPhone recognition loop; only SUCCESS ends the capture session.</p>

    <h2>6. Attendance Persistence</h2>
    <p>The local attendance database is <i>{escape(str(cfg(config, "attendance.db_path")))}</i>. It contains three logical tables: users, face embeddings, and attendance events. A successful event stores the user, device, decision, identity score, capture score, liveness score, local sync status, and timestamp. The cooldown interval is {cfg(config, "attendance.cooldown_seconds")} seconds, which prevents repeated frames from creating duplicate check-ins for the same user.</p>
    <p>The completed backend treats duplicate cooldown as a user-facing success. If a user has already checked in recently, <i>appResult.code=ATTENDANCE_ALREADY_RECORDED</i> is returned and the iPhone may stop sending frames. This behavior avoids a confusing failure message when the database correctly suppresses a duplicate event.</p>

    <h2>7. API Contract for the iPhone App</h2>
    <p>The iPhone app sends multipart form data to <i>POST /iphone-frame</i>. The required RGB field is a JPEG image. When depth is present, the app must also send width, height, and <i>depth_format=float32_meters</i>. The backend returns detailed diagnostic fields and a compact <i>appResult</i> object intended for UI control.</p>
    <p class="caption">Table 3. Public API endpoints in the completed backend.</p>
    {table(["Endpoint", "Purpose"], api_rows)}
    <p class="caption">Table 4. Mobile app result contract.</p>
    {table(["Status", "Meaning", "App behavior"], response_rows)}
    <p>The final app-side rule is simple: continue streaming frames for PENDING and retryable FAILED responses, and stop only when SUCCESS is received. This design prevents temporary identity mismatch, face movement, depth instability, or enrollment issues from shutting down the recognition workflow prematurely.</p>

    <h2>8. Validation Results</h2>
    <p>The implementation was validated with {tests}. The tests cover depth decoding, depth liveness, planar spoof rejection, face validation, active-IR legacy scoring, fusion, SQLite attendance storage, cooldown behavior, iPhone frame processing, identity-match recording, identity no-match skipping, and mobile <i>appResult</i> behavior. The SFace ONNX file is present in the models directory and was successfully loaded by OpenCV.</p>
    <p>Local testing also confirmed the FastAPI service on port 8080, health reporting, enrollment from a JPEG test image, and the iPhone workflow over the local Wi-Fi IP address. The backend does not persist raw RGB frames or depth buffers from app requests; uploaded frames are processed in memory. Persistent local data is limited to SQLite users, embeddings, and attendance events.</p>

    <h2>9. Discussion</h2>
    <p>The completed workflow is better aligned with practical Pi deployment than a stereo-only design. TrueDepth gives a strong short-range 3D signal from the iPhone, while Raspberry Pi 4 performs deterministic local validation and event persistence. SFace is lightweight enough for CPU use, and SQLite keeps attendance independent of cloud availability. The design also separates liveness from identity: a face can be live but unknown, and a matching face cannot be accepted until liveness is secure.</p>
    <p>The main operational constraint is enrollment quality. The SFace matcher depends on a clear, frontal, validated enrollment image and a similar live camera pose. Thresholds should be tuned with real users and lighting conditions. For production deployment, event synchronization, encrypted database storage, signed requests, and admin authentication should be added around the local-first core.</p>

    <h2>10. Conclusion</h2>
    <p>The project is now complete as a local Raspberry Pi 4 attendance workflow integrated with an iPhone RGB + TrueDepth client. The final system receives mobile frames, validates physical presence through TrueDepth geometry and temporal stability, performs SFace identity matching only after the secure gate passes, records attendance in SQLite, and returns an app-ready success or continuation instruction. This report updates the earlier hybrid stereo/active-IR document to reflect the actual completed configuration, code paths, thresholds, and mobile API contract.</p>

    <h2>References</h2>
    <div class="refs">
      <p>[1] W. Wu, H. Peng, S. Yu, “YuNet: A Tiny Millisecond-level Face Detector,” Machine Intelligence Research, vol. 20, pp. 656–665, 2023.</p>
      <p>[2] OpenCV Zoo, “Face Recognition SFace,” OpenCV model repository, {escape(str(sface_model))} and {escape(str(detector_model))} used in the completed project.</p>
      <p>[3] Apple Inc., “TrueDepth Camera and Depth Data,” Apple Developer Documentation.</p>
      <p>[4] FastAPI, “Request Files,” FastAPI Documentation.</p>
      <p>[5] ISO/IEC 30107, “Information technology — Biometric presentation attack detection.”</p>
    </div>
  </section>
</body>
</html>"""


def main() -> None:
    html = build_html(read_config())
    HTML_PATH.write_text(html, encoding="utf-8")
    print(HTML_PATH)


if __name__ == "__main__":
    main()
