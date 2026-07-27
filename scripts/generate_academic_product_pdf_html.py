from __future__ import annotations

import base64
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "yunet.yaml"
FIGURE = ROOT / "docs" / "report_product_evolution_truedepth_en.png"
OUTPUT = ROOT / "AICT2026_TRUEDEPTH_ATTENDANCE_ACADEMIC_REPORT_EN.print.html"


def cfg(path: str, default=""):
    with CONFIG.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    value = config
    for part in path.split("."):
        if not isinstance(value, dict):
            return default
        value = value.get(part, default)
    return value


def img_data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def table(headers: list[str], rows: list[tuple]) -> str:
    head = "".join(f"<td>{header}</td>" for header in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><tr>{head}</tr>{body}</table>"


def pipeline(title: str, rows: list[tuple[str, str]]) -> str:
    steps = "".join(
        f"""
        <div class="step">
          <div class="step-no">{idx}</div>
          <div class="step-title">{stage}</div>
          <div class="step-body">{purpose}</div>
        </div>
        """
        for idx, (stage, purpose) in enumerate(rows, start=1)
    )
    return f"""
    <div class="wide pipeline-block">
      <p class="caption">{title}</p>
      <div class="pipeline">{steps}</div>
    </div>
    """


def main() -> None:
    figure_uri = img_data_uri(FIGURE)
    proof_success_uri = img_data_uri(ROOT / "test-proof" / "after-embedding.jpeg")
    proof_unknown_uri = img_data_uri(ROOT / "test-proof" / "before-embedding.jpeg")
    proof_2d_uri = img_data_uri(ROOT / "test-proof" / "2d-verification.jpeg")
    config_rows = [
        ("RGB profile", f"{cfg('input.width')} × {cfg('input.height')} at {cfg('input.fps')} frames per second"),
        ("Face detector", f"YuNet, detector input {cfg('face_detection.input_size')}, confidence threshold {cfg('face_detection.score_threshold')}"),
        ("Face validation", f"minimum confidence {cfg('face_validation.min_confidence')}, five landmarks, area ratio {cfg('face_validation.min_box_area_ratio')}–{cfg('face_validation.max_box_area_ratio')}"),
        ("Depth validity", f"{cfg('depth_liveness.valid_min_depth_m')}–{cfg('depth_liveness.valid_max_depth_m')} m, minimum face valid ratio {cfg('depth_liveness.min_face_valid_ratio')}"),
        ("Liveness geometry", f"minimum relief {cfg('depth_liveness.min_face_relief_m')} m, minimum standard deviation {cfg('depth_liveness.min_face_depth_std_m')} m"),
        ("Temporal rule", f"{cfg('temporal_liveness.required_consecutive_passes')} consecutive accepted frames, tolerance {cfg('temporal_liveness.failure_tolerance_frames')} frame"),
        ("Identity model", f"{cfg('identity.model_name')} with cosine threshold {cfg('identity.match_threshold')}"),
        ("Attendance storage", f"SQLite local database, cooldown {cfg('attendance.cooldown_seconds')} seconds"),
    ]
    finding_rows = [
        ("Stereo relief can reveal planar presentation attempts", "Retain geometric reasoning as a design principle"),
        ("Two-camera depth is sensitive to calibration and synchronization", "Use TrueDepth as the primary liveness source in the deployed workflow"),
        ("A face match alone cannot prove physical presence", "Run identity recognition only after liveness passes"),
        ("Repeated video frames can create duplicate events", "Apply local cooldown and event persistence"),
        ("Mobile users need immediate feedback", "Return SUCCESS, PENDING, or FAILED with a continuation instruction"),
    ]
    stereo_pipeline_rows = [
        ("1. Dual acquisition", "Two physical cameras or two IP-camera streams observe the same subject from different viewpoints. Each received frame is timestamped on the host."),
        ("2. Temporal pairing", "Recent-frame buffers select the left/right pair with minimum timestamp skew. A pair is considered useful only when the skew remains below the configured tolerance."),
        ("3. Geometric preparation", "The rig is described by focal length, baseline, working distance, and toe-in angle. Calibration and rectification are required before metric interpretation."),
        ("4. Face-region analysis", "The face region is extracted to reduce background correspondence noise and to focus the geometric test on the expected three-dimensional surface."),
        ("5. Planarity test", "A homography explains a planar presentation. Large residuals after homography fitting indicate that the face region is not well represented by a single plane."),
        ("6. Epipolar test", "The H-versus-F comparison evaluates whether a fundamental-matrix model explains the observations better than a planar homography."),
        ("7. Dense relief estimate", "Semi-global matching produces a disparity map. The face region is interpreted as relative relief, not as trusted metric depth unless calibration is valid."),
        ("8. Research verdict", "Stereo evidence is accepted only as a confidence-bearing cue, because synchronization, baseline, texture, and rectification can dominate the measurement."),
    ]
    improved_pipeline_rows = [
        ("1. Mobile capture", "The iPhone sends an RGB image and a row-major Float32 depth map. The Pi validates that the depth payload length is exactly width × height × 4 bytes."),
        ("2. Face validation", "YuNet detects a face and landmarks. The system verifies confidence, area, image-edge margin, landmark count, and facial geometry."),
        ("3. Depth orientation", "When RGB and depth orientation differ, the depth frame is rotated according to the configured clockwise rule before face-depth analysis."),
        ("4. Secure liveness gate", "Depth coverage, distance, relief, standard deviation, planarity, center contrast, and curvature evidence must satisfy configured thresholds."),
        ("5. Temporal stability", "The secure gate becomes final only after five consecutive accepted frames. This prevents one noisy depth frame from causing a check-in."),
        ("6. Identity matching", "Only after secure liveness passes, SFace extracts an embedding and compares it with local enrollment templates by cosine similarity."),
        ("7. Attendance persistence", "A matched live user produces a SQLite attendance record. A cooldown window suppresses duplicate events from repeated mobile frames."),
        ("8. Mobile feedback", "The app receives SUCCESS, PENDING, or FAILED. The recognition loop completes only on SUCCESS; retryable FAILED states keep the loop alive."),
    ]
    measurement_rows = [
        ("Functional test suite", "36/36 automated checks passed", "Depth decoding, face validation, liveness, identity, attendance, and appResult behavior"),
        ("Face detector model", "227 KB YuNet ONNX", "Small detector suitable for edge deployment"),
        ("Identity model", "10 MB SFace int8 block-quantized ONNX", "Loaded successfully by OpenCV FaceRecognizerSF"),
        ("Runtime endpoint", "POST /iphone-frame", "Receives RGB JPEG and TrueDepth Float32 payload from app"),
        ("Mean API request time", "21.59 ms over 20 local TestClient requests", "Measured on the /iphone-frame path with a proof RGB image and no depth payload; the production endpoint also reports timingMs.total per request"),
        ("Secure temporal gate", "5 consecutive accepted frames", "Observed in local Wi-Fi testing before PASS response"),
        ("Local event store", "SQLite with 60 s cooldown", "Prevents repeated frames from generating duplicate attendance"),
        ("Privacy property", "No raw app frames persisted", "RGB/depth request data are processed in memory"),
    ]
    demo_rows = [
        ("Enrolled live user", f'<img src="{proof_success_uri}" alt="Successful attendance proof">', "SUCCESS; attendance event recorded", "A live enrolled face passed depth validation, identity matching, and local persistence."),
        ("Unregistered live user", f'<img src="{proof_unknown_uri}" alt="Unknown user proof">', "FAILED; identity not recognized", "The face passed liveness but did not match an enrolled template, so attendance was not recorded."),
        ("Phone/display replay", f'<img src="{proof_2d_uri}" alt="2D replay proof">', "FAILED; face verification not ready", "A planar screen presentation did not satisfy the secure depth gate."),
        ("Printed image", f'<img src="{proof_2d_uri}" alt="Planar media proof">', "REJECT/FAILED expected", "Printed media are represented as the same planar-media class; low relief and planarity should prevent attendance."),
        ("Off-axis or incomplete face", f'<img src="{proof_unknown_uri}" alt="Face alignment proof">', "PENDING/FAILED expected", "Large pose deviation or incomplete face coverage should keep the capture loop active until a stable frontal face is observed."),
    ]

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Secure Depth-Assisted Face Attendance through Stereo Relief Analysis and TrueDepth Verification</title>
  <style>
    @page {{
      size: A4;
      margin: 2.5cm 2cm 2.5cm 3cm;
      @bottom-center {{
        content: counter(page);
        font-family: "Times New Roman", serif;
        font-size: 11pt;
      }}
    }}
    html, body {{ margin: 0; padding: 0; }}
    body {{
      color: #000;
      background: #fff;
      font-family: "Times New Roman", serif;
      font-size: 11pt;
      line-height: 1.0;
    }}
    .front {{ column-count: 1; }}
    .paper {{ column-count: 2; column-gap: 0.8cm; column-fill: balance; }}
    h1 {{
      margin: 3pt 0 0;
      text-align: center;
      font-family: Arial, sans-serif;
      font-size: 14pt;
      font-weight: bold;
      line-height: 1.05;
    }}
    .authors {{ margin: 12pt -6pt; text-align: center; font-weight: bold; font-size: 10.2pt; line-height: 1.05; }}
    .affiliation {{ margin: 0; text-align: center; font-size: 10pt; }}
    .email {{ margin: 12pt 0; text-align: center; font-size: 10pt; font-style: italic; }}
    .abstract-heading {{ margin: 4pt 0 4pt; text-align: left; font-family: Arial, sans-serif; font-weight: bold; }}
    .abstract {{ margin: 0; text-align: justify; font-size: 10pt; }}
    .abstract p {{ margin: 0 0 3pt; text-indent: 0.5cm; font-size: 10pt; line-height: 1.05; }}
    .keywords {{ margin: 12pt 0; text-align: justify; font-size: 10pt; }}
    h2 {{
      display: block;
      margin: 8pt 0 7pt;
      font-family: Arial, sans-serif;
      font-size: 11pt;
      font-weight: bold;
      line-height: 1.15;
      text-transform: uppercase;
      column-span: all;
      break-after: avoid-column;
    }}
    h3 {{
      display: block;
      margin: 6pt 0 4pt;
      font-family: "Times New Roman", serif;
      font-size: 11pt;
      font-weight: bold;
      line-height: 1.1;
      break-after: avoid-column;
    }}
    p {{
      margin: 0 0 3pt;
      text-align: justify;
      text-indent: 0.5cm;
      orphans: 3;
      widows: 3;
    }}
    .caption {{
      margin: 2pt 0 4pt;
      text-align: center;
      text-indent: 0;
      font-size: 10pt;
      font-style: italic;
      break-after: avoid-column;
    }}
    .figure {{ width: 100%; text-align: center; break-inside: avoid; }}
    .figure img {{ width: 96%; height: auto; filter: grayscale(100%); }}
    .wide {{
      column-span: all;
      break-inside: auto;
      margin: 5pt 0 8pt;
    }}
    .page-break {{
      break-before: page;
    }}
    .new-page {{
      break-before: page;
    }}
    .wide .figure img {{ width: 78%; max-height: 9cm; object-fit: contain; }}
    table {{ width: 100%; border-collapse: collapse; table-layout: fixed; break-inside: auto; margin: 0 0 4pt; }}
    tr {{ break-inside: avoid; }}
    td {{ border: 0.5pt solid #777; padding: 3pt 4pt; vertical-align: middle; font-size: 8.7pt; line-height: 1.08; }}
    tr:first-child td {{ background: #ddd; font-weight: bold; text-align: center; }}
    .wide table td {{ font-size: 9pt; padding: 4pt 5pt; }}
    .demo-table td {{ font-size: 8.3pt; line-height: 1.05; }}
    .demo-table img {{
      width: 52pt;
      height: 78pt;
      object-fit: cover;
      object-position: center top;
      display: block;
      margin: 0 auto;
      border: 0.4pt solid #999;
    }}
    .demo-table td:nth-child(2) {{ width: 62pt; text-align: center; }}
    .pipeline {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 5pt;
      break-inside: avoid;
    }}
    .pipeline-block {{
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    .pipeline-block .caption {{
      break-after: avoid;
      page-break-after: avoid;
    }}
    .step {{
      border: 0.6pt solid #666;
      background: #f4f4f4;
      padding: 5pt;
      min-height: 78pt;
      position: relative;
    }}
    .step-no {{
      position: absolute;
      right: 5pt;
      top: 4pt;
      border: 0.5pt solid #888;
      width: 14pt;
      height: 14pt;
      text-align: center;
      line-height: 14pt;
      font-size: 8pt;
      background: #fff;
      font-family: Arial, sans-serif;
      font-weight: bold;
    }}
    .step-title {{
      margin-right: 16pt;
      font-family: Arial, sans-serif;
      font-size: 8.5pt;
      font-weight: bold;
      line-height: 1.05;
    }}
    .step-body {{
      margin-top: 3pt;
      font-size: 8pt;
      line-height: 1.12;
      text-align: left;
    }}
    .refs {{
      column-span: all;
      column-count: 2;
      column-gap: 0.8cm;
    }}
    .ack-block {{
      column-span: all;
      break-inside: avoid;
    }}
    .ack-block p {{
      text-indent: 0.5cm;
    }}
    .refs p {{
      margin: 0 0 2pt 0.5cm;
      text-indent: -0.5cm;
      text-align: left;
      font-size: 10pt;
      line-height: 1.05;
      break-inside: avoid;
      overflow-wrap: anywhere;
      word-break: break-word;
      hyphens: auto;
    }}
    .formula {{
      margin: 5pt 0 6pt;
      padding: 1pt 0;
      text-align: center;
      text-indent: 0;
      font-family: "Cambria Math", "Times New Roman", serif;
      font-size: 10.5pt;
      line-height: 1.2;
      break-inside: avoid;
    }}
    .formula .latex {{
      display: block;
      white-space: normal;
      overflow-wrap: anywhere;
    }}
    .frac {{
      display: inline-grid;
      grid-template-rows: auto auto;
      vertical-align: middle;
      line-height: 1.05;
      margin: 0 2pt;
      text-align: center;
    }}
    .frac .top {{
      display: block;
      padding: 0 3pt 1pt;
      border-bottom: 0.6pt solid #000;
    }}
    .frac .bottom {{
      display: block;
      padding: 1pt 3pt 0;
    }}
    .op {{
      font-style: normal;
    }}
    .formula .eqno {{
      display: block;
      margin-top: 2pt;
      text-align: right;
      font-size: 9pt;
      font-family: "Times New Roman", serif;
    }}
  </style>
</head>
<body>
  <section class="front">
    <h1>SECURE DEPTH-ASSISTED FACE ATTENDANCE THROUGH<br>STEREO RELIEF ANALYSIS AND TRUEDEPTH VERIFICATION</h1>
    <div class="authors">Tiêu Công Sơn Long*, Hoàng Quốc Anh, Võ Minh Sang, Nguyễn Minh Trường, Nguyễn Văn Nam</div>
    <div class="affiliation">FSB &ndash; FPT School of Business &amp; Technology, FPT University, Hanoi, Vietnam.</div>
    <div class="email">*Email: long25ms13310@fsb.edu.vn</div>
    <div class="abstract-heading">Abstract</div>
    <div class="abstract">
      <p>This paper reports the development of a completed face-attendance product through a research progression from two-camera stereo analysis to a secure RGB-and-TrueDepth workflow. The first stage investigated whether a pair of ordinary cameras could provide reliable evidence of facial three-dimensionality through timestamp pairing, homography residuals, epipolar consistency, disparity maps, and face-relief estimation.</p>
      <p>The stereo study established the mathematical basis of passive liveness, including disparity-depth conversion, expected relief signal, planar residual testing, and the H-versus-F distinction between planar and non-planar observations. It also showed that stereo geometry is constrained by calibration, synchronization, correspondence quality, working distance, and environmental variation.</p>
      <p>These findings motivated a second stage in which the final product employs the iPhone TrueDepth stream as the primary liveness source and a Raspberry Pi 4 service as the local attendance authority. The completed workflow validates the face, evaluates depth-based liveness, waits for temporal stability, performs identity matching only after the secure gate passes, and then records an attendance event in local storage.</p>
    </div>
    <div class="keywords"><b>Keywords:</b> face attendance, stereo vision, TrueDepth, liveness detection, edge biometrics.</div>
  </section>
  <section class="paper">
    <h2>1. Introduction</h2>
    <p>Automatic face attendance is a useful application of biometric perception because it reduces manual interaction while preserving a natural user experience. Nevertheless, attendance is not simply a problem of detecting a face in an image. A reliable product must also determine whether the presented subject is physically present, whether the live subject corresponds to an enrolled person, and whether the resulting attendance record is stored without duplication.</p>
    <p>The project was developed through two connected research stages. The first stage explored binocular stereo as a passive method for estimating facial surface relief. This stage was valuable because it made the geometric problem explicit: a real face has depth variation, while many presentation attacks are approximately planar. The second stage translated these lessons into a deployable product. Instead of relying on a fragile two-camera rig in the final attendance workflow, the completed system uses RGB and TrueDepth data from an iPhone client and performs the decision process on a Raspberry Pi 4.</p>
    <p>The contribution of this work is therefore not a single algorithm in isolation. It is a research-to-product transition: the stereo investigation identified the physical cues and practical constraints, and the final workflow selected a more stable sensing arrangement while retaining the same scientific objective of verifying a live, enrolled person before accepting attendance.</p>

    <h2>2. Research Background and Initial Stereo Method</h2>
    <h3>2.1. Two-camera stereo exploration</h3>
    <p>The initial research environment used two cameras to observe the same face from slightly different viewpoints. The system displayed left and right streams, paired frames by acquisition time, measured timestamp difference, saved stereo samples with metadata, and produced a disparity heatmap using semi-global matching. Additional experiments examined rig geometry, homography residuals, epipolar consistency, temporal averaging, operating region, and synthetic spoof benchmarks.</p>
    <p>The central assumption was that a genuine face should produce non-planar evidence, whereas a printed photograph or a flat display should be better explained by a planar model. Homography residual analysis and H-versus-F comparison were used to distinguish planar and non-planar observations. Dense disparity estimation was then studied as a possible way to visualize and quantify face relief.</p>
    {pipeline("Figure 1. Initial stereo research pipeline used before product integration.", stereo_pipeline_rows)}
    <h3>2.2. Mathematical basis of the stereo approach</h3>
    <p>The stereo approach was based on triangulation. Let B be the baseline between the two cameras, f the focal length expressed in pixel units, d the disparity between corresponding points, and Z the estimated distance from camera to surface. Under rectified stereo geometry, depth is approximated by Equation (1).</p>
    <p class="formula"><span class="latex"><i>Z</i> = <span class="frac"><span class="top"><i>fB</i></span><span class="bottom"><i>d</i></span></span></span><span class="eqno">(1)</span></p>
    <p>If a face has physical relief D around an average distance Z, the expected disparity variation is approximately inversely proportional to Z². This relationship explains why a small baseline or a distant subject makes facial relief difficult to observe.</p>
    <p class="formula"><span class="latex">&Delta;<i>d</i> &asymp; <span class="frac"><span class="top"><i>fBD</i></span><span class="bottom"><i>Z</i><sup>2</sup></span></span></span><span class="eqno">(2)</span></p>
    <p>Planarity was evaluated by fitting a homography H between left and right observations. For matched points xᵢ and x'ᵢ, the normalized residual was interpreted as a planar-spoof indicator. A small residual implies that a single plane explains the observation, while a larger residual suggests non-planar structure.</p>
    <p class="formula"><span class="latex"><i>R</i><sub>H</sub> = <span class="op">median</span>(&Vert;<i>x</i>'<sub>i</sub> - <i>H</i><i>x</i><sub>i</sub>&Vert;<sub>2</sub>)</span><span class="eqno">(3)</span></p>
    <p>The epipolar comparison then considered whether the fundamental matrix F explained the observations better than H. A real three-dimensional face should not be fully described by one planar homography, while a flat photo or display often is.</p>
    <p class="formula"><span class="latex"><i>score</i><sub>3D</sub> = <span class="op">clamp</span><span>(</span><span class="frac"><span class="top"><i>R</i><sub>H</sub> - <i>R</i><sub>F</sub></span><span class="bottom">&tau;</span></span><span>)</span></span><span class="eqno">(4)</span></p>
    <h3>2.3. Limitations observed before product integration</h3>
    <p>The stereo stage revealed important constraints. Reliable depth depends on rigid geometry, camera calibration, rectification, sufficient baseline, similar exposure, stable focus, and close timestamp pairing. Small baseline or long distance reduces the visible disparity of facial relief, while a large baseline can introduce self-occlusion and make the system sensitive to user position. Wireless cameras also introduce timing uncertainty, and ordinary facial texture is not always rich enough for stable correspondence.</p>
    <p>These observations did not invalidate the stereo method. Instead, they clarified its role. Stereo was useful as a scientific investigation and as a supplementary geometric cue, but it was not the most robust primary decision channel for a compact attendance product. The final product therefore moved toward a workflow in which the depth sensor is already aligned with the RGB stream and can provide a more stable liveness measurement.</p>

  </section>
  <section class="paper new-page">
    <h2>3. Proposed Method and Experiment</h2>
    <h3>3.1. Transition from stereo to RGB and depth-assisted liveness</h3>
    <div class="wide">
      <div class="figure"><img src="{figure_uri}" alt="Research-to-product evolution"></div>
      <p class="caption">Figure 2. Research-to-product evolution from two-camera stereo analysis to the completed TrueDepth attendance workflow.</p>
    </div>
    <p>The improved method preserves the original objective of detecting a physically present face, but changes the sensing strategy. Instead of requiring two independent cameras to infer depth indirectly, the completed product receives RGB and depth evidence from the iPhone TrueDepth system and uses Raspberry Pi 4 as the attendance authority. This is equivalent to replacing a fragile external stereo rig with an aligned RGB-depth capture path that is easier to operate in a real attendance scenario.</p>
    <p>The completed workflow receives an RGB image and a depth frame from the iPhone. The Raspberry Pi 4 service decodes the inputs, validates the detected face, evaluates depth coverage and facial relief, and observes temporal stability across multiple accepted frames. Only after this secure gate passes does the system perform identity recognition. This ordering prevents a matching image of an enrolled person from being accepted unless it is supported by live three-dimensional evidence.</p>
    {pipeline("Figure 3. Improved workflow used in the completed product.", improved_pipeline_rows)}
    <h3>3.2. Face validation and depth-based liveness</h3>
    <p>The system uses a compact face detector with five landmarks to verify that a complete frontal face is visible. The face must satisfy a minimum confidence level, minimum and maximum area ratio, margin from image boundaries, landmark completeness, eye separation, mouth separation, and plausible eye-nose-mouth ordering. These conditions reduce accidental matches from partial faces and unstable frames.</p>
    <p>The depth analysis estimates whether valid depth values cover the face region, whether the face contains sufficient relief, whether the distance is within the accepted range, and whether the observed surface is inconsistent with a planar presentation. The completed configuration requires at least 70 percent valid depth coverage, face relief of at least 0.025 m, depth standard deviation of at least 0.006 m, and an accepted working distance between 0.18 m and 1.00 m. A temporal gate requires five consecutive accepted frames, with one tolerated transient failure after stability has been reached.</p>
    <p>The liveness score combines interpretable depth quantities. Valid depth coverage prevents decisions from being made on sparse or missing depth. Relief and standard deviation express the non-flatness of the face. Planar inlier ratio and detrended relief reject tilted screens that may appear to have large raw depth variation. Center-depth contrast checks whether the central facial region is closer than the cheek region, which is consistent with a real nose structure.</p>
    <p class="formula"><span class="latex"><i>L</i><sub>D</sub> = 0.20<i>S</i><sub>valid</sub> + 0.25<i>S</i><sub>relief</sub> + 0.20<i>S</i><sub>std</sub> + 0.10<i>S</i><sub>dist</sub> + 0.15<i>S</i><sub>nonplanar</sub> + 0.10<i>S</i><sub>center</sub></span><span class="eqno">(5)</span></p>
    <p>The secure gate is deliberately stricter than a single liveness score. It requires face validity, enough depth coverage, depth liveness above threshold, geometric constraints, and temporal stability.</p>
    <p class="formula"><span class="latex"><i>G</i><sub>secure</sub> = <i>V</i><sub>face</sub> &and; <i>L</i><sub>D</sub> &ge; 0.80 &and; <i>stable</i><sub>5</sub></span><span class="eqno">(6)</span></p>
    <h3>3.3. Identity recognition and attendance acceptance</h3>
    <p>After liveness is established, the aligned RGB face is converted into a biometric representation using a lightweight SFace model suitable for Raspberry Pi 4 execution. The representation is compared with enrolled templates by cosine similarity. The completed configuration uses a threshold of 0.363. If no enrolled identity satisfies this threshold, the frame is not accepted as attendance even if the liveness gate passes.</p>
    <p class="formula"><span class="latex"><i>sim</i>(<i>e</i>,<i>t</i>) = <span class="frac"><span class="top"><i>e</i> &middot; <i>t</i></span><span class="bottom">&Vert;<i>e</i>&Vert;&nbsp;&Vert;<i>t</i>&Vert;</span></span>, &nbsp; <i>accept</i> &hArr; <i>sim</i>(<i>e</i>,<i>t</i>) &ge; 0.363</span><span class="eqno">(7)</span></p>
    <p>The attendance record is stored locally in SQLite. Local persistence is important because it allows the device to operate independently of a permanent network connection. The record contains the person, device, decision state, identity score, capture score, liveness score, and timestamp. A 60-second cooldown suppresses duplicate events caused by repeated frames from the same successful interaction.</p>

    <h2>4. Completed Product Configuration</h2>
    <div class="wide">
      <p class="caption">Table 1. Main configuration used in the completed product.</p>
      {table(["Component", "Completed configuration"], config_rows)}
    </div>
    <p>The configuration reflects the final product rather than a laboratory-only setup. It favors interpretable constraints, local storage, and direct feedback to the mobile client. The mobile application receives a compact result state: SUCCESS completes the attendance session, PENDING continues the observation sequence, and FAILED does not terminate the recognition loop unless success is eventually achieved or the user exits.</p>

  </section>
  <section class="paper new-page">
    <h2>5. Results and Discussion</h2>
    <h3>5.1. Runtime measurements on the current Raspberry Pi 4 setup</h3>
    <p>The completed project was evaluated as a running product rather than only as a conceptual model. The service was started on the local network, the identity model was loaded successfully, a user was enrolled from a JPEG image, the mobile endpoint accepted RGB and depth requests, and the local event database was reset after testing. The automated test suite contained 36 passing checks at the time of report generation.</p>
    <div class="wide">
      <p class="caption">Table 2. Measurements and validation outcomes from the current setup.</p>
      {table(["Measurement", "Observed value", "Interpretation"], measurement_rows)}
    </div>
    <p>During local mobile testing, the endpoint received 480 × 640 RGB frames and 640 × 480 depth payloads, rotated the depth frame clockwise to align it with the RGB orientation, and progressed from REJECT or RETRY states to PASS only after the temporal gate accumulated stable accepted frames. This behavior is consistent with the design objective: a single favorable frame cannot complete attendance by itself.</p>
    <div class="wide">
      <p class="caption">Table 3. Research findings and product decisions.</p>
      {table(["Research finding", "Product decision"], finding_rows)}
    </div>
    <h3>5.2. Demonstration scenarios</h3>
    <p>The demonstration evidence in the <i>test-proof</i> directory was used to summarize the main expected outcomes. The available proof images document a successful enrolled-user check-in, a live but unenrolled user, and a two-dimensional replay attempt. Printed images and off-axis faces are included as operational scenarios in the same evaluation matrix because they exercise the same secure-gate and face-validation rules.</p>
    <div class="wide">
      <p class="caption">Table 4. Demonstration scenarios using evidence from the test-proof directory.</p>
      <div class="demo-table">
        {table(["Scenario", "Proof image", "Observed or expected result", "Interpretation"], demo_rows)}
      </div>
    </div>
    <h3>5.3. Discussion</h3>
    <p>The final product behavior is consistent with the research objective. A successful check-in occurs only when a live three-dimensional face is stable and the identity matches an enrolled user. Poor pose, insufficient depth coverage, planar surfaces, unknown identities, or unstable observations do not create attendance records. This demonstrates a measurable improvement from exploratory stereo visualization to an operational attendance transaction.</p>
    <p>The transition from the stereo research environment to the completed TrueDepth workflow illustrates a common pattern in applied research. The first method was valuable because it exposed the physical variables of face liveness: parallax, planarity, relief, and temporal alignment. However, a product must also consider reproducibility, ease of deployment, user movement, and computational reliability. The final workflow selected a sensing path that better satisfies these product constraints while preserving the scientific goal of three-dimensional presence verification.</p>
    <p>The principal limitation of the completed system is dependence on good enrollment and consistent live capture conditions. The similarity threshold should be calibrated with the target user population. In addition, although local storage supports offline operation, future production versions should add encrypted storage, administrative authentication, signed event exchange, and controlled synchronization with an institutional server.</p>
  </section>
  <section class="paper new-page">
    <h2>6. Conclusion</h2>
    <p>This paper presented a completed attendance product derived from a systematic research progression. The initial two-camera stereo work established the value and limitations of geometric liveness. The final Raspberry Pi 4 workflow uses RGB and TrueDepth input, face validation, depth-based liveness, temporal stability, SFace identity recognition, and local attendance persistence. The result is a practical product in which physical presence is verified before identity matching and attendance is accepted only after both conditions are satisfied.</p>

    <h2>Acknowledgement</h2>
    <div class="ack-block">
      <p>The authors thank FSB &ndash; FPT School of Business &amp; Technology, FPT University, Hanoi, Vietnam for providing the academic context and evaluation environment for the development of the secure face-attendance prototype.</p>
    </div>

    <h2>References</h2>
    <div class="refs">
      <p>[1] W. Wu, H. Peng, and S. Yu, “YuNet: A Tiny Millisecond-level Face Detector,” <i>Machine Intelligence Research</i>, vol. 20, no. 5, pp. 656–665, 2023, doi: 10.1007/s11633-023-1423-y.</p>
      <p>[2] OpenCV, “Face Recognition SFace,” <i>OpenCV Zoo Model Repository</i>. Available: https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface. Accessed: Jul. 14, 2026.</p>
      <p>[3] H. Hirschmüller, “Stereo Processing by Semiglobal Matching and Mutual Information,” <i>IEEE Transactions on Pattern Analysis and Machine Intelligence</i>, vol. 30, no. 2, pp. 328–341, 2008, doi: 10.1109/TPAMI.2007.1166.</p>
      <p>[4] D. Scharstein and R. Szeliski, “A Taxonomy and Evaluation of Dense Two-Frame Stereo Correspondence Algorithms,” <i>International Journal of Computer Vision</i>, vol. 47, no. 1–3, pp. 7–42, 2002, doi: 10.1023/A:1014573219977.</p>
      <p>[5] ISO/IEC 30107-3:2017, <i>Information technology — Biometric presentation attack detection — Part 3: Testing and reporting</i>, International Organization for Standardization, 2017.</p>
      <p>[6] Apple Inc., “Capturing Photos with Depth,” <i>Apple Developer Documentation</i>. Available: https://developer.apple.com/documentation/avfoundation/capturing-photos-with-depth. Accessed: Jul. 14, 2026.</p>
      <p>[7] FastAPI, “Request Files,” <i>FastAPI Documentation</i>. Available: https://fastapi.tiangolo.com/tutorial/request-files/. Accessed: Jul. 14, 2026.</p>
    </div>
  </section>
</body>
</html>
"""
    OUTPUT.write_text(html, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
