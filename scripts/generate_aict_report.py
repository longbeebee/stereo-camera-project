from __future__ import annotations

import os
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, "/tmp/iot-report-deps")

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path("/Users/anhtu/Downloads/AICT2026_Template.docx")
OUTPUT = ROOT / "AICT2026_HYBRID_STEREO_ACTIVE_IR_ATTENDANCE_EN.docx"
FIGURE = ROOT / "docs" / "report_architecture_hybrid_stereo_ir_en.png"

TNR = "Times New Roman"
ARIAL = "Arial"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=50, start=70, bottom=50, end=70) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_columns(section, count: int, space_twips: int = 454) -> None:
    sect_pr = section._sectPr
    cols = sect_pr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sect_pr.append(cols)
    cols.set(qn("w:num"), str(count))
    cols.set(qn("w:space"), str(space_twips))
    cols.attrib.pop(qn("w:equalWidth"), None)


def configure_section(section, columns: int) -> None:
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.0)
    section.header_distance = Cm(1.27)
    section.footer_distance = Cm(1.27)
    set_columns(section, columns)


def set_run_font(run, name=TNR, size=11, bold=False, italic=False) -> None:
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def format_paragraph(paragraph, *, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=0, line=1.0) -> None:
    paragraph.alignment = align
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = line
    fmt.widow_control = True


def add_text(doc, text: str, *, bold_prefix: str | None = None, size=11, before=0, after=3, first_indent=True):
    p = doc.add_paragraph()
    format_paragraph(p, before=before, after=after)
    if first_indent:
        p.paragraph_format.first_line_indent = Cm(0.5)
    if bold_prefix and text.startswith(bold_prefix):
        set_run_font(p.add_run(bold_prefix), size=size, bold=True)
        set_run_font(p.add_run(text[len(bold_prefix):]), size=size)
    else:
        set_run_font(p.add_run(text), size=size)
    return p


def add_heading(doc, text: str, level=1):
    p = doc.add_paragraph()
    format_paragraph(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=6 if level == 1 else 3, after=3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text.upper() if level == 1 else text)
    set_run_font(run, name=ARIAL if level == 1 else TNR, size=11, bold=True)
    return p


def add_equation(doc, parts, number: int | None = None):
    p = doc.add_paragraph()
    format_paragraph(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=2, after=2)
    p.paragraph_format.keep_together = True
    math_para = OxmlElement("m:oMathPara")
    math_para_pr = OxmlElement("m:oMathParaPr")
    justification = OxmlElement("m:jc")
    justification.set(qn("m:val"), "center")
    math_para_pr.append(justification)
    math_para.append(math_para_pr)
    math = OxmlElement("m:oMath")

    def math_run(text: str, italic: bool = True):
        run = OxmlElement("m:r")
        rpr = OxmlElement("m:rPr")
        style = OxmlElement("m:sty")
        style.set(qn("m:val"), "i" if italic else "p")
        rpr.append(style)
        run.append(rpr)
        node = OxmlElement("m:t")
        node.text = text
        run.append(node)
        return run

    def add_token(parent, token):
        kind = token[0]
        if kind == "text":
            parent.append(math_run(token[1], token[2] if len(token) > 2 else True))
        elif kind == "sub":
            node = OxmlElement("m:sSub")
            base = OxmlElement("m:e")
            base.append(math_run(token[1]))
            sub = OxmlElement("m:sub")
            sub.append(math_run(token[2]))
            node.extend([base, sub])
            parent.append(node)
        elif kind == "sup":
            node = OxmlElement("m:sSup")
            base = OxmlElement("m:e")
            base.append(math_run(token[1]))
            sup = OxmlElement("m:sup")
            sup.append(math_run(token[2], False))
            node.extend([base, sup])
            parent.append(node)
        elif kind == "frac":
            node = OxmlElement("m:f")
            num = OxmlElement("m:num")
            den = OxmlElement("m:den")
            for item in token[1]:
                add_token(num, item)
            for item in token[2]:
                add_token(den, item)
            node.extend([num, den])
            parent.append(node)

    for part in parts:
        add_token(math, part)
    if number is not None:
        math.append(math_run(f"    ({number})", False))
    math_para.append(math)
    p._p.append(math_para)
    return p


def add_caption(doc, text: str):
    p = doc.add_paragraph()
    format_paragraph(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=2, after=4)
    set_run_font(p.add_run(text), size=10, italic=True)
    return p


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    set_run_font(run, size=11)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for node in (begin, instr, separate, text, end):
        run._r.append(node)


def make_architecture_figure(path: Path) -> None:
    width, height = 1400, 1800
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    regular = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 45)
    bold = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 48)
    small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 36)

    def box(x1, y1, x2, y2, title, subtitle=""):
        draw.rounded_rectangle((x1, y1, x2, y2), radius=22, outline="black", width=5, fill="#F3F3F3")
        tb = draw.textbbox((0, 0), title, font=bold)
        draw.text(((x1+x2-(tb[2]-tb[0]))/2, y1+28), title, fill="black", font=bold)
        if subtitle:
            sb = draw.multiline_textbbox((0, 0), subtitle, font=small, spacing=8, align="center")
            draw.multiline_text(((x1+x2-(sb[2]-sb[0]))/2, y1+95), subtitle, fill="black", font=small, spacing=8, align="center")

    def arrow(x1, y1, x2, y2):
        draw.line((x1, y1, x2, y2), fill="black", width=6)
        if y2 >= y1:
            draw.polygon([(x2, y2), (x2-18, y2-30), (x2+18, y2-30)], fill="black")
        else:
            draw.polygon([(x2, y2), (x2-18, y2+30), (x2+18, y2+30)], fill="black")

    title = "HYBRID STEREO + ACTIVE-IR ARCHITECTURE"
    title_font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 40)
    tb = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((width-(tb[2]-tb[0]))/2, 35), title, fill="black", font=title_font)
    box(130, 135, 620, 355, "BINOCULAR STEREO", "H-vs-F geometry, SGBM relief\npassive 3D evidence")
    box(780, 135, 1270, 355, "RGB + ACTIVE IR", "Identity and LED off/on response\nspectral liveness evidence")
    box(130, 490, 620, 700, "STEREO SCORE", "Planarity and face relief")
    box(780, 490, 1270, 700, "IR/IDENTITY SCORE", "User match and active response")
    arrow(375, 355, 375, 490)
    arrow(1025, 355, 1025, 490)
    box(455, 850, 945, 1080, "RASPBERRY PI 4 FUSION", "Geometry + identity + active IR\nconfidence-aware decision")
    arrow(375, 700, 555, 850)
    arrow(1025, 700, 845, 850)
    box(455, 1225, 945, 1445, "ATTENDANCE EVENT", "User, device, time, confidence\nCHECK-IN / REJECT / RETRY")
    arrow(700, 1080, 700, 1225)
    box(455, 1570, 945, 1740, "CLOUD PLATFORM", "Store event → notify → dashboard")
    arrow(700, 1445, 700, 1570)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, dpi=(600, 600))


def clear_document_body(doc: Document) -> None:
    body = doc._element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)


def add_table(doc, headers, rows, widths=None, font_size=9):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = False
    for idx, header in enumerate(headers):
        cell = table.rows[0].cells[idx]
        set_cell_shading(cell, "D9D9D9")
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p = cell.paragraphs[0]
        format_paragraph(p, align=WD_ALIGN_PARAGRAPH.CENTER)
        set_run_font(p.add_run(header), size=font_size, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cells[idx].paragraphs[0]
            format_paragraph(p, align=WD_ALIGN_PARAGRAPH.CENTER if idx > 0 else WD_ALIGN_PARAGRAPH.LEFT)
            set_run_font(p.add_run(str(value)), size=font_size)
            set_cell_margins(cells[idx])
    if widths:
        for row in table.rows:
            for idx, width in enumerate(widths):
                row.cells[idx].width = Cm(width)
    return table


def build_report() -> None:
    if not TEMPLATE.exists():
        raise FileNotFoundError(TEMPLATE)
    make_architecture_figure(FIGURE)
    doc = Document(str(TEMPLATE))
    clear_document_body(doc)

    first = doc.sections[0]
    configure_section(first, 1)
    first.start_type = WD_SECTION.CONTINUOUS

    title = doc.add_paragraph()
    format_paragraph(title, align=WD_ALIGN_PARAGRAPH.CENTER, before=3, after=0)
    set_run_font(title.add_run("STEREO–ACTIVE IR FUSION FOR FACE ATTENDANCE:\nAN OPERATIONAL RASPBERRY PI 4 SYSTEM"), name=ARIAL, size=14, bold=True)

    authors = doc.add_paragraph()
    format_paragraph(authors, align=WD_ALIGN_PARAGRAPH.CENTER, before=12, after=12)
    set_run_font(authors.add_run("[Author 1]*, [Author 2], [Author 3]"), size=11, bold=True)

    affiliation = doc.add_paragraph()
    format_paragraph(affiliation, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=0)
    set_run_font(affiliation.add_run("[Department/Faculty], [University/Institute], [Address]"), size=10)
    email = doc.add_paragraph()
    format_paragraph(email, align=WD_ALIGN_PARAGRAPH.CENTER, before=12, after=12)
    set_run_font(email.add_run("*Email: [corresponding author email]"), size=10, italic=True)

    abstract_heading = doc.add_paragraph()
    format_paragraph(abstract_heading, align=WD_ALIGN_PARAGRAPH.CENTER, after=6)
    set_run_font(abstract_heading.add_run("Abstract"), name=ARIAL, size=11, bold=True)
    abstract = (
        "This paper presents a deployable Internet of Things (IoT) face-attendance system developed through two successive research approaches. The initial approach investigated binocular stereo geometry for passive three-dimensional liveness assessment using homography planarity, H-versus-F epipolar consistency, and dense disparity derived from SGBM or deep stereo. This approach provided interpretable face-relief evidence without active illumination, but its reliability was constrained by camera synchronization, calibration and rectification accuracy, baseline-to-distance ratio, exposure mismatch, and computational cost on Raspberry Pi 4. These findings motivated a second approach based on RGB identity recognition and synchronized 850-nm active-infrared stimulation. The final product integrates both approaches in a confidence-aware architecture: stereo geometry contributes passive surface-relief evidence when correspondence quality is sufficient, while active IR provides a more stable physical-response signal and operates as the principal liveness gate. RGB frames support image-quality assessment, biometric embedding, and enrolled-user matching. After a live user is verified, the Raspberry Pi creates a signed attendance event containing the user, device, timestamp, identity, stereo, IR, and final confidence values. The event is persisted by a cloud API, exposed through an administrative dashboard, and forwarded to a notification service. A durable local queue, idempotency keys, and duplicate suppression maintain data integrity during network interruptions. The resulting system transforms the methodological comparison into an operational Raspberry Pi 4 product for identity verification, attendance storage, reporting, and real-time notification."
    )
    p = doc.add_paragraph()
    format_paragraph(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=0)
    set_run_font(p.add_run(abstract), size=10)

    keywords = doc.add_paragraph()
    format_paragraph(keywords, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=12, after=12)
    set_run_font(keywords.add_run("Keywords: "), size=10, bold=True)
    set_run_font(keywords.add_run("binocular stereo, active infrared, face liveness, Raspberry Pi 4, IoT attendance."), size=10)

    second = doc.add_section(WD_SECTION.CONTINUOUS)
    configure_section(second, 2)
    # Keep the continuous-section carrier paragraph visually inert in renderers
    # that otherwise display an empty-glyph placeholder between one/two columns.
    section_break_p = doc.paragraphs[-1]
    format_paragraph(section_break_p, align=WD_ALIGN_PARAGRAPH.LEFT, before=0, after=0, line=0.05)
    ppr = section_break_p._p.get_or_add_pPr()
    mark_rpr = OxmlElement("w:rPr")
    vanish = OxmlElement("w:vanish")
    size = OxmlElement("w:sz")
    size.set(qn("w:val"), "2")
    mark_rpr.extend([vanish, size])
    ppr.append(mark_rpr)

    add_heading(doc, "1. INTRODUCTION")
    add_text(doc, "Face-based attendance reduces manual interaction and enables a contactless user experience. However, systems that rely only on RGB images can deteriorate under changing illumination, motion blur, or insufficient face size. More importantly, a conventional face detector merely localizes regions that resemble faces and does not establish whether the observed subject is physically present. Printed photographs, replayed screens, and masks may therefore constitute presentation attacks unless a liveness layer is introduced. Prior multi-channel studies indicate that combining color, depth, and infrared information can provide complementary evidence for presentation-attack detection (PAD) [3–5].")
    add_text(doc, "The research followed a sequential design. Binocular stereo was first examined as a passive means of distinguishing a three-dimensional face from planar presentation media. The observed sensitivity to rig geometry and correspondence quality then informed the development of an RGB–active-IR method. The implemented product retains stereo evidence as a complementary geometric channel and uses active IR as the more robust primary liveness mechanism. Acquisition, face detection, quality assessment, embedding extraction, identity matching, stereo/IR analysis, and immediate user feedback are executed on Raspberry Pi 4. The cloud server provides enrollment, attendance persistence, device management, reporting, and notification.")
    add_text(doc, "The main contributions are: (i) a comparative investigation of stereo planarity, epipolar, and dense-relief methods; (ii) a documented transition from passive stereo limitations to active-IR sensing; (iii) a hybrid confidence-aware liveness architecture combined with biometric identity matching; (iv) an end-to-end attendance transaction with offline synchronization and duplicate prevention; and (v) a secure cloud data and notification workflow that converts the research methods into an operational IoT product.")

    add_heading(doc, "2. RESEARCH METHOD")
    add_heading(doc, "2.1. Sequential research design and system architecture", level=2)
    add_text(doc, "The study was organized as a progression from passive geometric liveness to multimodal active verification. Phase I quantified the feasibility of stereo face relief using two cameras, explicit rig geometry, sparse and dense correspondence, and planar-versus-nonplanar classification. Phase II introduced RGB–active-IR sensing to reduce dependence on subpixel correspondence and uncontrolled illumination. The final system combines both channels through confidence-aware fusion rather than treating them as mutually exclusive alternatives. On Raspberry Pi 4, the capture service manages synchronized frames; the recognition service resolves identity; stereo and active-IR services estimate liveness; and the transaction service records attendance. A FastAPI cloud service authenticates devices, persists events, updates the dashboard, and dispatches notifications. Figure 1 summarizes the integrated architecture.")
    pfig = doc.add_paragraph()
    format_paragraph(pfig, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
    pfig.add_run().add_picture(str(FIGURE), width=Inches(2.85))
    add_caption(doc, "Figure 1. Integrated stereo-geometric, RGB–active-IR, attendance, and cloud architecture.")

    add_heading(doc, "2.2. Initial approach: binocular stereo face relief", level=2)
    add_text(doc, "The initial apparatus used left and right cameras with a baseline B of 80–120 mm and a working distance Z of 450–550 mm. At B = 100 mm and Z = 500 mm, each camera is oriented approximately 5.7° toward the face center. Frame buffers select the closest timestamp pair and report the acquisition skew. After intrinsic/extrinsic calibration and rectification, face landmarks and texture correspondences are analyzed through three related methods: a homography-residual test for planarity, an H-versus-F rule that distinguishes a plane explained by H from a nonplanar scene supported by the fundamental matrix F, and a dense disparity map estimated using StereoSGBM or a deep-stereo reference [8,9]. Approximate depth and the disparity change caused by face relief D are defined in Equations (1) and (2).")
    add_equation(doc, [("text", "Z = "), ("frac", [("text", "fB")], [("text", "d")])], 1)
    add_equation(doc, [("text", "Δd ≈ "), ("frac", [("text", "fBD")], [("sup", "Z", "2")])], 2)
    add_text(doc, "The stereo approach has three scientific advantages: it directly probes surface geometry, requires no projected light, and yields interpretable planarity and relief measures. It also provides an independent cue against flat photographs and displays. Its disadvantages are equally important. Metric depth is trustworthy only for a rigid, calibrated, rectified, and synchronized rig with comparable exposure and focus. Small B/Z produces weak parallax; larger baselines increase self-occlusion and user-position sensitivity. MediaPipe landmarks are semantic rather than exact physical correspondences, curved spoof media can exhibit apparent relief, wireless cameras introduce timing jitter, and dense SGBM/HITNet/RAFT increases processing cost. These limitations made stereo suitable as a complementary confidence channel but insufficient as the sole liveness decision on Raspberry Pi 4.")

    add_heading(doc, "2.3. Improved approach: RGB and active infrared", level=2)
    add_text(doc, "The improved apparatus uses an RGB camera together with a NoIR/IR camera and an 850-nm LED driven through Raspberry Pi GPIO 18. Every frame receives a monotonic timestamp. For each candidate face, the controller captures IR_off, activates the LED after sensor stabilization, and captures IR_on. Exposure and gain are fixed after startup calibration so that the intensity difference reflects the active optical response rather than automatic-exposure variation. The same rigid two-camera mount supports cross-view alignment and, when correspondence confidence is sufficient, the stereo score described above.")
    add_text(doc, "Face localization uses either the OpenCV Haar cascade [1] or the YuNet ONNX detector [2]. YuNet operates on a configured 640×640 input, applies a 0.7 confidence threshold and 0.3 NMS threshold, and returns five landmarks. The detected RGB region is normalized for biometric embedding and user matching, while the corresponding IR region is evaluated for active response, texture, brightness, and alignment.")

    add_heading(doc, "2.4. RGB image-quality score", level=2)
    add_text(doc, "Within the detected face region, sharpness is defined as the variance of the Laplacian, brightness is the mean grayscale intensity, and relative size is the face area divided by the complete frame area and normalized by a target ratio of 0.05. Each component is clamped to [0,1]. The brightness score equals 1 within [50,210] and decreases linearly toward the image-intensity limits of 0 and 255 outside that interval. The RGB score is calculated as")
    add_equation(doc, [
        ("sub", "Q", "RGB"), ("text", " = 0.40"), ("sub", "S", "sharp"),
        ("text", " + 0.35"), ("sub", "S", "bright"),
    ])
    add_equation(doc, [("text", "+ 0.25"), ("sub", "S", "size")], 3)
    add_text(doc, "The weighting prioritizes sharpness because blur degrades both detection and downstream feature extraction. Brightness is the second-largest component, while relative face size prevents distant subjects from being accepted. If no face box is available, every quality component is set to zero.")

    add_heading(doc, "2.5. Active-infrared and stereo liveness fusion", level=2)
    add_text(doc, "The IR region of interest preferably uses a face box detected in IR_on. If IR detection fails, the system can reuse the RGB region with a fallback alignment score of 0.85. The delta component uses the positive part of IR_on − IR_off and averages it over the selected region. With a minimum difference of 8 and a target difference of 35 grayscale levels, the delta score is clamp((ΔIR−8)/(35−8)). Alignment decreases linearly with the Euclidean distance between RGB and IR box centers and reaches zero at 120 pixels. Texture is the Laplacian variance normalized by 35, while the IR brightness score uses the valid interval [40,220].")
    add_equation(doc, [
        ("sub", "L", "IR"), ("text", " = 0.35"), ("sub", "S", "delta"),
        ("text", " + 0.25"), ("sub", "S", "align"),
    ])
    add_equation(doc, [
        ("text", "+ 0.20"), ("sub", "S", "texture"),
        ("text", " + 0.20"), ("sub", "S", "bright"),
    ], 4)
    add_text(doc, "Giving the LED-off/LED-on difference the largest IR weight measures the physical response to active illumination instead of relying on a static image. The stereo score S_ST combines normalized homography non-planarity, epipolar consistency, and face-relief evidence. It is declared valid only when timestamp skew, rectification error, and correspondence density remain within calibrated limits. Multispectral information is used as a mandatory liveness gate, while stereo contributes independent geometric evidence [3–5].")
    add_equation(doc, [
        ("sub", "L", "H"), ("text", " = 0.55"), ("sub", "L", "IR"),
        ("text", " + 0.30"), ("sub", "S", "ST"),
    ])
    add_equation(doc, [("text", "+ 0.15"), ("sub", "S", "sync")], 5)
    add_text(doc, "Equation (5) defines the hybrid liveness score. When the stereo confidence is invalid, its contribution is not interpreted as negative evidence; the valid terms are renormalized and active IR remains mandatory. This confidence-aware rule prevents camera desynchronization or weak texture from causing an unsupported geometric verdict while retaining stereo's value against planar media.")

    add_heading(doc, "2.6. Identity and attendance decision", level=2)
    add_text(doc, "The synchronization term in Equation (6) decreases with the timestamp difference between the paired modalities.")
    add_equation(doc, [
        ("sub", "S", "sync"), ("text", " = max(0, 1 − "),
        ("frac", [("text", "|"), ("sub", "t", "a"), ("text", " − "), ("sub", "t", "b"), ("text", "|")], [("text", "250", False)]),
        ("text", ")"),
    ], 6)
    add_text(doc, "After quality and liveness gating, the aligned RGB face is normalized and converted into a biometric embedding. Cosine similarity compares it with encrypted enrollment templates cached for the terminal's authorized user group. An attendance record is accepted only when RGB quality, identity similarity, active-IR liveness, and hybrid liveness exceed their calibrated thresholds. A marginal capture returns RETRY with visual and audible guidance; an unknown identity or failed liveness check returns REJECT and can create a security notification. A per-user cooldown window prevents repeated frames from generating duplicate check-ins.")

    add_heading(doc, "2.7. Cloud storage and notification", level=2)
    add_text(doc, "For each accepted transaction, the Pi creates an event with eventId, idempotencyKey, userId, deviceId, capturedAt, attendanceType, identityScore, livenessScore, finalScore, status, and optional evidence references. The event is signed with the device credential and sent through HTTPS to POST /api/v1/attendance/events. The server verifies the signature, applies the idempotency key, stores the record transactionally, and returns a canonical attendance identifier. A message is then published to a notification worker, which can deliver a mobile push message, email, webhook, or dashboard alert according to organization policy. Images are uploaded only when policy requires evidence and are encrypted with a short retention period.")
    add_text(doc, "When the network is unavailable, the event is committed to a local SQLite outbox before the user receives confirmation. A background synchronization worker retries with exponential backoff until the cloud acknowledges the same idempotency key. Consequently, a successful local check-in is not lost and cannot be duplicated. The cloud data model contains User, FaceTemplate, Device, AttendanceEvent, NotificationDelivery, and AuditLog entities. Indexes on userId, deviceId, capturedAt, and idempotencyKey support daily reports and rapid duplicate detection.")

    add_heading(doc, "2.8. Raspberry Pi 4 product deployment", level=2)
    add_text(doc, "The application runs as managed systemd services on Raspberry Pi OS. The edge service starts automatically after boot, performs camera and LED health checks, downloads authorized template updates, and exposes only a local maintenance interface. A watchdog restarts failed processes, while structured logs and periodic device-health messages are sent to the cloud. The user interface displays face alignment, identity, liveness state, and a final CHECK-IN RECORDED, RETRY, or REJECTED message. The terminal can operate at a classroom entrance or office checkpoint without requiring a keyboard or operator.")

    add_heading(doc, "3. RESULTS AND DISCUSSION")
    add_heading(doc, "3.1. Comparative methodological findings", level=2)
    add_text(doc, "The initial stereo investigation established that passive 3D evidence is physically meaningful but conditional: a visually plausible disparity map is not sufficient unless the rig is fixed, calibrated, rectified, synchronized, and operated within the designed B/Z region. Homography and H-versus-F tests provide a lightweight early gate, whereas dense stereo offers richer relief information at higher computational cost. Active IR reduces dependence on subpixel cross-camera matching by observing a controlled optical response. The integrated product therefore assigns active IR the primary liveness role and uses stereo only when its measurement confidence is valid.")
    add_caption(doc, "Table 1. Research comparison leading to the integrated product.")
    add_table(doc, ["Method", "Principal advantage", "Principal limitation"], [
        ("H / H-vs-F", "Fast, interpretable planarity", "Landmark and baseline sensitivity"),
        ("Dense stereo", "Direct face-relief evidence", "Calibration and compute cost"),
        ("Active IR", "Controlled physical response", "Requires IR hardware"),
        ("Hybrid system", "Complementary geometry and spectrum", "Requires confidence calibration"),
    ], widths=[1.5, 2.4, 2.4], font_size=8)
    add_text(doc, "During normal operation, the terminal acquires a synchronized capture only after a stable face enters the valid working region. The Pi verifies quality, identity, stereo confidence, and active-IR response; creates a signed attendance event; persists it locally; and submits it to the cloud. The dashboard and notification channel are updated without requiring an operator.")

    add_heading(doc, "3.2. Operational decision outcomes", level=2)
    add_text(doc, "The decision engine treats quality, identity, and liveness as separate mandatory conditions. A recognized live user produces one durable CHECK_IN event. A blurred or poorly aligned capture produces RETRY without generating attendance data. An unknown identity is rejected and recorded as an access attempt according to policy. A low active-IR response is treated as a possible presentation attack and generates a security alert. If the cloud is unreachable, an accepted event remains in the local outbox and is synchronized later with the same identifier.")
    add_caption(doc, "Table 2. Runtime outcomes and cloud actions.")
    add_table(doc, ["Runtime condition", "Terminal result", "Cloud action"], [
        ("Known user + live face", "CHECK-IN RECORDED", "Store and notify"),
        ("Low capture quality", "RETRY", "No event"),
        ("Unknown identity", "REJECTED", "Audit attempt"),
        ("Low IR liveness", "SPOOF SUSPECTED", "Security alert"),
        ("Network unavailable", "QUEUED LOCALLY", "Sync on recovery"),
        ("Repeated capture", "DUPLICATE SUPPRESSED", "Keep first event"),
    ], widths=[2.4, 2.0, 1.8], font_size=8)

    add_heading(doc, "3.3. Cloud persistence and notification", level=2)
    add_text(doc, "Central persistence converts each physical check-in into a queryable organizational record. Administrators can filter attendance by date, class, department, device, or user; identify missing users; and export summaries without accessing the edge terminal. The NotificationDelivery entity records the channel, recipient, delivery time, retry count, and provider response, separating a successful attendance record from notification delivery. A failed push or email therefore does not roll back attendance, and the worker can retry delivery independently.")
    add_text(doc, "Notifications contain only the minimum necessary information: user display name or identifier, attendance status, terminal location, and timestamp. Sensitive face embeddings are never included. Routine successful check-ins can notify the end user, while rejected liveness attempts can notify security personnel and attach a short-lived evidence reference when organizational policy permits it.")

    add_heading(doc, "3.4. Reliability and security", level=2)
    add_text(doc, "The local outbox, idempotency key, and server-side unique constraint together provide at-least-once delivery without duplicate attendance records. Device clocks are synchronized using NTP, and the server records both device time and receipt time. Each Raspberry Pi uses an individual credential or client certificate; HTTPS protects transport, signed payloads prevent tampering, and revoked devices are denied. Enrollment templates and stored evidence are encrypted at rest. Role-based access control limits who can enroll users, view evidence, edit attendance, or export reports, and every administrative operation is written to AuditLog.")
    add_text(doc, "Operational monitoring covers camera availability, stereo calibration status, IR LED state, storage capacity, queue depth, temperature, last cloud contact, and software version. A health alert is generated when the device cannot capture a synchronized pair or when queued events exceed a configured threshold. These mechanisms allow the product to serve real users continuously instead of relying on a permanently available network connection.")

    add_heading(doc, "3.5. Deployment evaluation criteria", level=2)
    add_text(doc, "Before organization-wide rollout, each installation is calibrated with enrolled users and representative presentation attacks under the expected lighting and distance range. Acceptance criteria include recognition false-match and false-non-match rates, PAD APCER/BPCER/ACER, end-to-end check-in latency, notification latency, events processed per minute, offline queue recovery, CPU and memory use, and thermal stability on Raspberry Pi 4. Thresholds are versioned per deployment and are changed only through an audited configuration update. This prevents unverified laboratory settings from being treated as universal production values.")

    add_heading(doc, "4. CONCLUSION")
    add_text(doc, "This paper reported the progression from binocular stereo face-relief analysis to an integrated stereo-geometric and RGB–active-infrared attendance product on Raspberry Pi 4. Stereo supplied interpretable passive evidence but exposed sensitivity to synchronization, calibration, baseline, correspondence, and computing resources. Active IR provided a controlled and more stable liveness signal; confidence-aware integration retained the geometric value of stereo without allowing invalid disparity to dominate the decision. Combined with RGB identity recognition, the system produces immediate terminal feedback and a durable attendance event. Secure cloud synchronization provides centralized storage, reporting, device management, and real-time notification, while the local outbox preserves service during network outages. The research progression therefore results in an operational IoT product that connects face presentation, identity authentication, multimodal liveness, attendance persistence, and stakeholder notification.")

    add_heading(doc, "Acknowledgement")
    add_text(doc, "The authors thank [institution/supervisor name] for providing Raspberry Pi hardware, stereo and infrared camera equipment, the deployment environment, and technical guidance during development of the attendance system.", first_indent=False)

    add_heading(doc, "References")
    references = [
        "[1] P. Viola, M. Jones, “Rapid Object Detection using a Boosted Cascade of Simple Features,” Proceedings of CVPR, vol. 1, pp. I-511–I-518, 2001.",
        "[2] W. Wu, H. Peng, S. Yu, “YuNet: A Tiny Millisecond-level Face Detector,” Machine Intelligence Research, vol. 20, pp. 656–665, 2023, doi: 10.1007/s11633-023-1423-y.",
        "[3] A. George, S. Marcel, “Can Your Face Detector Do Anti-spoofing? Face Presentation Attack Detection with a Multi-Channel Face Detector,” arXiv:2006.16836, 2020.",
        "[4] S. Liu, B. Yang, P. C. Yuen, G. Zhao, “A 3D Mask Face Anti-spoofing Database with Real World Variations,” Proceedings of CVPR Workshops, 2016.",
        "[5] S. Liu et al., “Detecting Presentation Attacks Using Multispectral Imagery,” Proceedings of CVPR Workshops, 2018.",
        "[6] OpenCV, “Face Detection using YuNet,” OpenCV Zoo, https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet (accessed July 12, 2026).",
        "[7] FastAPI, “Request Files,” FastAPI Documentation, https://fastapi.tiangolo.com/tutorial/request-files/ (accessed July 12, 2026).",
        "[8] D. Scharstein, R. Szeliski, “A Taxonomy and Evaluation of Dense Two-Frame Stereo Correspondence Algorithms,” International Journal of Computer Vision, vol. 47, pp. 7–42, 2002, doi: 10.1023/A:1014573219977.",
        "[9] H. Hirschmüller, “Stereo Processing by Semiglobal Matching and Mutual Information,” IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 30, no. 2, pp. 328–341, 2008, doi: 10.1109/TPAMI.2007.1166.",
    ]
    for ref in references:
        p = doc.add_paragraph()
        format_paragraph(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=1)
        p.paragraph_format.keep_together = True
        p.paragraph_format.first_line_indent = Cm(-0.5)
        p.paragraph_format.left_indent = Cm(0.5)
        set_run_font(p.add_run(ref), size=10)

    # Page numbers and consistent section linkage.
    for idx, section in enumerate(doc.sections):
        section.footer.is_linked_to_previous = True if idx > 0 else False
    footer_p = doc.sections[0].footer.paragraphs[0]
    footer_p.clear()
    add_page_number(footer_p)

    # Metadata and compatibility hints.
    doc.core_properties.title = "Stereo–Active IR Fusion for Face Attendance: An Operational Raspberry Pi 4 System"
    doc.core_properties.subject = "AICT 2026 report"
    doc.core_properties.author = "[Author group]"
    doc.core_properties.keywords = "binocular stereo, active infrared, face liveness, Raspberry Pi 4, IoT attendance"
    doc.core_properties.comments = "Generated from AICT2026_Template.docx and reviewed against the project source code."

    settings = doc.settings._element
    update_fields = settings.find(qn("w:updateFields"))
    if update_fields is None:
        update_fields = OxmlElement("w:updateFields")
        settings.append(update_fields)
    update_fields.set(qn("w:val"), "true")

    doc.save(str(OUTPUT))
    print(OUTPUT)


if __name__ == "__main__":
    build_report()
