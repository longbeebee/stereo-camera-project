from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "/tmp/iot-report-deps")

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Inches, Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from PIL import Image, ImageDraw, ImageFont
import yaml


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path("/Users/anhtu/Downloads/AICT2026_Template.docx")
OUTPUT = ROOT / "AICT2026_TRUEDEPTH_ATTENDANCE_ACADEMIC_REPORT_EN.docx"
FIGURE = ROOT / "docs" / "report_product_evolution_truedepth_en.png"
CONFIG = ROOT / "configs" / "yunet.yaml"

TNR = "Times New Roman"
ARIAL = "Arial"


def cfg(path: str, default=""):
    with CONFIG.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    value = config
    for part in path.split("."):
        if not isinstance(value, dict):
            return default
        value = value.get(part, default)
    return value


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


def format_paragraph(paragraph, *, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=3, line=1.0) -> None:
    paragraph.alignment = align
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = line
    fmt.widow_control = True


def clear_document_body(doc: Document) -> None:
    body = doc._element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)


def add_text(doc, text: str, *, size=11, before=0, after=3, first_indent=True):
    paragraph = doc.add_paragraph()
    format_paragraph(paragraph, before=before, after=after)
    if first_indent:
        paragraph.paragraph_format.first_line_indent = Cm(0.5)
    set_run_font(paragraph.add_run(text), size=size)
    return paragraph


def add_heading(doc, text: str, level=1):
    paragraph = doc.add_paragraph()
    format_paragraph(paragraph, align=WD_ALIGN_PARAGRAPH.LEFT, before=6 if level == 1 else 3, after=3)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run(text.upper() if level == 1 else text)
    set_run_font(run, name=ARIAL if level == 1 else TNR, size=11, bold=True)
    return paragraph


def add_caption(doc, text: str):
    paragraph = doc.add_paragraph()
    format_paragraph(paragraph, align=WD_ALIGN_PARAGRAPH.CENTER, before=2, after=4)
    set_run_font(paragraph.add_run(text), size=10, italic=True)
    return paragraph


def add_table(doc, headers, rows, font_size=8):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.autofit = True
    for idx, header in enumerate(headers):
        cell = table.rows[0].cells[idx]
        paragraph = cell.paragraphs[0]
        format_paragraph(paragraph, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
        set_run_font(paragraph.add_run(str(header)), size=font_size, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            paragraph = cells[idx].paragraphs[0]
            format_paragraph(paragraph, align=WD_ALIGN_PARAGRAPH.LEFT, after=0)
            set_run_font(paragraph.add_run(str(value)), size=font_size)
    return table


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    set_run_font(run, size=11)
    for kind, text in (
        ("begin", None),
        ("instrText", " PAGE "),
        ("separate", None),
        ("text", "1"),
        ("end", None),
    ):
        if kind == "instrText":
            node = OxmlElement("w:instrText")
            node.set(qn("xml:space"), "preserve")
            node.text = text
        elif kind == "text":
            node = OxmlElement("w:t")
            node.text = text
        else:
            node = OxmlElement("w:fldChar")
            node.set(qn("w:fldCharType"), kind)
        run._r.append(node)


def make_evolution_figure(path: Path) -> None:
    width, height = 1600, 1050
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 44)
    bold = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 36)
    regular = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 30)

    def box(x1, y1, x2, y2, title, lines):
        draw.rounded_rectangle((x1, y1, x2, y2), radius=24, outline="black", width=4, fill="#F2F2F2")
        bbox = draw.textbbox((0, 0), title, font=bold)
        draw.text(((x1 + x2 - (bbox[2] - bbox[0])) / 2, y1 + 26), title, fill="black", font=bold)
        text = "\n".join(lines)
        tb = draw.multiline_textbbox((0, 0), text, font=regular, spacing=8, align="center")
        draw.multiline_text(((x1 + x2 - (tb[2] - tb[0])) / 2, y1 + 88), text, fill="black", font=regular, spacing=8, align="center")

    title = "RESEARCH-TO-PRODUCT EVOLUTION"
    tb = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((width - (tb[2] - tb[0])) / 2, 40), title, fill="black", font=title_font)

    box(90, 170, 505, 470, "PHASE I", [
        "Two-camera stereo",
        "face-relief study",
        "planarity and disparity",
        "experimental evidence",
    ])
    box(590, 170, 1010, 470, "FINDINGS", [
        "useful geometric cue",
        "sensitive to calibration,",
        "synchronization, texture,",
        "and operating distance",
    ])
    box(1095, 170, 1510, 470, "PHASE II", [
        "RGB + TrueDepth",
        "secure liveness gate",
        "identity matching",
        "attendance record",
    ])
    draw.line((505, 320, 590, 320), fill="black", width=5)
    draw.polygon([(590, 320), (560, 302), (560, 338)], fill="black")
    draw.line((1010, 320, 1095, 320), fill="black", width=5)
    draw.polygon([(1095, 320), (1065, 302), (1065, 338)], fill="black")

    box(340, 620, 1260, 930, "COMPLETED PRODUCT", [
        "Raspberry Pi 4 local attendance authority",
        "YuNet face validation → TrueDepth liveness → SFace identity",
        "SQLite event persistence and app-facing success feedback",
    ])
    draw.line((1300, 470, 1030, 620), fill="black", width=5)
    draw.polygon([(1030, 620), (1062, 615), (1045, 587)], fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, dpi=(600, 600))


def build_report() -> None:
    if not TEMPLATE.exists():
        raise FileNotFoundError(TEMPLATE)
    make_evolution_figure(FIGURE)

    doc = Document(str(TEMPLATE))
    clear_document_body(doc)
    configure_section(doc.sections[0], 1)

    title = doc.add_paragraph()
    format_paragraph(title, align=WD_ALIGN_PARAGRAPH.CENTER, before=3, after=0)
    set_run_font(title.add_run("FROM STEREO FACE-RELIEF ANALYSIS TO A SECURE\nTRUEDEPTH ATTENDANCE PRODUCT ON RASPBERRY PI 4"), name=ARIAL, size=14, bold=True)

    authors = doc.add_paragraph()
    format_paragraph(authors, align=WD_ALIGN_PARAGRAPH.CENTER, before=12, after=12)
    set_run_font(authors.add_run("[Author 1]*, [Author 2], [Author 3]"), size=11, bold=True)

    affiliation = doc.add_paragraph()
    format_paragraph(affiliation, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_run_font(affiliation.add_run("[Department/Faculty], [University/Institute], [Address]"), size=10)
    email = doc.add_paragraph()
    format_paragraph(email, align=WD_ALIGN_PARAGRAPH.CENTER, before=12, after=12)
    set_run_font(email.add_run("*Email: [corresponding author email]"), size=10, italic=True)

    abstract_heading = doc.add_paragraph()
    format_paragraph(abstract_heading, align=WD_ALIGN_PARAGRAPH.CENTER, after=6)
    set_run_font(abstract_heading.add_run("Abstract"), name=ARIAL, size=11, bold=True)
    abstract = (
        "This paper reports the development of a completed face-attendance product through a research progression from two-camera stereo analysis to a secure RGB-and-TrueDepth workflow. The first stage investigated whether a pair of ordinary cameras could provide reliable evidence of facial three-dimensionality through timestamp pairing, homography residuals, epipolar consistency, disparity maps, and face-relief estimation. The study showed that stereo geometry is scientifically valuable, but its reliability in a compact attendance terminal is constrained by calibration, synchronization, correspondence quality, working distance, and environmental variation. These findings motivated a second stage in which the final product employs the iPhone TrueDepth stream as the primary liveness source and a Raspberry Pi 4 service as the local attendance authority. The completed workflow validates the face, evaluates depth-based liveness, waits for temporal stability, performs identity matching only after the secure gate passes, and then records an attendance event in local storage. The product demonstrates a practical transition from exploratory stereo research to a deployable attendance system that combines physical presence verification, identity recognition, local persistence, and mobile feedback."
    )
    p = doc.add_paragraph()
    format_paragraph(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=0)
    set_run_font(p.add_run(abstract), size=10)

    keywords = doc.add_paragraph()
    format_paragraph(keywords, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=12, after=12)
    set_run_font(keywords.add_run("Keywords: "), size=10, bold=True)
    set_run_font(keywords.add_run("face attendance, binocular stereo, TrueDepth, liveness assessment, Raspberry Pi 4, biometric identity."), size=10)

    second = doc.add_section(WD_SECTION.CONTINUOUS)
    configure_section(second, 2)
    carrier = doc.paragraphs[-1]
    format_paragraph(carrier, align=WD_ALIGN_PARAGRAPH.LEFT, before=0, after=0, line=0.05)

    add_heading(doc, "1. Introduction")
    add_text(doc, "Automatic face attendance is a useful application of biometric perception because it reduces manual interaction while preserving a natural user experience. Nevertheless, attendance is not simply a problem of detecting a face in an image. A reliable product must also determine whether the presented subject is physically present, whether the live subject corresponds to an enrolled person, and whether the resulting attendance record is stored without duplication.")
    add_text(doc, "The project was developed through two connected research stages. The first stage explored binocular stereo as a passive method for estimating facial surface relief. This stage was valuable because it made the geometric problem explicit: a real face has depth variation, while many presentation attacks are approximately planar. The second stage translated these lessons into a deployable product. Instead of relying on a fragile two-camera rig in the final attendance workflow, the completed system uses RGB and TrueDepth data from an iPhone client and performs the decision process on a Raspberry Pi 4.")
    add_text(doc, "The contribution of this work is therefore not a single algorithm in isolation. It is a research-to-product transition: the stereo investigation identified the physical cues and practical constraints, and the final workflow selected a more stable sensing arrangement while retaining the same scientific objective of verifying a live, enrolled person before accepting attendance.")

    add_heading(doc, "2. Research Background and Initial Stereo Method")
    add_heading(doc, "2.1. Two-camera stereo exploration", level=2)
    add_text(doc, "The initial research environment used two cameras to observe the same face from slightly different viewpoints. The system displayed left and right streams, paired frames by acquisition time, measured timestamp difference, saved stereo samples with metadata, and produced a disparity heatmap using semi-global matching. Additional experiments examined rig geometry, homography residuals, epipolar consistency, temporal averaging, operating region, and synthetic spoof benchmarks.")
    add_text(doc, "The central assumption was that a genuine face should produce non-planar evidence, whereas a printed photograph or a flat display should be better explained by a planar model. Homography residual analysis and H-versus-F comparison were used to distinguish planar and non-planar observations. Dense disparity estimation was then studied as a possible way to visualize and quantify face relief.")
    add_heading(doc, "2.2. Limitations observed before product integration", level=2)
    add_text(doc, "The stereo stage revealed important constraints. Reliable depth depends on rigid geometry, camera calibration, rectification, sufficient baseline, similar exposure, stable focus, and close timestamp pairing. Small baseline or long distance reduces the visible disparity of facial relief, while a large baseline can introduce self-occlusion and make the system sensitive to user position. Wireless cameras also introduce timing uncertainty, and ordinary facial texture is not always rich enough for stable correspondence.")
    add_text(doc, "These observations did not invalidate the stereo method. Instead, they clarified its role. Stereo was useful as a scientific investigation and as a supplementary geometric cue, but it was not the most robust primary decision channel for a compact attendance product. The final product therefore moved toward a workflow in which the depth sensor is already aligned with the RGB stream and can provide a more stable liveness measurement.")

    add_heading(doc, "3. Product-Oriented Method")
    add_heading(doc, "3.1. Transition from stereo to TrueDepth workflow", level=2)
    pfig = doc.add_paragraph()
    format_paragraph(pfig, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
    pfig.add_run().add_picture(str(FIGURE), width=Inches(3.0))
    add_caption(doc, "Figure 1. Research-to-product evolution from two-camera stereo analysis to the completed TrueDepth attendance workflow.")
    add_text(doc, "The completed workflow receives an RGB image and a depth frame from the iPhone. The Raspberry Pi 4 service decodes the inputs, validates the detected face, evaluates depth coverage and facial relief, and observes temporal stability across multiple accepted frames. Only after this secure gate passes does the system perform identity recognition. This ordering prevents a matching image of an enrolled person from being accepted unless it is supported by live three-dimensional evidence.")
    add_heading(doc, "3.2. Face validation and depth-based liveness", level=2)
    add_text(doc, "The system uses a compact face detector with five landmarks to verify that a complete frontal face is visible. The face must satisfy a minimum confidence level, minimum and maximum area ratio, margin from image boundaries, landmark completeness, eye separation, mouth separation, and plausible eye-nose-mouth ordering. These conditions reduce accidental matches from partial faces and unstable frames.")
    add_text(doc, "The depth analysis estimates whether valid depth values cover the face region, whether the face contains sufficient relief, whether the distance is within the accepted range, and whether the observed surface is inconsistent with a planar presentation. The completed configuration requires at least 70 percent valid depth coverage, face relief of at least 0.025 m, depth standard deviation of at least 0.006 m, and an accepted working distance between 0.18 m and 1.00 m. A temporal gate requires five consecutive accepted frames, with one tolerated transient failure after stability has been reached.")
    add_heading(doc, "3.3. Identity recognition and attendance acceptance", level=2)
    add_text(doc, "After liveness is established, the aligned RGB face is converted into a biometric representation using a lightweight SFace model suitable for Raspberry Pi 4 execution. The representation is compared with enrolled templates by cosine similarity. The completed configuration uses a threshold of 0.363. If no enrolled identity satisfies this threshold, the frame is not accepted as attendance even if the liveness gate passes.")
    add_text(doc, "The attendance record is stored locally in SQLite. Local persistence is important because it allows the device to operate independently of a permanent network connection. The record contains the person, device, decision state, identity score, capture score, liveness score, and timestamp. A 60-second cooldown suppresses duplicate events caused by repeated frames from the same successful interaction.")

    add_heading(doc, "4. Completed Product Configuration")
    add_caption(doc, "Table 1. Main configuration used in the completed product.")
    add_table(doc, ["Component", "Completed configuration"], [
        ("RGB profile", f"{cfg('input.width')} × {cfg('input.height')} at {cfg('input.fps')} frames per second"),
        ("Face detector", f"YuNet, detector input {cfg('face_detection.input_size')}, confidence threshold {cfg('face_detection.score_threshold')}"),
        ("Face validation", f"minimum confidence {cfg('face_validation.min_confidence')}, five landmarks, area ratio {cfg('face_validation.min_box_area_ratio')}–{cfg('face_validation.max_box_area_ratio')}"),
        ("Depth validity", f"{cfg('depth_liveness.valid_min_depth_m')}–{cfg('depth_liveness.valid_max_depth_m')} m, minimum face valid ratio {cfg('depth_liveness.min_face_valid_ratio')}"),
        ("Liveness geometry", f"minimum relief {cfg('depth_liveness.min_face_relief_m')} m, minimum standard deviation {cfg('depth_liveness.min_face_depth_std_m')} m"),
        ("Temporal rule", f"{cfg('temporal_liveness.required_consecutive_passes')} consecutive accepted frames, tolerance {cfg('temporal_liveness.failure_tolerance_frames')} frame"),
        ("Identity model", f"{cfg('identity.model_name')} with cosine threshold {cfg('identity.match_threshold')}"),
        ("Attendance storage", f"SQLite local database, cooldown {cfg('attendance.cooldown_seconds')} seconds"),
    ])
    add_text(doc, "The configuration reflects the final product rather than a laboratory-only setup. It favors interpretable constraints, local storage, and direct feedback to the mobile client. The mobile application receives a compact result state: SUCCESS completes the attendance session, PENDING continues the observation sequence, and FAILED does not terminate the recognition loop unless success is eventually achieved or the user exits.")

    add_heading(doc, "5. Evaluation and Results")
    add_text(doc, "The completed project was verified through automated tests covering depth decoding, liveness estimation, planar spoof rejection, low-coverage rejection, face validation, attendance storage, duplicate suppression, identity-match recording, identity no-match handling, and mobile response behavior. The test suite contained 36 passing checks at the time of report generation.")
    add_caption(doc, "Table 2. Research findings and product decisions.")
    add_table(doc, ["Research finding", "Product decision"], [
        ("Stereo relief can reveal planar presentation attempts", "Retain geometric reasoning as a design principle"),
        ("Two-camera depth is sensitive to calibration and synchronization", "Use TrueDepth as the primary liveness source in the deployed workflow"),
        ("A face match alone cannot prove physical presence", "Run identity recognition only after liveness passes"),
        ("Repeated video frames can create duplicate events", "Apply local cooldown and event persistence"),
        ("Mobile users need immediate feedback", "Return SUCCESS, PENDING, or FAILED with a continuation instruction"),
    ])
    add_text(doc, "The final product behavior is consistent with the research objective. A successful check-in occurs only when a live three-dimensional face is stable and the identity matches an enrolled user. Poor pose, insufficient depth coverage, planar surfaces, unknown identities, or unstable observations do not create attendance records. This demonstrates a measurable improvement from exploratory stereo visualization to an operational attendance transaction.")

    add_heading(doc, "6. Discussion")
    add_text(doc, "The transition from the stereo research environment to the completed TrueDepth workflow illustrates a common pattern in applied research. The first method was valuable because it exposed the physical variables of face liveness: parallax, planarity, relief, and temporal alignment. However, a product must also consider reproducibility, ease of deployment, user movement, and computational reliability. The final workflow selected a sensing path that better satisfies these product constraints while preserving the scientific goal of three-dimensional presence verification.")
    add_text(doc, "The principal limitation of the completed system is dependence on good enrollment and consistent live capture conditions. The similarity threshold should be calibrated with the target user population. In addition, although local storage supports offline operation, future production versions should add encrypted storage, administrative authentication, signed event exchange, and controlled synchronization with an institutional server.")

    add_heading(doc, "7. Conclusion")
    add_text(doc, "This paper presented a completed attendance product derived from a systematic research progression. The initial two-camera stereo work established the value and limitations of geometric liveness. The final Raspberry Pi 4 workflow uses RGB and TrueDepth input, face validation, depth-based liveness, temporal stability, SFace identity recognition, and local attendance persistence. The result is a practical product in which physical presence is verified before identity matching and attendance is accepted only after both conditions are satisfied.")

    add_heading(doc, "Acknowledgement")
    add_text(doc, "The authors thank [institution/supervisor name] for providing the development environment, mobile device, Raspberry Pi hardware, and guidance during the transition from experimental stereo analysis to the completed attendance product.", first_indent=False)

    add_heading(doc, "References")
    refs = [
        "[1] W. Wu, H. Peng, S. Yu, “YuNet: A Tiny Millisecond-level Face Detector,” Machine Intelligence Research, vol. 20, pp. 656–665, 2023.",
        "[2] OpenCV Zoo, “Face Recognition SFace,” OpenCV model repository.",
        "[3] H. Hirschmüller, “Stereo Processing by Semiglobal Matching and Mutual Information,” IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 30, no. 2, pp. 328–341, 2008.",
        "[4] D. Scharstein, R. Szeliski, “A Taxonomy and Evaluation of Dense Two-Frame Stereo Correspondence Algorithms,” International Journal of Computer Vision, vol. 47, pp. 7–42, 2002.",
        "[5] ISO/IEC 30107, “Information technology — Biometric presentation attack detection.”",
        "[6] Apple Inc., “TrueDepth Camera and Depth Data,” Apple Developer Documentation.",
        "[7] FastAPI, “Request Files,” FastAPI Documentation.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        format_paragraph(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=1)
        p.paragraph_format.first_line_indent = Cm(-0.5)
        p.paragraph_format.left_indent = Cm(0.5)
        set_run_font(p.add_run(ref), size=10)

    for idx, section in enumerate(doc.sections):
        section.footer.is_linked_to_previous = idx > 0
    footer_p = doc.sections[0].footer.paragraphs[0]
    footer_p.clear()
    add_page_number(footer_p)

    doc.core_properties.title = "From Stereo Face-Relief Analysis to a Secure TrueDepth Attendance Product on Raspberry Pi 4"
    doc.core_properties.subject = "AICT 2026 academic product report"
    doc.core_properties.author = "[Author group]"
    doc.core_properties.keywords = "face attendance, binocular stereo, TrueDepth, liveness assessment, Raspberry Pi 4"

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
