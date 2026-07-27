from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(sys.argv[1])
OUTPUT = Path(sys.argv[2])
FIGURE = (ROOT / "docs" / "report_architecture_hybrid_stereo_ir_en.png").resolve()

html = SOURCE.read_text(encoding="utf-8")

# Cocoa's DOCX-to-HTML exporter inherits revision-level bold/italic markers
# from the conference template. Strip those presentational tags and rebuild
# the intended paper typography with explicit print CSS.
html = re.sub(r"</?[bi]>", "", html)

body_start = html.index("<body>") + len("<body>")
body_end = html.index("</body>")
body = html[body_start:body_end]
intro_marker = '<p class="p9">1. INTRODUCTION</p>'
front, paper = body.split(intro_marker, 1)
paper = intro_marker + paper
paper = paper.replace('<p class="p9">REFERENCES</p>', '<p class="p9 references-heading">REFERENCES</p>', 1)

figure_markup = (
    '<div class="report-figure">'
    f'<img src="{FIGURE.as_uri()}" alt="RGB and active-IR edge architecture">'
    '</div>'
)
paper = paper.replace('<p class="p12"><br></p>', figure_markup, 1)

equations = [
    '<div class="equation"><math display="block"><mrow><mi>Z</mi><mo>=</mo><mfrac><mrow><mi>f</mi><mi>B</mi></mrow><mi>d</mi></mfrac></mrow></math><span>(1)</span></div>',
    '<div class="equation"><math display="block"><mrow><mi>Δd</mi><mo>≈</mo><mfrac><mrow><mi>f</mi><mi>B</mi><mi>D</mi></mrow><msup><mi>Z</mi><mn>2</mn></msup></mfrac></mrow></math><span>(2)</span></div>',
    '<div class="equation line-first"><math display="block"><mrow><msub><mi>Q</mi><mtext>RGB</mtext></msub><mo>=</mo><mn>0.40</mn><msub><mi>S</mi><mtext>sharp</mtext></msub><mo>+</mo><mn>0.35</mn><msub><mi>S</mi><mtext>bright</mtext></msub></mrow></math></div>',
    '<div class="equation line-last"><math display="block"><mrow><mo>+</mo><mn>0.25</mn><msub><mi>S</mi><mtext>size</mtext></msub></mrow></math><span>(3)</span></div>',
    '<div class="equation line-first"><math display="block"><mrow><msub><mi>L</mi><mtext>IR</mtext></msub><mo>=</mo><mn>0.35</mn><msub><mi>S</mi><mtext>delta</mtext></msub><mo>+</mo><mn>0.25</mn><msub><mi>S</mi><mtext>align</mtext></msub></mrow></math></div>',
    '<div class="equation line-last"><math display="block"><mrow><mo>+</mo><mn>0.20</mn><msub><mi>S</mi><mtext>texture</mtext></msub><mo>+</mo><mn>0.20</mn><msub><mi>S</mi><mtext>bright</mtext></msub></mrow></math><span>(4)</span></div>',
    '<div class="equation line-first"><math display="block"><mrow><msub><mi>L</mi><mi>H</mi></msub><mo>=</mo><mn>0.55</mn><msub><mi>L</mi><mtext>IR</mtext></msub><mo>+</mo><mn>0.30</mn><msub><mi>S</mi><mtext>ST</mtext></msub></mrow></math></div>',
    '<div class="equation line-last"><math display="block"><mrow><mo>+</mo><mn>0.15</mn><msub><mi>S</mi><mtext>sync</mtext></msub></mrow></math><span>(5)</span></div>',
    '<div class="equation"><math display="block"><mrow><msub><mi>S</mi><mtext>sync</mtext></msub><mo>=</mo><mi>max</mi><mo>(</mo><mn>0</mn><mo>,</mo><mn>1</mn><mo>−</mo><mfrac><mrow><mo>|</mo><msub><mi>t</mi><mi>a</mi></msub><mo>−</mo><msub><mi>t</mi><mi>b</mi></msub><mo>|</mo></mrow><mn>250</mn></mfrac><mo>)</mo></mrow></math><span>(6)</span></div>',
]
blank_equation = '<p class="p14"><br></p>'
for equation in equations:
    paper = paper.replace(blank_equation, equation, 1)

print_css = """
  <style type="text/css">
    @page {
      size: A4;
      margin: 2.5cm 2cm 2.5cm 3cm;
      @bottom-center {
        content: counter(page);
        font-family: "Times New Roman", serif;
        font-size: 11pt;
      }
    }
    html, body { margin: 0; padding: 0; }
    body {
      color: #000;
      background: #fff;
      font-family: "Times New Roman", serif !important;
      font-size: 11pt !important;
      line-height: 1.0;
    }
    .front { column-count: 1; }
    .paper {
      column-count: 2;
      column-gap: 0.8cm;
      column-fill: auto;
    }
    p { font-family: "Times New Roman", serif !important; font-style: normal !important; font-weight: normal !important; }
    p.p1 {
      margin: 3pt 0 0;
      text-align: center;
      font-family: Arial, sans-serif !important;
      font-size: 14pt !important;
      font-weight: bold !important;
      line-height: 1;
    }
    p.p2 { margin: 12pt 0; text-align: center; font-size: 11pt !important; font-weight: bold !important; }
    p.p3 { margin: 0; text-align: center; font-size: 10pt !important; }
    p.p4 { margin: 12pt 0; text-align: center; font-size: 10pt !important; font-style: italic !important; }
    p.p5 { margin: 0 0 6pt; text-align: center; font-family: Arial, sans-serif !important; font-size: 11pt !important; font-weight: bold !important; }
    p.p6 { margin: 0; text-align: justify; font-size: 10pt !important; }
    p.p7 { margin: 12pt 0; text-align: justify; font-size: 10pt !important; }
    p.p7::first-letter { font-weight: bold; }
    p.p8 { display: none; }
    p.p9 {
      margin: 6pt 0 3pt;
      font-family: Arial, sans-serif !important;
      font-size: 11pt !important;
      font-weight: bold !important;
      break-after: avoid-column;
    }
    p.references-heading { break-before: column; }
    p.p10 {
      margin: 0 0 3pt;
      text-align: justify;
      text-indent: 0.5cm;
      font-size: 11pt !important;
      orphans: 3;
      widows: 3;
    }
    p.p11 {
      margin: 3pt 0;
      font-size: 11pt !important;
      font-weight: bold !important;
      break-after: avoid-column;
    }
    p.p13 { margin: 2pt 0 4pt; text-align: center; font-size: 10pt !important; font-style: italic !important; break-after: avoid-column; }
    p.p14 { margin: 2pt 0; text-align: center; font-size: 10pt !important; font-style: italic !important; }
    p.p15, p.p16 { margin: 0; font-size: 9pt !important; }
    p.p17, p.p18 { margin: 0; font-size: 8pt !important; }
    p.p19 { margin: 0 0 1pt 0.5cm; text-indent: -0.5cm; text-align: justify; font-size: 10pt !important; break-inside: avoid; }
    .report-figure { width: 100%; text-align: center; break-inside: avoid; }
    .report-figure img { width: 96%; height: auto; filter: grayscale(100%); }
    .equation {
      display: grid;
      grid-template-columns: 1fr auto 1fr;
      align-items: center;
      margin: 3pt 0;
      font-family: "Cambria Math", "STIX Two Math", "Times New Roman", serif;
      font-size: 10pt;
      break-inside: avoid;
    }
    .equation math { grid-column: 2; margin: 0; }
    .equation span { grid-column: 3; justify-self: end; font-family: "Times New Roman", serif; }
    .equation.line-first { margin-bottom: 0; }
    .equation.line-last { margin-top: 0; }
    table { width: 100%; border-collapse: collapse; table-layout: fixed; break-inside: avoid; margin: 0 0 4pt; }
    td { border: 0.5pt solid #777 !important; padding: 2pt 3pt !important; vertical-align: middle; }
    tr:first-child td { background: #ddd; font-weight: bold; }
  </style>
"""

html = html[:body_start] + f'\n<section class="front">{front}</section>\n<section class="paper">{paper}</section>\n' + html[body_end:]
html = html.replace("</head>", print_css + "</head>")
OUTPUT.write_text(html, encoding="utf-8")
print(OUTPUT)
