from pathlib import Path
import json
import pandas as pd
from PIL import Image
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUTPUT = REPORTS / "submission"

OUTPUT.mkdir(parents=True, exist_ok=True)

TITLE = (
    "Student Segmentation and Personalized "
    "Course Recommendation System for EduPro"
)


def read_json(filename):
    with open(
        REPORTS / filename,
        encoding="utf-8-sig"
    ) as file:
        return json.load(file)


audit = read_json("final_audit/project_audit.json")
tests = read_json("final_audit/dashboard_tests.json")

if audit["failed"] != 0:
    raise RuntimeError(
        "Project audit still contains failures."
    )

if len(tests) != 9 or not all(
    test["passed"] for test in tests
):
    raise RuntimeError(
        "Dashboard tests are not fully passing."
    )

eda = read_json("eda/eda_summary.json")
cluster = read_json("clustering/clustering_metrics.json")
hierarchy = read_json("hierarchical/validation_metrics.json")
rec = read_json("recommendations/recommendation_summary.json")
ev = read_json("evaluation/evaluation_metrics.json")
prep = read_json("preprocessing/preprocessing_summary.json")

segments = pd.read_csv(
    REPORTS / "clustering/segment_summary.csv"
)

categories = pd.read_csv(
    REPORTS / "eda/category_summary.csv"
)

monthly = pd.read_csv(
    REPORTS / "eda/monthly_summary.csv"
)


def percent(value):
    return f"{value * 100:.2f}%"


def decimal(value):
    return f"{value:.4f}"


def number(value):
    return f"{value:,}"


lift = ev["engagement_lift_proxy_percent"]

lift_text = (
    "Undefined"
    if lift is None
    else f"{lift:+.2f}%"
)

precision_gap = (
    ev["personalized_precision_at_5"]
    - ev["baseline_precision_at_5"]
) * 100

hit_gap = (
    ev["personalized_hit_rate_at_5"]
    - ev["baseline_hit_rate_at_5"]
) * 100


def create_document(label):

    doc = Document()
    section = doc.sections[0]

    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)

    normal.paragraph_format.space_after = Pt(7)
    normal.paragraph_format.line_spacing = 1.15

    for style in ["Heading 1", "Heading 2"]:
        doc.styles[style].font.name = "Calibri"
        doc.styles[style].font.color.rgb = (
            RGBColor.from_string("17365D")
        )

    header = section.header.paragraphs[0]
    header.text = "EDUPRO  |  " + label.upper()

    for run in header.runs:
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor.from_string("64748B")

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("EduPro  |  Page ")

    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)

    return doc


def heading(doc, text):
    doc.add_heading(text, level=1)


def paragraph(doc, text):
    doc.add_paragraph(text)


def table(doc, headers, rows):

    result = doc.add_table(
        rows=1,
        cols=len(headers)
    )

    result.style = "Table Grid"

    for cell, label in zip(result.rows[0].cells, headers):

        cell.text = str(label)

        shading = OxmlElement("w:shd")
        shading.set(qn("w:fill"), "17365D")
        cell._tc.get_or_add_tcPr().append(shading)

        for run in cell.paragraphs[0].runs:
            run.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)

    repeat = OxmlElement("w:tblHeader")
    result.rows[0]._tr.get_or_add_trPr().append(repeat)

    for row in rows:

        cells = result.add_row().cells

        for cell, value in zip(cells, row):
            cell.text = str(value)

        properties = result.rows[-1]._tr.get_or_add_trPr()
        properties.append(OxmlElement("w:cantSplit"))

    doc.add_paragraph()


def cover(doc, label):

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    run = p.add_run("EduPro")
    run.bold = True
    run.font.size = Pt(38)
    run.font.color.rgb = RGBColor.from_string("17365D")

    doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    run = p.add_run(TITLE)
    run.bold = True
    run.font.size = Pt(24)

    doc.add_paragraph()

    p = doc.add_paragraph(label)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph()

    for text in [
        "Submitted by: [Your Full Name]",
        "Internship ID: [Your Internship ID]",
        "Program / Institution: [Enter Details]",
        "Submission Date: [Enter Date]"
    ]:
        p = doc.add_paragraph(text)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_page_break()


def figure(doc, filename, caption):

    path = REPORTS / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    with Image.open(path) as image:
        w, h = image.size

    width = min(6.3, 3.4 * w / h)

    doc.add_picture(
        str(path),
        width=Inches(width)
    )

    doc.paragraphs[-1].alignment = (
        WD_ALIGN_PARAGRAPH.CENTER
    )

    p = doc.add_paragraph(caption)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    for run in p.runs:
        run.italic = True
        run.font.size = Pt(9)


def metrics_table(doc):

    table(doc, ["Evaluation Metric", "Observed Result"], [
        ["K-Means Silhouette", decimal(ev["silhouette_score"])],
        ["Hierarchical Silhouette",
         decimal(ev["hierarchical_silhouette_score"])],
        ["Intra-Cluster Similarity",
         decimal(ev["intra_cluster_similarity"])],
        ["Adjusted Rand Index",
         decimal(ev["adjusted_rand_index"])],
        ["Personalized Precision@5",
         percent(ev["personalized_precision_at_5"])],
        ["Baseline Precision@5",
         percent(ev["baseline_precision_at_5"])],
        ["Personalized Hit Rate@5",
         percent(ev["personalized_hit_rate_at_5"])],
        ["Baseline Hit Rate@5",
         percent(ev["baseline_hit_rate_at_5"])],
        ["Engagement Lift Proxy", lift_text]
    ])


