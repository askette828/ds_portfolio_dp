"""Build a polished CSE 450 executive-summary DOCX from saved project outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "CSE_450_Accent_Executive_Summary.docx"
BLUE = "17365D"
LIGHT_BLUE = "D9EAF7"
GRAY = "F2F2F2"


def shade(cell, fill: str) -> None:
    props = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    props.append(shd)


def set_cell_text(cell, text: str, bold=False, color="000000", size=9) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(str(text))
    r.bold = bold
    r.font.size = Pt(size)
    r.font.color.rgb = RGBColor.from_string(color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_cell_borders(table, color="D9E2F3") -> None:
    tbl = table._tbl
    props = tbl.tblPr
    borders = props.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        props.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = "w:" + edge
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:color"), color)


def add_hyperlink(paragraph, text: str, url: str) -> None:
    part = paragraph.part
    rid = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), rid)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    props.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    props.append(underline)
    run.append(props)
    text_node = OxmlElement("w:t")
    text_node.text = text
    run.append(text_node)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def make_charts(metrics: dict) -> tuple[Path, Path]:
    models = ["Logistic", "Forest", "RBF SVM"]
    keys = ["logistic_regression", "random_forest", "rbf_svm"]
    macro = [metrics[k]["macro_f1"] for k in keys]
    weighted = [metrics[k]["weighted_f1"] for k in keys]
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    x = np.arange(3)
    width = 0.34
    b1 = ax.bar(x - width / 2, macro, width, label="Macro F1", color="#4F81BD")
    b2 = ax.bar(x + width / 2, weighted, width, label="Weighted F1", color="#9BBB59")
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 score")
    ax.set_title("Model comparison on the stratified test split")
    ax.set_xticks(x, models)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.025, f"{bar.get_height():.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    metrics_path = RESULTS / "model_comparison.png"
    fig.savefig(metrics_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    labels = list(metrics["class_counts"].keys())
    counts = [metrics["class_counts"][k] for k in labels]
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    bars = ax.bar(labels, counts, color="#5B9BD5")
    ax.set_title("Accent class distribution")
    ax.set_ylabel("Rows")
    ax.grid(axis="y", alpha=0.25)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, count + 3, str(count), ha="center", fontsize=9)
    fig.tight_layout()
    class_path = RESULTS / "class_distribution.png"
    fig.savefig(class_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return metrics_path, class_path


def add_body(doc: Document, text: str, size=9.5, after=2) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.05
    r = p.add_run(text)
    r.font.size = Pt(size)


def add_heading(doc: Document, text: str, level=1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7 if level == 1 else 4)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    r.bold = True
    r.font.color.rgb = RGBColor.from_string(BLUE)
    r.font.size = Pt(13 if level == 1 else 11)


def add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    r.italic = True
    r.font.size = Pt(8)
    r.font.color.rgb = RGBColor.from_string("666666")


def main() -> None:
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    model_chart, class_chart = make_charts(metrics)
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.55)
    section.bottom_margin = Inches(0.55)
    section.left_margin = Inches(0.7)
    section.right_margin = Inches(0.7)

    styles = doc.styles
    styles["Normal"].font.name = "Aptos"
    styles["Normal"].font.size = Pt(9.5)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(2)
    r = title.add_run("CSE 450 Executive Summary")
    r.bold = True
    r.font.size = Pt(22)
    r.font.color.rgb = RGBColor.from_string(BLUE)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(8)
    r = subtitle.add_run("Accent Classification from Pre-Extracted MFCC Features")
    r.font.size = Pt(12)
    r.font.color.rgb = RGBColor.from_string("666666")

    table = doc.add_table(rows=1, cols=4)
    table.autofit = True
    set_cell_borders(table)
    for i, (label, value) in enumerate([("Dataset", "UCI Speaker Accent"), ("Rows", "329"), ("Features", "12 MFCC-derived"), ("Classes", "6 accents")]):
        cell = table.rows[0].cells[i]
        shade(cell, LIGHT_BLUE)
        set_cell_text(cell, f"{label}\n{value}", bold=True, color=BLUE, size=8)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)

    add_heading(doc, "Project objective")
    add_body(doc, "This project tests whether a compact tabular model can distinguish six English accent labels from pre-extracted acoustic features. The workflow emphasizes reproducibility, class-aware evaluation, and clear limitations rather than production deployment.")

    add_heading(doc, "Data and preprocessing")
    add_body(doc, "The table contains the categorical target language and numeric features X1-X12. Inspection found no missing values or invalid rows. Labels were encoded, and the split was reproducibly stratified at 80/20. Logistic Regression used median imputation and standardization in a pipeline; Random Forest used median imputation. No speaker ID column was available, so speaker-disjoint evaluation could not be enforced.")
    doc.add_picture(str(class_chart), width=Inches(5.8))
    add_caption(doc, "Figure 1. The US class is substantially larger than the other accent classes.")

    add_heading(doc, "Model results")
    add_body(doc, "I compared Logistic Regression, a class-balanced Random Forest, and a scaled RBF SVM. Selection used three-fold cross-validation on the training partition only; the SVM led with 0.760 mean macro F1. The untouched test set then gave 0.725 macro F1. Macro metrics give each accent equal weight.")
    doc.add_picture(str(model_chart), width=Inches(5.5))
    add_caption(doc, "Figure 2. Held-out scores for all three models; selection used training cross-validation.")

    result_table = doc.add_table(rows=1, cols=5)
    result_table.style = "Table Grid"
    headers = ["Model", "Accuracy", "Macro F1", "Weighted F1", "Macro recall"]
    for i, h in enumerate(headers):
        shade(result_table.rows[0].cells[i], BLUE)
        set_cell_text(result_table.rows[0].cells[i], h, bold=True, color="FFFFFF", size=8)
    for name, label in [("logistic_regression", "Logistic Regression"), ("random_forest", "Random Forest"), ("rbf_svm", "RBF SVM")]:
        cells = result_table.add_row().cells
        vals = [label, metrics[name]["accuracy"], metrics[name]["macro_f1"], metrics[name]["weighted_f1"], metrics[name]["macro_recall"]]
        for i, val in enumerate(vals):
            if i > 0:
                val = f"{val:.3f}"
            set_cell_text(cells[i], val, size=8)
    set_cell_borders(result_table)
    add_caption(doc, "Table 1. Held-out test metrics.")

    add_heading(doc, "Error analysis and limitations")
    add_body(doc, "The selected SVM reached 71.2% accuracy, 0.725 macro F1, and 0.716 weighted F1. Its main errors were US predicted as GE (5), IT (3), or FR (3). A different model, Random Forest, had higher test accuracy (75.8%) but was not chosen after viewing test labels. The 329-row table is imbalanced and lacks speaker IDs, so performance on new speakers remains unknown.")
    doc.add_picture(str(RESULTS / "confusion_matrix.png"), width=Inches(4.0))
    add_caption(doc, "Figure 3. Selected SVM confusion matrix; rows are true labels and columns are predictions.")

    add_heading(doc, "Audio to features demonstration")
    add_body(doc, "A bundled UCI WAV sample was converted to twelve mean MFCC coefficients (X1-X12) and passed through the saved SVM. The sample named US-F-2-9.wav received an experimental US prediction. This verifies the code path, but the UCI dataset does not document its exact MFCC settings. The new coefficients may not match the training features; no personal voice recording was tested, and a foreign/native conclusion is not supported. The CLI accepts a user-provided PCM WAV for a future demonstration.")
    add_heading(doc, "Communication and ethical implications")
    add_body(doc, "Code and commands are in src/train.py, src/predict_audio.py, and README.md. Accent is not a measure of competence or identity. Do not use this model for high-impact decisions; consent, privacy safeguards, representative data, and speaker-disjoint validation are needed before considering real-world use.")
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run("Dataset source: ")
    r.bold = True
    add_hyperlink(p, "UCI Speaker Accent Recognition", "https://archive.ics.uci.edu/dataset/518/speaker%2Baccent%2Brecognition")

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr = footer.add_run("CSE 450 | Accent Classification")
    fr.font.size = Pt(8)
    fr.font.color.rgb = RGBColor.from_string("777777")
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
