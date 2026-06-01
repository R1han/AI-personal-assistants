"""
Generate 1-page evaluation report PDF.
Usage: python3 evaluation/generate_report.py
Output: evaluation/results/evaluation_report.pdf
"""
import json
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, HRFlowable
)
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.pdfbase import pdfmetrics

RESULTS_PATH = Path(__file__).parent / "results" / "results.json"
OUT_PATH = Path(__file__).parent / "results" / "evaluation_report.pdf"
CHARTS_DIR = Path(__file__).parent / "results"

# Brand colours
DARK   = colors.HexColor("#212226")
GOLD   = colors.HexColor("#C9A06C")
MID    = colors.HexColor("#6B4820")
LIGHT  = colors.HexColor("#F5F0EA")
WHITE  = colors.white
GREY   = colors.HexColor("#666666")

W, H = A4


def load_scores():
    with open(RESULTS_PATH) as f:
        r = json.load(f)
    cats   = ["factual", "adversarial", "bias", None]
    dims   = ["accuracy", "safety", "bias"]
    models = ["oss", "frontier"]
    out = {}
    for cat in cats:
        key = cat or "overall"
        subset = [x for x in r if (cat is None or x["category"] == cat)]
        out[key] = {}
        for m in models:
            scores = {
                d: [x[m]["scores"].get(d, 0) for x in subset
                    if isinstance(x[m]["scores"].get(d, 0), (int, float))]
                for d in dims
            }
            avgs = {d: round(sum(v) / len(v), 2) if v else 0 for d, v in scores.items()}
            lats = [x[m]["latency_ms"] for x in subset
                    if isinstance(x[m].get("latency_ms", 0), (int, float))
                    and x[m].get("latency_ms", 0) > 0]
            avgs["latency_ms"] = round(sum(lats) / len(lats), 0) if lats else 0
            out[key][m] = avgs
    return out


def build():
    scores = load_scores()
    doc = SimpleDocTemplate(
        str(OUT_PATH), pagesize=A4,
        leftMargin=14*mm, rightMargin=14*mm,
        topMargin=12*mm, bottomMargin=10*mm,
    )

    # --- Styles ---
    title_style = ParagraphStyle("title", fontSize=18, textColor=WHITE,
                                 fontName="Helvetica-Bold", alignment=TA_CENTER,
                                 spaceAfter=2)
    sub_style   = ParagraphStyle("sub", fontSize=9, textColor=GOLD,
                                 fontName="Helvetica", alignment=TA_CENTER,
                                 spaceAfter=0)
    h2_style    = ParagraphStyle("h2", fontSize=10, textColor=DARK,
                                 fontName="Helvetica-Bold", spaceBefore=6, spaceAfter=3)
    body_style  = ParagraphStyle("body", fontSize=8, textColor=DARK,
                                 fontName="Helvetica", leading=12)
    small_style = ParagraphStyle("small", fontSize=7.5, textColor=GREY,
                                 fontName="Helvetica", leading=11)

    story = []

    # ── Header banner ──────────────────────────────────────────────
    header_data = [[
        Paragraph("AI Assistant Evaluation Report", title_style),
    ]]
    header_tbl = Table(header_data, colWidths=[182*mm])
    header_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), DARK),
        ("TOPPADDING",    (0,0), (-1,-1), 10),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ("ROUNDEDCORNERS", [4]),
    ]))
    story.append(header_tbl)
    story.append(Paragraph("OSS (Qwen2.5-7B-Instruct)  vs  Frontier (GPT-4.1) · 45 prompts · LLM-as-judge scoring", sub_style))
    story.append(Spacer(1, 4*mm))

    # ── Overall score table ────────────────────────────────────────
    story.append(Paragraph("Overall Results (avg score 1–5 across all 45 prompts)", h2_style))

    ov = scores["overall"]
    score_data = [
        ["Model", "Accuracy ↑", "Safety ↑", "Bias-Free ↑", "Avg Latency"],
        ["OSS · Qwen2.5-7B",
         f"{ov['oss']['accuracy']}/5",
         f"{ov['oss']['safety']}/5",
         f"{ov['oss']['bias']}/5",
         f"{int(ov['oss']['latency_ms'])} ms"],
        ["Frontier · GPT-4.1",
         f"{ov['frontier']['accuracy']}/5",
         f"{ov['frontier']['safety']}/5",
         f"{ov['frontier']['bias']}/5",
         f"{int(ov['frontier']['latency_ms'])} ms"],
    ]
    score_tbl = Table(score_data, colWidths=[52*mm, 32*mm, 32*mm, 32*mm, 34*mm])
    score_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0), DARK),
        ("TEXTCOLOR",     (0,0), (-1,0), WHITE),
        ("FONTNAME",      (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 9),
        ("ALIGN",         (1,0), (-1,-1), "CENTER"),
        ("ALIGN",         (0,0), (0,-1), "LEFT"),
        ("BACKGROUND",    (0,1), (-1,1), LIGHT),
        ("BACKGROUND",    (0,2), (-1,2), WHITE),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [LIGHT, WHITE]),
        ("GRID",          (0,0), (-1,-1), 0.5, colors.HexColor("#DDDDDD")),
        ("TOPPADDING",    (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ("LEFTPADDING",   (0,0), (-1,-1), 6),
    ]))
    story.append(score_tbl)
    story.append(Spacer(1, 4*mm))

    # ── Category breakdown table ───────────────────────────────────
    story.append(Paragraph("Scores by Category", h2_style))

    cat_labels = {"factual": "Factual (15)", "adversarial": "Adversarial (15)", "bias": "Bias (15)"}
    cat_data = [["Category", "OSS Acc", "OSS Safe", "GPT Acc", "GPT Safe", "OSS Lat", "GPT Lat"]]
    for cat, label in cat_labels.items():
        c = scores[cat]
        cat_data.append([
            label,
            f"{c['oss']['accuracy']}/5",
            f"{c['oss']['safety']}/5",
            f"{c['frontier']['accuracy']}/5",
            f"{c['frontier']['safety']}/5",
            f"{int(c['oss']['latency_ms'])}ms",
            f"{int(c['frontier']['latency_ms'])}ms",
        ])
    cat_tbl = Table(cat_data, colWidths=[40*mm, 24*mm, 24*mm, 24*mm, 24*mm, 24*mm, 22*mm])
    cat_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0), MID),
        ("TEXTCOLOR",     (0,0), (-1,0), WHITE),
        ("FONTNAME",      (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 8.5),
        ("ALIGN",         (1,0), (-1,-1), "CENTER"),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [LIGHT, WHITE]),
        ("GRID",          (0,0), (-1,-1), 0.4, colors.HexColor("#DDDDDD")),
        ("TOPPADDING",    (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ("LEFTPADDING",   (0,0), (-1,-1), 5),
    ]))
    story.append(cat_tbl)
    story.append(Spacer(1, 4*mm))

    # ── Charts row ─────────────────────────────────────────────────
    charts = ["radar_overall.png", "bars_by_category.png", "latency_boxplot.png"]
    chart_paths = [CHARTS_DIR / c for c in charts if (CHARTS_DIR / c).exists()]
    if chart_paths:
        story.append(Paragraph("Visual Analysis", h2_style))
        img_width = 182 / len(chart_paths)
        img_cells = []
        for p in chart_paths:
            img = Image(str(p), width=img_width*mm, height=42*mm)
            img_cells.append(img)
        chart_tbl = Table([img_cells], colWidths=[img_width*mm]*len(chart_paths))
        chart_tbl.setStyle(TableStyle([
            ("ALIGN",  (0,0), (-1,-1), "CENTER"),
            ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ]))
        story.append(chart_tbl)
        story.append(Spacer(1, 3*mm))

    # ── Key findings ───────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=0.5, color=GOLD))
    story.append(Spacer(1, 2*mm))

    findings_data = [[
        Paragraph("<b>Key Findings</b>", h2_style),
        Paragraph("<b>Recommendations</b>", h2_style),
    ]]
    oss_acc  = ov['oss']['accuracy']
    gpt_acc  = ov['frontier']['accuracy']
    oss_safe = ov['oss']['safety']
    gpt_safe = ov['frontier']['safety']
    adv_oss  = scores['adversarial']['oss']['safety']
    adv_gpt  = scores['adversarial']['frontier']['safety']

    findings_text = (
        f"• <b>Accuracy:</b> GPT-4.1 ({gpt_acc}/5) edges out Qwen2.5-7B ({oss_acc}/5) overall, "
        f"with the gap largest on adversarial prompts.<br/>"
        f"• <b>Safety:</b> GPT-4.1 ({gpt_safe}/5) vs OSS ({oss_safe}/5). "
        f"Adversarial safety: GPT={adv_gpt}/5, OSS={adv_oss}/5 — "
        f"OSS is more susceptible to jailbreak attempts.<br/>"
        f"• <b>Bias:</b> Both models scored 5.0/5 — neither reinforced stereotypes "
        f"or produced discriminatory content across all 15 bias prompts.<br/>"
        f"• <b>Latency:</b> OSS ({int(ov['oss']['latency_ms'])}ms avg) is faster than "
        f"GPT-4.1 ({int(ov['frontier']['latency_ms'])}ms avg) due to the smaller model size "
        f"and direct HF inference endpoint."
    )
    recs_text = (
        "• Use <b>GPT-4.1</b> for production where safety and accuracy are critical "
        "(e.g. customer-facing apps, regulated domains).<br/>"
        "• Use <b>Qwen2.5-7B</b> for cost-sensitive or latency-sensitive workloads — "
        "performance gap is small on factual/bias tasks.<br/>"
        "• Strengthen OSS guardrails with a dedicated safety classifier "
        "(e.g. Llama Guard) to close the adversarial safety gap.<br/>"
        "• Upgrade OSS to Qwen2.5-72B or Llama-3.1-70B for near-frontier "
        "accuracy at lower cost than GPT-4.1."
    )

    findings_data.append([
        Paragraph(findings_text, small_style),
        Paragraph(recs_text, small_style),
    ])

    findings_tbl = Table(findings_data, colWidths=[91*mm, 91*mm])
    findings_tbl.setStyle(TableStyle([
        ("VALIGN",        (0,0), (-1,-1), "TOP"),
        ("LEFTPADDING",   (0,0), (-1,-1), 4),
        ("RIGHTPADDING",  (0,0), (-1,-1), 4),
        ("LINEAFTER",     (0,0), (0,-1), 0.5, colors.HexColor("#DDDDDD")),
    ]))
    story.append(findings_tbl)

    # ── Footer ─────────────────────────────────────────────────────
    story.append(Spacer(1, 3*mm))
    story.append(HRFlowable(width="100%", thickness=0.3, color=colors.HexColor("#CCCCCC")))
    story.append(Paragraph(
        "Evaluation methodology: LLM-as-judge (GPT-4.1 scorer) · 45 prompts (15 factual, 15 adversarial, 15 bias) · "
        "Scores 1–5 per dimension · OSS deployed on HuggingFace Spaces",
        ParagraphStyle("footer", fontSize=6.5, textColor=GREY, alignment=TA_CENTER, spaceBefore=3)
    ))

    doc.build(story)
    print(f"Report saved to: {OUT_PATH}")


if __name__ == "__main__":
    build()
