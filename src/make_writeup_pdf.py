from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, Image, HRFlowable)
from reportlab.lib import colors

OUT = "results/WRITEUP.pdf"

styles = getSampleStyleSheet()
title_style = ParagraphStyle("TitleX", parent=styles["Title"], fontSize=14, spaceAfter=1, leading=16)
sub_style = ParagraphStyle("SubX", parent=styles["Normal"], fontSize=8.8, textColor=colors.grey, spaceAfter=5)
h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=10.8, spaceBefore=4, spaceAfter=2, textColor=colors.HexColor("#1b3a5c"))
body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=8.7, leading=11.3, alignment=TA_LEFT, spaceAfter=3)
small = ParagraphStyle("Small", parent=styles["Normal"], fontSize=8.2, leading=10.8, textColor=colors.HexColor("#333333"))

doc = SimpleDocTemplate(OUT, pagesize=letter,
                         leftMargin=0.5 * inch, rightMargin=0.5 * inch,
                         topMargin=0.32 * inch, bottomMargin=0.32 * inch)

story = []
story.append(Paragraph("Land-Cover Classification &mdash; Earth Observation Track", title_style))
story.append(Paragraph("CortiqoLabs Research &amp; Solution Development &mdash; Take-Home Assignment &nbsp;|&nbsp; Shree Harish Vijayaprakash", sub_style))
story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#1b3a5c")))
story.append(Spacer(1, 3))

story.append(Paragraph("A note on the data", h2))
story.append(Paragraph(
    "The real dataset link ships with the assignment invite and is hosted on Zenodo/Kaggle/Drive, which my "
    "development sandbox cannot reach. Rather than submit a pipeline never actually run, I built a small, "
    "physically-motivated <b>synthetic Sentinel-2-style generator</b> (10 classes, 6 bands, 32&times;32 patches) "
    "reproducing EuroSAT's known structure &mdash; vegetation classes separated mainly in NIR/SWIR, built classes "
    "separated mainly by texture. Pointing <font face='Courier'>DATA_DIR</font> at a real, downloaded EuroSAT copy "
    "(converted to the same .npz layout) is the only change the rest of the pipeline needs &mdash; see README.md.",
    body))

story.append(Paragraph("Part A &mdash; Baseline", h2))
story.append(Paragraph(
    "Hand-crafted features (per-band mean/std, NDVI, GLCM texture, edge density) &rarr; Random Forest, stratified "
    "70/15/15 split, seed=42. <b>Test accuracy 0.988, macro-F1 0.988.</b> Remaining confusion concentrates in the "
    "vegetation cluster (AnnualCrop / Pasture / HerbaceousVegetation / PermanentCrop), consistent with these "
    "classes sharing similar canopy reflectance.", body))

story.append(Paragraph("Part B &mdash; Does the model need the spectral bands, or is it shortcutting on texture?", h2))
story.append(Paragraph(
    "<b>Hypothesis:</b> classes that look alike in RGB but differ in NIR/SWIR (vegetation vigor/moisture) should "
    "degrade sharply when NIR/SWIR is removed; classes separated mainly by spatial texture (built-up) should "
    "barely move. <b>Method:</b> trained a second model on RGB-only features (dropping NIR/SWIR/NDVI, keeping "
    "texture), compared per-class accuracy with bootstrap 95% CIs (2000 resamples) on the gap.", body))

data = [
    ["Cluster", "Mean accuracy gap\n(full &minus; RGB-only)", "Notable classes"],
]
table_rows = [
    ["Vegetation", "+0.170", "Pasture +0.29, HerbVeg +0.24, AnnualCrop +0.15 (CIs exclude 0)"],
    ["Built-up", "+0.005", "Highway / Industrial / Residential ~unaffected"],
    ["Exception", "0.000", "PermanentCrop (vegetation) unaffected &mdash; orchard row texture is RGB-visible enough on its own"],
]

tbl_data = [["Cluster", "Mean gap", "Notable classes"]] + table_rows
t = Table(tbl_data, colWidths=[0.9 * inch, 0.75 * inch, 4.6 * inch])
t.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1b3a5c")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTSIZE", (0, 0), (-1, -1), 8.3),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6fa")]),
    ("TOPPADDING", (0, 0), (-1, -1), 3),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
]))
story.append(t)
story.append(Spacer(1, 4))

story.append(Paragraph(
    "<b>Secondary probe (illumination/haze shift):</b> both models collapsed to near-floor accuracy once a "
    "simulated haze offset exceeded ~0.03 (additive across all bands) &mdash; a different failure mode from the "
    "RGB ablation: not missing information, but that raw band-mean features aren't invariant to global brightness "
    "shift. A ratio feature like NDVI is invariant to a uniform additive offset in principle; our GLCM/edge "
    "features are computed on absolute reflectance and aren't, which likely explains why even the full model breaks.",
    body))

img = Image("figures/partB_per_class_gap.png", width=3.15 * inch, height=2.05 * inch)
img2 = Image("figures/partB_illumination_shift.png", width=3.15 * inch, height=2.05 * inch)
img_table = Table([[img, img2]], colWidths=[3.25 * inch, 3.25 * inch])
img_table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0,0),(-1,-1),2), ("BOTTOMPADDING", (0,0),(-1,-1),2)]))
story.append(img_table)
story.append(Spacer(1, 2))

story.append(Paragraph("Why this matters", h2))
story.append(Paragraph(
    "A single aggregate accuracy number hides both findings: it would call the model &ldquo;good at "
    "vegetation&rdquo; (true on average, false for PermanentCrop) and say nothing about brightness robustness. "
    "Per-class, per-perturbation breakdowns are where the real deployment risk lives.", body))

story.append(Paragraph("What I'd try next", h2))
story.append(Paragraph(
    "A specific, testable follow-up: replace raw band-mean features with band-ratio features (NDVI-style, "
    "(A&minus;B)/(A+B)) everywhere, including the texture channel (GLCM on a ratio image, not absolute "
    "reflectance), and re-run the same haze sweep. <b>Hypothesis:</b> ratio features should stay flat much "
    "further into the sweep, since ratios cancel a uniform additive offset to first order &mdash; a concrete "
    "feature-engineering fix, not &ldquo;more data&rdquo; or &ldquo;train longer.&rdquo;", body))

doc.build(story)
print(f"Wrote {OUT}")
