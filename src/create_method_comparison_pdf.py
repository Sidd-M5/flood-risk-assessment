"""Create a concise guide-facing PDF from the Debnath et al. paper comparison."""
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "Flood_Model_Approach_Comparison.pdf"
OUT.parent.mkdir(exist_ok=True)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="Title2", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=21, leading=25, textColor=colors.HexColor("#102c46"), alignment=TA_CENTER, spaceAfter=10))
styles.add(ParagraphStyle(name="Sub", parent=styles["Normal"], fontSize=9, leading=13, textColor=colors.HexColor("#526b7c"), alignment=TA_CENTER, spaceAfter=18))
styles.add(ParagraphStyle(name="H", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=colors.HexColor("#0b766c"), spaceBefore=12, spaceAfter=6))
styles.add(ParagraphStyle(name="Body2", parent=styles["BodyText"], fontSize=9.2, leading=13, textColor=colors.HexColor("#1f3544"), spaceAfter=7))
styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=7.6, leading=10, textColor=colors.HexColor("#526b7c")))

def p(text, style="Body2"):
    return Paragraph(text, styles[style])

story = [
    p("Flood Susceptibility Modelling: Paper vs Our Project", "Title2"),
    p("Guide-facing comparison | Lakhimpur-Dhemaji GeoAI Flood Susceptibility Project | 7 October 2026", "Sub"),
    p("Purpose", "H"),
    p("This note compares our current three-parameter flood-susceptibility decision-support model with Debnath et al. (2023). It is not a claim that our project reproduces the paper or has the paper's performance scores."),
    p("Key conclusion", "H"),
    p("The largest methodological difference is the <b>validation dataset</b>. The paper assembled labelled flood and non-flood locations, used them for training and testing, and then reported measured performance. Our project currently has real input layers and an explainable MCDA map, but no labelled flood inventory; therefore it should not claim trained ML, AUC-ROC, MAE, MSE or RMSE."),
]

data = [
    [p("Aspect", "Small"), p("Debnath et al. (2023)", "Small"), p("Our current project", "Small")],
    [p("Study scope", "Small"), p("Brahmaputra Basin, transboundary regional study", "Small"), p("Lakhimpur and Dhemaji district decision support", "Small")],
    [p("Input factors", "Small"), p("18-factor operational matrix: terrain, drainage, rainfall, land cover, soil, lithology and vegetation factors", "Small"), p("3 real layers: elevation, monsoon rainfall, river proximity", "Small")],
    [p("Decision methods", "Small"), p("TOPSIS, VIKOR, EDAS and WASPAS, plus ensemble", "Small"), p("AHP-style weighted MCDA: rainfall 40%, elevation 35%, river proximity 25%", "Small")],
    [p("Machine learning", "Small"), p("Random Forest and Support Vector Machine", "Small"), p("No ML model trained yet", "Small")],
    [p("Labels / validation", "Small"), p("1,000 inventory sites: 500 flood + 500 non-flood; 70% train, 30% validation", "Small"), p("No verified flood/non-flood inventory integrated yet", "Small")],
    [p("Results", "Small"), p("AUC-ROC, MAE, MSE and RMSE measured in the paper's own experiment", "Small"), p("Relative susceptibility classes only; not a flood-event prediction", "Small")],
]
tbl = Table(data, colWidths=[3.0*cm, 6.9*cm, 6.9*cm], repeatRows=1)
tbl.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#123b5a")), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
    ("BACKGROUND", (0,1), (-1,-1), colors.HexColor("#edf5f7")), ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#b8ccd5")),
    ("VALIGN", (0,0), (-1,-1), "TOP"), ("LEFTPADDING", (0,0), (-1,-1), 7), ("RIGHTPADDING", (0,0), (-1,-1), 7),
    ("TOPPADDING", (0,0), (-1,-1), 6), ("BOTTOMPADDING", (0,0), (-1,-1), 6),
]))
story += [tbl, p("What we can learn and adopt now", "H")]

for heading, body in [
    ("1. Explainability before complexity", "Adopt the paper's disciplined factor documentation: show the source, direction of risk, classification method and weighted contribution of each of our three factors at a selected location."),
    ("2. Sensitivity comparison without pretending to validate", "It is reasonable to apply TOPSIS, VIKOR, EDAS and WASPAS to our existing three factors and compare how rankings change. This is a method-sensitivity study, not an accuracy benchmark."),
    ("3. Better map communication", "Use a muted basemap, consistent five-class palette, rivers and boundary above the raster, hillshade/contours as optional terrain context, controlled raster opacity, map legends, a north arrow and scale bar. These improve interpretation without changing the underlying model."),
    ("4. ML only after labels", "When verified historical flood extent is available, begin with Random Forest because it handles non-linear relations, is robust for tabular geospatial features, and supports feature-importance explanations. Compare it with XGBoost using a held-out year or spatial block. SVM is optional, not mandatory."),
    ("5. Keep the project focused", "Do not add 15 factors merely to match the paper. Add a new factor only when its data source, spatial resolution, physical rationale and validation contribution are defensible."),
]:
    story += [p(heading, "H"), p(body)]

story += [PageBreak(), p("Recommended workflow and QGIS decision", "H"),
          p("Keep the current web architecture. QGIS is valuable as a companion, not a replacement:"),
          p("<b>QGIS:</b> projection checks, visual quality control, hillshade/contours, cartographic layouts, raster inspection, and publication-quality figures.<br/><b>Python:</b> reproducible raster processing, model training and validation.<br/><b>Leaflet web app:</b> interactive maps, timelines, point reports, area selection and stakeholder communication."),
          p("ML model recommendation", "H"),
          p("<b>Current stage:</b> no ML model should be claimed. Continue presenting the system as an explainable three-factor MCDA flood-susceptibility tool.<br/><br/><b>After flood labels are acquired:</b> train Random Forest first; compare with XGBoost; report AUC-ROC, precision, recall, F1 score, confusion matrix and calibration on data not used for training. Use SVM only if it provides a measured benefit."),
          p("Presentation-safe statement", "H"),
          p("“Our project deliberately uses three locally relevant and interpretable parameters. Debnath et al. demonstrates the value of richer factor sets and validation data. We adopt their transparency and comparison principles, while reserving ML performance claims until verified historical flood observations are available.”"),
          p("Source", "H"),
          p("Debnath, J., Sahariah, D., Mazumdar, M. et al. (2023). Evaluating Flood Susceptibility in the Brahmaputra River Basin: An Insight into Asia's Eastern Himalayan Floodplains Using Machine Learning and Multi-Criteria Decision-Making. <i>Earth Systems and Environment</i>, 7, 733-760. https://doi.org/10.1007/s41748-023-00358-w", "Small")]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, rightMargin=1.35*cm, leftMargin=1.35*cm, topMargin=1.25*cm, bottomMargin=1.25*cm)
doc.build(story)
print(OUT)
