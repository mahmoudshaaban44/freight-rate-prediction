"""Build report.docx. Uses the official score.py chart when it exists."""
from __future__ import annotations

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from freight import ROOT

OUT = ROOT / "outputs"
TEXT_COLUMNS = {"Train on", "Test on", "Treatment"}
doc = Document()
section = doc.sections[0]
section.left_margin = section.right_margin = section.top_margin = section.bottom_margin = Inches(1)
doc.styles["Normal"].font.name = "Arial"
doc.styles["Normal"].font.size = Pt(11)
doc.styles["Normal"].paragraph_format.space_after = Pt(8)
for style, size in (("Title", 20), ("Heading 1", 14)):
    s = doc.styles[style]
    s.font.name, s.font.size, s.font.bold = "Arial", Pt(size), True
    s.font.color.rgb = RGBColor(0x0B, 0x0B, 0x0B)
    s.element.rPr.rFonts.attrib.clear()
    s.element.rPr.rFonts.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}ascii", "Arial")
    s.element.rPr.rFonts.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}hAnsi", "Arial")


def para(text):
    doc.add_paragraph(text)


def bullets(items):
    for lead, text in items:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(lead + " ").bold = True
        p.add_run(text)


def figure(path, caption):
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Inches(5.4))
    c = doc.add_paragraph()
    r = c.add_run(caption)
    r.font.size, r.italic = Pt(9.5), True


def table(header, rows, widths):
    t = doc.add_table(rows=1, cols=len(header), style="Light Grid Accent 1")
    t.autofit = False
    for column, width in zip(t.columns, widths):
        column.width = Inches(width)
    for row_values in [header] + rows:
        cells = t.rows[0].cells if row_values is header else t.add_row().cells
        for i, value in enumerate(row_values):
            cells[i].width = Inches(widths[i])
            cells[i].text = str(value)
            p = cells[i].paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            if i and header[i] not in TEXT_COLUMNS:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            for r in p.runs:
                r.font.size = Pt(10)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


cv = pd.read_csv(OUT / "cv_overall_clean.csv", index_col=0)
allrows = pd.read_csv(OUT / "cv_overall_all_rows.csv", index_col=0)
folds = pd.read_csv(OUT / "cv_by_fold_clean.csv", index_col=[0, 1])
city = pd.read_csv(OUT / "cv_by_city_clean.csv", index_col=[0, 1])
abl = pd.read_csv(OUT / "ablations.csv", index_col=0)["MAPE%"]
best = "Structural + residual GBM"
b, base = cv.loc[best], cv.loc["Baseline: median $/mile"]
bc = city.loc[best]
bc.index = bc.index.astype(str)

doc.add_paragraph("Freight Rate Prediction: Validation Report", style="Title")
para(f"The final model predicts two months ahead with a {b['MAPE%']:.2f}% mean absolute percentage error "
     f"(MAE ${b['MAE']:.0f}), against {base['MAPE%']:.2f}% (${base['MAE']:.0f}) for a median "
     "rate-per-mile baseline. It is an additive model of log rate with a small LightGBM correction. "
     "These errors exclude the 1.4% of loads whose recorded rate is corrupted.")

doc.add_heading("Data split and validation", 1)
para("The development data covers January to October 2025 and the loads to predict cover November and "
     "December, so I did not use a random split to choose the model. I used three expanding folds. Each one trains only on the "
     "past and tests on the next two months, the same horizon as the real task.")
para("The prediction file also contains 8 cities that never appear in training, affecting 1,447 of its "
     "12,000 loads. To reproduce that, each fold removes every training load that touches 8 randomly chosen cities.")
table(["Fold", "Train on", "Test on", "MAPE", "Bias"],
      [[i + 1, tr, te, f"{r['MAPE%']:.2f}%", f"{r['bias%']:+.2f}%"] for i, ((tr, te), (_, r)) in
       enumerate(zip([("Jan–Apr", "May–Jun"), ("Jan–Jun", "Jul–Aug"), ("Jan–Aug", "Sep–Oct")],
                     folds.loc[best].iterrows()))], [0.8, 1.5, 1.5, 1.2, 1.2])
para(f"Loads touching a hidden city had a MAPE of {bc.loc['True', 'MAPE%']:.2f}%, compared with "
     f"{bc.loc['False', 'MAPE%']:.2f}% for the rest. Coordinates let the model price new cities.")

doc.add_heading("Key findings in the data", 1)
bullets([
    ("quote_signal is a trap.", "It tracks rate per mile almost perfectly, but the sign flips from month to "
     "month, and in August the link vanishes. In November and December its correlation with the rates "
     "predicted without it is also about zero, so I excluded it."),
    ("Rates climb at the end of each quarter.", "The rise builds over roughly the last 40 days, reaches about "
     "4–5%, then resets. December ends a quarter, so I model this explicitly."),
    ("The market sets a weekly rhythm.", "market_index peaks around Thursday. There is also a steady upward "
     "drift of about 7% a year.")])
figure(OUT / "fig_quote_signal.png", "Figure 1. August and Nov–Dec show no relationship. Nov–Dec uses predicted rates because actual rates are hidden.")
para(f"A random split hides this problem. There, adding quote_signal appears to cut LightGBM's error from "
     f"{abl['LightGBM without quote_signal, random split']:.2f}% to {abl['LightGBM with quote_signal, random split']:.2f}%. "
     f"On a forward split it raises the error from {abl['LightGBM without quote_signal, forward split']:.2f}% to "
     f"{abl['LightGBM with quote_signal, forward split']:.2f}%.")
figure(OUT / "fig_time.png", "Figure 2. The quarter-end climb and the slow upward drift.")

doc.add_heading("Data quality", 1)
table(["Issue", "Training", "To predict", "Treatment"],
      [["Corrupted rates, off by more than 2x", "677", "Hidden", "Removed from training only"],
       ["Negative weights", "292", "145", "Absolute value; they price like normal loads"],
       ["Missing weight", "300", "165", "Typical weight, 31,400 lb"],
       ["Missing market_index", "374", "249", "That day's average"]], [2.4, 0.9, 1.0, 2.2])
para("Corrupted rates are easy to separate: normal loads sit within about 30% of the median for similar "
     "loads, and corrupted ones are off by a factor of at least two, with nothing in between. In "
     "validation, the filter is applied to each training fold separately. Including corrupted loads in the "
     f"test folds raises MAPE to {allrows.loc[best, 'MAPE%']:.2f}%, because those errors cannot be predicted.")

doc.add_heading("Model choice", 1)
table(["Model", "MAE", "RMSE", "MAPE"],
      [[k, f"${r['MAE']:.1f}", f"${r['RMSE']:.1f}", f"{r['MAPE%']:.2f}%"] for k, r in cv.iterrows()], [3.2, 1.1, 1.1, 1.1])
para("Price effects here are percentages, so an additive model of log rate fits naturally. It can also carry "
     "the trend and quarter-end climb into unseen dates, which tree models cannot do. A small LightGBM then "
     "corrects the remaining load-level patterns. It never sees dates.")
para(f"In September, the quarter-end feature reduced MAPE from {abl['Final model without ramp, September']:.2f}% "
     f"to {abl['Final model with ramp, September']:.2f}%.")

doc.add_heading("December prediction", 1)
official = ROOT / "scorer_results" / "candidate_december.png"
if official.exists():
    figure(official, "Figure 3. Fixed December prediction chart produced by score.py.")
else:
    figure(OUT / "december_preview.png", "Figure 3. PREVIEW ONLY. Run score.py, then build_report.py, to insert candidate_december.png.")
dec = pd.read_csv(ROOT / "data" / "december_chart_inputs.csv")["predicted_rate"]
para(f"The predicted rate rises from ${dec.iloc[0]:,.0f} on 1 December to ${dec.iloc[-1]:,.0f} on 31 December. "
     "The waves are the weekly market cycle and the climb is the quarter-end effect. The input file has no "
     "market_index, so I used each day's average from validation.csv, which is a feature and not a label.")

doc.add_heading("Limitations", 1)
bullets([
    ("Holidays:", "with less than a year of history, the model cannot learn a Thanksgiving or Christmas effect."),
    ("Quarter end:", "the December climb assumes the fourth quarter behaves like the first three."),
    ("Slight optimism:", "I found the quarter-end pattern while exploring all ten months, so the validation "
     "scores are not fully independent of that choice.")])
doc.save(ROOT / "report.docx")
