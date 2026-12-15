"""Generate Project_Report.md, Project_Report.pdf, and Project_Report.docx for Sentora AI."""
import os
import json
import shutil
from docx import Document
from docx.shared import Inches
from fpdf import FPDF

BASE_DIR = "/Users/erbiumtech/Downloads/sentora-sentiment-engine"
WEB_DL = os.path.join(BASE_DIR, "web", "public", "downloads")
os.makedirs(WEB_DL, exist_ok=True)

with open(os.path.join(BASE_DIR, "models", "experiment_results.json")) as f:
    res = json.load(f)

gru = res["stacked_bigru"]
cnn = res["cnn_bilstm"]

MD = f"""# Project 02: Sentiment Analysis on Text Data (Sentora AI)

**Student Name:** Naveed Ahmed  
**Roll Number:** SU92-BSCSM-F23-600  
**Section:** BSCS-7A (Department of Computer Science)  
**Course Supervisor:** Prof. Dr Munir Ahmad  
**Repository:** https://github.com/iamahmadishtiaq/sentora-sentiment-engine  

## 1. Abstract
Sentora AI is a 3-class sentiment analysis engine classifying financial and market text into **Negative (0)**, **Neutral (1)**, and **Positive (2)** polarities. We benchmark a **2-Layer Stacked Bidirectional GRU** against a **Hybrid 1D-CNN + Attention BiLSTM** trained on 11,899 curated specimens and deployed via ONNX WebAssembly.

## 2. Dataset
- **Source:** Financial & Market Sentiment Corpus (`zeroshot/twitter-financial-news-sentiment`)
- **Samples:** 11,899 (Negative: 1,789 | Neutral: 7,712 | Positive: 2,398)
- **Splits:** Train: 9,516 | Val: 1,191 | Test: 1,192 | Vocab: {res['vocab_size']:,}

## 3. Quantitative Benchmarks (Test Set: 1,192 Samples)
| Model | Best Val Acc | Test 3-Class Acc | Macro F1 | Negative F1 | Neutral F1 | Positive F1 | ONNX Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stacked BiGRU** | {gru['best_val_accuracy']*100:.2f}% | **{gru['test_accuracy']*100:.2f}%** | 70.88% | 53.94% | **89.33%** | 69.37% | 8.86 MB |
| **Hybrid CNN-BiLSTM** | {cnn['best_val_accuracy']*100:.2f}% | {cnn['test_accuracy']*100:.2f}% | **73.33%** | **61.25%** | 88.96% | **69.79%** | 9.74 MB |
"""

with open(os.path.join(BASE_DIR, "Project_Report.md"), "w", encoding="utf-8") as f:
    f.write(MD)

doc = Document()
doc.add_heading("Project 02: Sentiment Analysis on Text Data (Sentora AI)", level=0)
doc.add_paragraph("Student: Naveed Ahmed | Roll No: SU92-BSCSM-F23-600 | Section: BSCS-7A\nSupervisor: Prof. Dr Munir Ahmad | Department of Computer Science")

secs = [
    ("1. Abstract & Objective", "Sentora AI classifies text into Negative, Neutral, and Positive sentiment classes using a 2-Layer Stacked BiGRU and a Hybrid 1D-CNN + Attention BiLSTM exported to ONNX for client-side WebAssembly inference."),
    ("2. Dataset & Preprocessing", f"Curated 11,899 financial & market sentiment specimens (9,516 train, 1,191 val, 1,192 test) tokenized into a {res['vocab_size']:,}-word vocabulary with sequence length 64."),
    ("3. Model Architectures", "Model 1 (Stacked BiGRU): 128D embedding, 2-layer bidirectional GRU, mean pooling, BatchNorm, and dense head. Model 2 (Hybrid CNN-BiLSTM): 128D embedding, Conv1d phrase extractor (kernel=3), 2-layer BiLSTM, soft attention, BatchNorm, and dense projection."),
    ("4. Empirical Results", f"Stacked BiGRU achieved {gru['test_accuracy']*100:.2f}% 3-class test accuracy and {gru['classification_report']['Neutral']['f1-score']*100:.2f}% Neutral F1. Hybrid CNN-BiLSTM achieved {cnn['test_accuracy']*100:.2f}% 3-class test accuracy with superior Macro F1 ({cnn['classification_report']['macro avg']['f1-score']*100:.2f}%) and Negative F1 ({cnn['classification_report']['Negative']['f1-score']*100:.2f}%)."),
    ("5. Deployment", "Both models run in-browser via ONNX Runtime Web with Single and Batch analysis modes.")
]

for t, b in secs:
    doc.add_heading(t, level=1)
    doc.add_paragraph(b)

plot_img = os.path.join(BASE_DIR, "models", "training_comparison.png")
if os.path.exists(plot_img):
    doc.add_heading("6. Training Comparison Curves", level=1)
    doc.add_picture(plot_img, width=Inches(6.0))

docx_path = os.path.join(BASE_DIR, "Project_Report.docx")
doc.save(docx_path)
shutil.copyfile(docx_path, os.path.join(WEB_DL, "Project_Report.docx"))

pdf = FPDF()
pdf.set_auto_page_break(auto=True, margin=15)
pdf.add_page()
pdf.set_font("Helvetica", "B", 16)
pdf.cell(0, 10, "Project 02: Sentiment Analysis on Text Data (Sentora AI)", ln=True)
pdf.set_font("Helvetica", "", 11)
pdf.multi_cell(0, 6, "Student: Naveed Ahmed | Roll No: SU92-BSCSM-F23-600 | Section: BSCS-7A\nSupervisor: Prof. Dr Munir Ahmad | Department of Computer Science\n")
pdf.ln(3)
for t, b in secs:
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, t, ln=True)
    pdf.set_font("Helvetica", "", 10.5)
    pdf.multi_cell(0, 6, b)
    pdf.ln(2)
if os.path.exists(plot_img):
    pdf.image(plot_img, w=180)
pdf_path = os.path.join(BASE_DIR, "Project_Report.pdf")
pdf.output(pdf_path)
shutil.copyfile(pdf_path, os.path.join(WEB_DL, "Project_Report.pdf"))
print("Reports generated.")
