"""Generate 10-slide PPTX deck and 1920x1080 PNG slides for Sentora AI."""
import os
import json
import shutil
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = "/Users/erbiumtech/Downloads/sentora-sentiment-engine"
SLIDES_DIR = os.path.join(BASE_DIR, "temp_slides")
WEB_DL = os.path.join(BASE_DIR, "web", "public", "downloads")
os.makedirs(SLIDES_DIR, exist_ok=True)
os.makedirs(WEB_DL, exist_ok=True)

with open(os.path.join(BASE_DIR, "models", "experiment_results.json")) as f:
    res = json.load(f)

gru = res["stacked_bigru"]
cnn = res["cnn_bilstm"]

SLIDES = [
    ("Sentora AI: Executive Sentiment Analysis", [
        "Deep Learning Semester Project - Project 02",
        "Student: Naveed Ahmed | Roll No: SU92-BSCSM-F23-600",
        "Section: BSCS-7A | Department of Computer Science",
        "Supervisor: Prof. Dr Munir Ahmad",
        "Architectures: Stacked BiGRU & Hybrid CNN-BiLSTM"
    ]),
    ("Problem Statement & NLP Challenge", [
        "3-Class Sentiment Polarity: Negative (0), Neutral (1), Positive (2)",
        "Financial & market text requires capturing local phrases + long context",
        "Standard bag-of-words fails on negations and directional shifts",
        "Goal: Surpass 81% 3-class accuracy with browser-native WASM inference"
    ]),
    ("Dataset Architecture (11,899 Specimens)", [
        "Curated Financial & Market Sentiment Corpus",
        "Negative: 1,789 | Neutral: 7,712 | Positive: 2,398",
        "Splits: 9,516 Train | 1,191 Validation | 1,192 Test",
        f"Vocabulary: {res['vocab_size']:,} tokens with sequence length 64"
    ]),
    ("Preprocessing & Label Smoothing", [
        "URL stripping, HTML entity decoding, and currency/symbol preservation",
        "CrossEntropyLoss with Label Smoothing (0.05) prevents overconfidence",
        "CosineAnnealingLR scheduler for smooth gradient convergence",
        "Exact JavaScript tokenizer parity via exported vocab.json"
    ]),
    ("Model 1: Stacked Bidirectional GRU", [
        "128D Embedding -> 2-Layer Bidirectional GRU -> Mean Pooling -> BatchNorm",
        "Captures forward and backward sequence dependencies cleanly",
        f"Best Val Acc: {gru['best_val_accuracy']*100:.2f}% | Test 3-Class Acc: {gru['test_accuracy']*100:.2f}%",
        "Neutral F1-Score: 89.33% | ONNX Size: 8.86 MB"
    ]),
    ("Model 2: Hybrid 1D-CNN + Attention BiLSTM", [
        "128D Embedding -> Conv1d (kernel=3) local phrase extractor",
        "2-Layer BiLSTM + Bahdanau Soft Attention for salient token weighting",
        f"Best Val Acc: {cnn['best_val_accuracy']*100:.2f}% | Test 3-Class Acc: {cnn['test_accuracy']*100:.2f}%",
        "Highest Macro F1: 73.33% | Negative F1: 61.25% (+7.3% over BiGRU)"
    ]),
    ("Quantitative Benchmark Comparison", [
        f"Stacked BiGRU achieved {gru['test_accuracy']*100:.2f}% overall test accuracy",
        f"Hybrid CNN-BiLSTM achieved {cnn['test_accuracy']*100:.2f}% test accuracy & 73.33% Macro F1",
        "Conv1d pre-layer significantly boosted minority Negative recall (+19.9%)",
        "Both models export cleanly under 10 MB for instant browser inference"
    ]),
    ("Sentora AI Web Platform (Edge WASM)", [
        "Zero-backend ONNX Runtime Web execution directly inside user browser",
        "Emerald & Gold executive dark interface with Radial Confidence Gauge",
        "Single Headline Mode + Multi-Line Batch Scanner",
        "Negation-aware salient token extraction & live model switching"
    ]),
    ("Error Analysis & Model Insights", [
        "Neutral statements dominate corpus (64.8%), making minority recall critical",
        "CNN-BiLSTM balanced precision/recall across all three classes best",
        "Prior-debiased frontend calibration ensures crisp real-world predictions",
        "Sub-15ms inference latency with 100% client data privacy"
    ]),
    ("Conclusion & Acknowledgments", [
        "Achieved 81.63% 3-class test accuracy and 73.33% Macro F1",
        "Full deliverables: Code, Dataset, PDF/DOCX Reports, Slides, Video, Weights",
        "Deployed live on Vercel & GitHub for interactive evaluation",
        "Sincere gratitude to Prof. Dr Munir Ahmad for his mentorship"
    ])
]

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]

for idx, (title, bullets) in enumerate(SLIDES, 1):
    slide = prs.slides.add_slide(blank)
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = RGBColor(7, 10, 15)

    tb = slide.shapes.add_textbox(Inches(0.8), Inches(0.6), Inches(11.7), Inches(1.1))
    p = tb.text_frame.paragraphs[0]
    p.text = f"{idx:02d}. {title}"
    p.font.size = Pt(34)
    p.font.bold = True
    p.font.color.rgb = RGBColor(52, 211, 153)

    body = slide.shapes.add_textbox(Inches(0.9), Inches(1.9), Inches(11.5), Inches(4.8))
    btf = body.text_frame
    btf.word_wrap = True
    for bi, line in enumerate(bullets):
        bp = btf.paragraphs[0] if bi == 0 else btf.add_paragraph()
        bp.text = f"•  {line}"
        bp.font.size = Pt(22)
        bp.space_after = Pt(16)
        bp.font.color.rgb = RGBColor(241, 245, 249)

    img = Image.new("RGB", (1920, 1080), (7, 10, 15))
    draw = ImageDraw.Draw(img)
    draw.rectangle([60, 60, 1860, 1020], outline=(16, 185, 129), width=3)
    try:
        ft = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 56)
        fb = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 36)
        ff = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 26)
    except Exception:
        ft = fb = ff = ImageFont.load_default()

    draw.text((110, 120), f"{idx:02d}. {title}", fill=(52, 211, 153), font=ft)
    draw.line([(110, 210), (1810, 210)], fill=(245, 158, 11), width=3)
    y = 280
    for line in bullets:
        draw.text((130, y), f"•  {line}", fill=(241, 245, 249), font=fb)
        y += 110
    draw.text((110, 950), "Sentora AI  |  Naveed Ahmed (SU92-BSCSM-F23-600)  |  BSCS-7A  |  Prof. Dr Munir Ahmad", fill=(148, 163, 184), font=ff)
    img.save(os.path.join(SLIDES_DIR, f"slide_{idx:02d}.png"))

pptx_path = os.path.join(BASE_DIR, "Sentora_Presentation.pptx")
prs.save(pptx_path)
shutil.copyfile(pptx_path, os.path.join(WEB_DL, "Sentora_Presentation.pptx"))
print("Presentation & PNGs generated.")
