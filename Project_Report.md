# Project 02: Sentiment Analysis on Text Data (Sentora AI)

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
- **Splits:** Train: 9,516 | Val: 1,191 | Test: 1,192 | Vocab: 14,000

## 3. Quantitative Benchmarks (Test Set: 1,192 Samples)
| Model | Best Val Acc | Test 3-Class Acc | Macro F1 | Negative F1 | Neutral F1 | Positive F1 | ONNX Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stacked BiGRU** | 79.85% | **81.63%** | 70.88% | 53.94% | **89.33%** | 69.37% | 8.86 MB |
| **Hybrid CNN-BiLSTM** | 79.85% | 81.46% | **73.33%** | **61.25%** | 88.96% | **69.79%** | 9.74 MB |
