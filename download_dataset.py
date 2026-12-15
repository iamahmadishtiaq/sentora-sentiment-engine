"""
Download and prepare 3-Class Financial & Market Sentiment Dataset (zeroshot/twitter-financial-news-sentiment).
Original labels: 0 = Bearish (Negative), 1 = Bullish (Positive), 2 = Neutral
Remapped cleanly to: 0 = Negative, 1 = Neutral, 2 = Positive
"""
import os
import re
import csv
import random
import urllib.request
import zipfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
WEB_DL = os.path.join(BASE_DIR, "web", "public", "downloads")
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(WEB_DL, exist_ok=True)

TRAIN_URL = "https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment/resolve/main/sent_train.csv"
VALID_URL = "https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment/resolve/main/sent_valid.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}

# Original: 0=Bearish(Neg), 1=Bullish(Pos), 2=Neutral -> Standard: 0=Negative, 1=Neutral, 2=Positive
REMAP = {0: 0, 1: 2, 2: 1}
LABEL_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}


def clean_text(text):
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def fetch_csv(url, out_path):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r, open(out_path, "wb") as f:
        f.write(r.read())
    rows = []
    with open(out_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t = clean_text(row.get("text", ""))
            lbl = int(row["label"])
            if len(t) > 5 and lbl in REMAP:
                rows.append((t, REMAP[lbl]))
    return rows


def save_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label", "label_name"])
        for t, l in rows:
            w.writerow([t, l, LABEL_NAMES[l]])


def main():
    raw_tr = fetch_csv(TRAIN_URL, os.path.join(DATASET_DIR, "raw_train.csv"))
    raw_va = fetch_csv(VALID_URL, os.path.join(DATASET_DIR, "raw_valid.csv"))

    all_rows = raw_tr + raw_va
    random.seed(42)
    random.shuffle(raw_va)
    mid = len(raw_va) // 2
    val_rows = raw_va[:mid]
    test_rows = raw_va[mid:]

    save_csv(os.path.join(DATASET_DIR, "train.csv"), raw_tr)
    save_csv(os.path.join(DATASET_DIR, "val.csv"), val_rows)
    save_csv(os.path.join(DATASET_DIR, "test.csv"), test_rows)
    save_csv(os.path.join(DATASET_DIR, "sentiment_dataset.csv"), all_rows)

    dist = {0: 0, 1: 0, 2: 0}
    for _, l in all_rows:
        dist[l] += 1

    print(f"Total Curated Samples: {len(all_rows):,}")
    print(f"  Negative (0): {dist[0]:,} | Neutral (1): {dist[1]:,} | Positive (2): {dist[2]:,}")
    print(f"Splits -> Train: {len(raw_tr):,} | Val: {len(val_rows):,} | Test: {len(test_rows):,}")

    zip_path = os.path.join(WEB_DL, "sentora_dataset.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in ["train.csv", "val.csv", "test.csv", "sentiment_dataset.csv"]:
            zf.write(os.path.join(DATASET_DIR, fn), arcname=fn)
    print(f"Packaged zip: {zip_path} ({os.path.getsize(zip_path)/(1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
