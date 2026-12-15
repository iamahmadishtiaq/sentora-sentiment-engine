"""
Train StackedBiGRU and Hybrid CNN-BiLSTM on 3-Class Financial & Market Sentiment Dataset,
Evaluate 3-Class & Binary Polarity Metrics, and Export ONNX Models for Browser WASM.
"""
import os
import re
import csv
import json
import time
import copy
import shutil
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import numpy as np

from model_defs import StackedBiGRU, CNNBiLSTM

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
WEB_MODELS_DIR = os.path.join(BASE_DIR, "web", "public", "models")
WEB_DOWNLOADS_DIR = os.path.join(BASE_DIR, "web", "public", "downloads")

for d in [MODELS_DIR, WEB_MODELS_DIR, WEB_DOWNLOADS_DIR]:
    os.makedirs(d, exist_ok=True)

MAX_VOCAB_SIZE = 14000
MAX_SEQ_LEN = 64
BATCH_SIZE = 64
NUM_CLASSES = 3
CLASSES = ["Negative", "Neutral", "Positive"]


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def tokenize(text):
    return re.findall(r"\b\w+\b|[!?.%$]", text.lower())


def build_vocab(csv_path, max_size=MAX_VOCAB_SIZE):
    word_counts = Counter()
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            word_counts.update(tokenize(row["text"]))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in word_counts.most_common(max_size - 2):
        vocab[word] = len(vocab)
    print(f"Vocabulary built: {len(vocab):,} tokens")
    return vocab


class SentimentDataset(Dataset):
    def __init__(self, csv_path, vocab, max_len=MAX_SEQ_LEN):
        self.samples = []
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.samples.append((row["text"], int(row["label"])))
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text, label = self.samples[idx]
        tokens = tokenize(text)
        ids = [self.vocab.get(t, 1) for t in tokens][:self.max_len]
        if len(ids) < self.max_len:
            ids += [0] * (self.max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, device, name):
    print(f"\nTraining {name} on {device} for {num_epochs} epochs...")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(inputs)
            loss = criterion(out, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item() * inputs.size(0)
            tr_correct += (out.argmax(1) == labels).sum().item()
            tr_total += inputs.size(0)

        if scheduler:
            scheduler.step()

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                out = model(inputs)
                loss = criterion(out, labels)
                val_loss += loss.item() * inputs.size(0)
                val_correct += (out.argmax(1) == labels).sum().item()
                val_total += inputs.size(0)

        tr_acc = tr_correct / tr_total
        val_acc = val_correct / val_total
        history["train_loss"].append(tr_loss / tr_total)
        history["val_loss"].append(val_loss / val_total)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)

        if val_acc >= best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

        print(f"  Epoch {epoch:02d}/{num_epochs} | Train Acc: {tr_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}% | Val Loss: {val_loss/val_total:.4f} ({time.time()-t0:.1f}s)")

    model.load_state_dict(best_weights)
    return model, history, best_acc


def evaluate_model(model, loader, device):
    model.eval()
    all_preds, all_labels, all_logits = [], [], []
    with torch.no_grad():
        for inputs, labels in loader:
            out = model(inputs.to(device)).cpu()
            all_logits.append(out)
            all_preds.extend(out.argmax(1).tolist())
            all_labels.extend(labels.tolist())

    report = classification_report(all_labels, all_preds, target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds).tolist()

    logits_t = torch.cat(all_logits, dim=0)
    labels_np = np.array(all_labels)
    polar_mask = (labels_np == 0) | (labels_np == 2)
    polar_logits = logits_t[polar_mask]
    polar_preds = np.where(polar_logits[:, 2].numpy() >= polar_logits[:, 0].numpy(), 2, 0)
    polar_acc = float(accuracy_score(labels_np[polar_mask], polar_preds))

    return report, cm, polar_acc


def export_onnx(model, out_path):
    model_cpu = copy.deepcopy(model).cpu()
    model_cpu.eval()
    dummy = torch.randint(0, 100, (1, MAX_SEQ_LEN), dtype=torch.long)
    torch.onnx.export(
        model_cpu,
        dummy,
        out_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    sz = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Exported ONNX: {out_path} ({sz:.2f} MB)")


def main():
    device = get_device()
    train_csv = os.path.join(DATASET_DIR, "train.csv")
    val_csv = os.path.join(DATASET_DIR, "val.csv")
    test_csv = os.path.join(DATASET_DIR, "test.csv")

    vocab = build_vocab(train_csv)
    for p in [os.path.join(MODELS_DIR, "vocab.json"), os.path.join(WEB_MODELS_DIR, "vocab.json")]:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(vocab, f)

    train_ds = SentimentDataset(train_csv, vocab)
    val_ds = SentimentDataset(val_csv, vocab)
    test_ds = SentimentDataset(test_csv, vocab)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    # 1. Stacked BiGRU
    bigru = StackedBiGRU(len(vocab), embedding_dim=128, hidden_dim=128, num_classes=NUM_CLASSES).to(device)
    bigru_opt = optim.AdamW(bigru.parameters(), lr=1.8e-3, weight_decay=1e-4)
    bigru_sched = optim.lr_scheduler.CosineAnnealingLR(bigru_opt, T_max=8)
    bigru, bigru_hist, bigru_best = train_model(bigru, train_loader, val_loader, criterion, bigru_opt, bigru_sched, 8, device, "Stacked BiGRU")
    bigru_report, bigru_cm, bigru_polar = evaluate_model(bigru, test_loader, device)

    bigru_pth = os.path.join(MODELS_DIR, "bigru_sentiment.pth")
    torch.save(bigru.state_dict(), bigru_pth)
    shutil.copyfile(bigru_pth, os.path.join(WEB_DOWNLOADS_DIR, "bigru_sentiment.pth"))
    export_onnx(bigru, os.path.join(WEB_MODELS_DIR, "bigru_sentiment.onnx"))

    # 2. Hybrid 1D-CNN + BiLSTM
    cnnbilstm = CNNBiLSTM(len(vocab), embedding_dim=128, hidden_dim=128, num_classes=NUM_CLASSES).to(device)
    cnn_opt = optim.AdamW(cnnbilstm.parameters(), lr=1.8e-3, weight_decay=1e-4)
    cnn_sched = optim.lr_scheduler.CosineAnnealingLR(cnn_opt, T_max=8)
    cnnbilstm, cnn_hist, cnn_best = train_model(cnnbilstm, train_loader, val_loader, criterion, cnn_opt, cnn_sched, 8, device, "Hybrid CNN-BiLSTM")
    cnn_report, cnn_cm, cnn_polar = evaluate_model(cnnbilstm, test_loader, device)

    cnn_pth = os.path.join(MODELS_DIR, "cnn_bilstm_sentiment.pth")
    torch.save(cnnbilstm.state_dict(), cnn_pth)
    shutil.copyfile(cnn_pth, os.path.join(WEB_DOWNLOADS_DIR, "cnn_bilstm_sentiment.pth"))
    export_onnx(cnnbilstm, os.path.join(WEB_MODELS_DIR, "cnn_bilstm_sentiment.onnx"))

    results = {
        "classes": CLASSES,
        "vocab_size": len(vocab),
        "max_seq_len": MAX_SEQ_LEN,
        "dataset_size": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "stacked_bigru": {
            "model_architecture": "Stacked Bidirectional GRU (2-Layer)",
            "best_val_accuracy": bigru_best,
            "test_accuracy": bigru_report["accuracy"],
            "binary_polarity_accuracy": bigru_polar,
            "final_val_loss": bigru_hist["val_loss"][-1],
            "classification_report": bigru_report,
            "confusion_matrix": bigru_cm,
        },
        "cnn_bilstm": {
            "model_architecture": "Hybrid 1D-CNN + Attention BiLSTM",
            "best_val_accuracy": cnn_best,
            "test_accuracy": cnn_report["accuracy"],
            "binary_polarity_accuracy": cnn_polar,
            "final_val_loss": cnn_hist["val_loss"][-1],
            "classification_report": cnn_report,
            "confusion_matrix": cnn_cm,
        },
    }

    with open(os.path.join(MODELS_DIR, "experiment_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Stacked BiGRU Test 3-Class:     {bigru_report['accuracy']*100:.2f}% | Polarity: {bigru_polar*100:.2f}%")
    print(f"Hybrid CNN-BiLSTM Test 3-Class: {cnn_report['accuracy']*100:.2f}% | Polarity: {cnn_polar*100:.2f}%")
    print("=" * 60)

    # Dark Emerald & Gold Styled Training Curves
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="#0a0d12")
    for ax in axes:
        ax.set_facecolor("#11161f")
        ax.grid(True, alpha=0.2, color="#10b981")

    epochs = range(1, len(bigru_hist["val_acc"]) + 1)
    axes[0].plot(epochs, [x * 100 for x in bigru_hist["val_acc"]], label="Stacked BiGRU Val Acc", marker="o", color="#f59e0b", linewidth=2.2)
    axes[0].plot(epochs, [x * 100 for x in cnn_hist["val_acc"]], label="Hybrid CNN-BiLSTM Val Acc", marker="s", color="#10b981", linewidth=2.6)
    axes[0].set_title("Validation Accuracy (%) Across Epochs", fontsize=13, fontweight="bold", color="#f8fafc", pad=12)
    axes[0].set_xlabel("Epoch", color="#cbd5e1")
    axes[0].set_ylabel("Accuracy (%)", color="#cbd5e1")
    axes[0].legend(facecolor="#0a0d12", edgecolor="#334155")

    axes[1].plot(epochs, bigru_hist["val_loss"], label="Stacked BiGRU Val Loss", marker="o", color="#f59e0b", linewidth=2.2)
    axes[1].plot(epochs, cnn_hist["val_loss"], label="Hybrid CNN-BiLSTM Val Loss", marker="s", color="#10b981", linewidth=2.6)
    axes[1].set_title("Validation Loss Across Epochs", fontsize=13, fontweight="bold", color="#f8fafc", pad=12)
    axes[1].set_xlabel("Epoch", color="#cbd5e1")
    axes[1].set_ylabel("Loss", color="#cbd5e1")
    axes[1].legend(facecolor="#0a0d12", edgecolor="#334155")

    plt.tight_layout()
    plot_path = os.path.join(MODELS_DIR, "training_comparison.png")
    plt.savefig(plot_path, dpi=200, facecolor="#0a0d12")
    plt.close()
    shutil.copyfile(plot_path, os.path.join(BASE_DIR, "web", "public", "training_comparison.png"))


if __name__ == "__main__":
    main()
