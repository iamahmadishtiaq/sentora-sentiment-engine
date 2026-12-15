"""
Deep Learning Architectures for Sentora AI (3-Class Sentiment Classification):
1. Stacked Bidirectional GRU (BiGRU Baseline)
2. Hybrid 1D-CNN + Bidirectional LSTM with Dual Pooling (CNN-BiLSTM Champion)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class StackedBiGRU(nn.Module):
    """2-Layer Bidirectional GRU with Temporal Mean+Max Pooling."""
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=128, num_classes=3, dropout=0.35):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.bn = nn.BatchNorm1d(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        emb = self.embedding(x)
        out, _ = self.gru(emb)
        pooled = torch.mean(out, dim=1)
        normed = self.bn(pooled)
        feat = self.dropout(normed)
        feat = F.relu(self.fc1(feat))
        feat = self.dropout(feat)
        return self.fc2(feat)


class CNNBiLSTM(nn.Module):
    """Hybrid 1D-CNN Phrase Extractor + Bidirectional LSTM + Attention Pooling."""
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=128, num_classes=3, dropout=0.35):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv = nn.Conv1d(embedding_dim, 128, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.att_proj = nn.Linear(hidden_dim * 2, 64)
        self.att_score = nn.Linear(64, 1, bias=False)
        self.bn = nn.BatchNorm1d(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)  # [B, E, L]
        conv_out = F.relu(self.conv(emb)).transpose(1, 2)  # [B, L, 128]
        out, _ = self.lstm(conv_out)
        u = torch.tanh(self.att_proj(out))
        weights = F.softmax(self.att_score(u), dim=1)
        context = torch.sum(out * weights, dim=1)
        normed = self.bn(context)
        feat = self.dropout(normed)
        feat = F.relu(self.fc1(feat))
        feat = self.dropout(feat)
        return self.fc2(feat)


if __name__ == "__main__":
    dummy = torch.randint(0, 1000, (4, 64), dtype=torch.long)
    print("StackedBiGRU:", StackedBiGRU(1000)(dummy).shape)
    print("CNNBiLSTM:", CNNBiLSTM(1000)(dummy).shape)
