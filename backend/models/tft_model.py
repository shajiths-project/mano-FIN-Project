import torch
import torch.nn as nn
import numpy as np
from typing import Tuple


class GatedResidualNetwork(nn.Module):
    def __init__(self, in_size: int, hidden: int, out_size: int, dropout: float = 0.1):
        super().__init__()
        self.fc1  = nn.Linear(in_size, hidden)
        self.fc2  = nn.Linear(hidden, out_size)
        self.gate = nn.Linear(hidden, out_size)
        self.norm = nn.LayerNorm(out_size)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Linear(in_size, out_size) if in_size != out_size else None

    def forward(self, x):
        res = self.skip(x) if self.skip else x
        h   = torch.relu(self.fc1(x))
        h   = self.drop(h)
        return self.norm(self.fc2(h) * torch.sigmoid(self.gate(h)) + res)


class TemporalFusionTransformer(nn.Module):
    """
    TFT for hypertension classification from patient time-series.
    Input:  (batch, seq_len=10, n_features=4)
    Output: (batch, 2)  → logits for [no_HTN, HTN]
    """

    def __init__(
        self,
        n_features:   int   = 4,
        hidden:       int   = 64,
        num_heads:    int   = 4,
        lstm_layers:  int   = 2,
        dropout:      float = 0.15,
        n_classes:    int   = 2,
    ):
        super().__init__()
        self.proj  = nn.Linear(n_features, hidden)
        self.lstm  = nn.LSTM(hidden, hidden, lstm_layers,
                             dropout=dropout if lstm_layers > 1 else 0.0,
                             batch_first=True)
        self.attn  = nn.MultiheadAttention(hidden, num_heads, dropout=dropout, batch_first=True)
        self.grn1  = GatedResidualNetwork(hidden, hidden, hidden, dropout)
        self.grn2  = GatedResidualNetwork(hidden, hidden, hidden, dropout)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.drop  = nn.Dropout(dropout)
        self.head  = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (logits, attention_weights)"""
        x   = self.drop(self.proj(x))
        out, _ = self.lstm(x)
        out = self.norm1(out)
        g1  = self.grn1(out)
        a, w = self.attn(g1, g1, g1)
        a   = self.norm2(a + g1)
        g2  = self.grn2(a)
        pooled = g2.mean(dim=1)           # temporal mean pooling
        return self.head(pooled), w

    def get_embeddings(self, x: torch.Tensor) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            p  = self.proj(x)
            o, _ = self.lstm(p)
            return o.mean(dim=1).cpu().numpy()


class TFTWrapper:
    """Train/predict wrapper around TemporalFusionTransformer."""

    def __init__(self, n_features: int = 4, hidden: int = 64, device: str = "cpu"):
        self.device = device
        self.model  = TemporalFusionTransformer(n_features=n_features, hidden=hidden).to(device)
        self.opt    = torch.optim.AdamW(self.model.parameters(), lr=3e-4, weight_decay=1e-4)
        self.sched  = torch.optim.lr_scheduler.OneCycleLR(
            self.opt, max_lr=3e-4, steps_per_epoch=10, epochs=40, pct_start=0.3
        )
        self.loss_fn = nn.CrossEntropyLoss()
        self._trained = False

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 40, batch_size: int = 32):
        """X: (n, T, F), y: (n,) int"""
        Xt = torch.FloatTensor(X).to(self.device)
        yt = torch.LongTensor(y).to(self.device)
        n  = len(Xt)

        # Reinitialise scheduler step count for this training run
        for ep in range(epochs):
            self.model.train()
            idx = torch.randperm(n)
            for i in range(0, n, batch_size):
                b  = idx[i: i + batch_size]
                logits, _ = self.model(Xt[b])
                loss = self.loss_fn(logits, yt[b])
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.opt.step()
        self._trained = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns (n, 2) softmax probabilities."""
        self.model.eval()
        Xt = torch.FloatTensor(X).to(self.device)
        with torch.no_grad():
            logits, _ = self.model(Xt)
        return torch.softmax(logits, dim=1).cpu().numpy()

    def extract_embeddings(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        Xt = torch.FloatTensor(X).to(self.device)
        return self.model.get_embeddings(Xt)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))
