"""CNN-BiLSTM model for Remaining Useful Life prediction with motor type embedding."""

import torch
import torch.nn as nn


class CNNBiLSTM(nn.Module):
    """
    1D-CNN feature extractor → Bidirectional LSTM → [concat type embedding] → Dense head.

    Inputs:
        x:          (batch, seq_len, n_features)  — time series features
        motor_type: (batch,) int64                — motor type index
    Output:
        (batch,) — predicted RUL in [0, 1]

    Architecture:
        Conv1D(n_features → filters[0], k=5) + ReLU + BN
        Conv1D(filters[0] → filters[1], k=5) + ReLU + BN
        MaxPool1D(2)
        Bidirectional LSTM(filters[1], hidden)
        [concat Embedding(n_types, embed_dim)]
        Dropout
        Dense(2*hidden + embed_dim → 32) + ReLU
        Dense(32 → 1) + Sigmoid
    """

    def __init__(
        self,
        n_features: int = 12,
        cnn_filters: list = None,
        cnn_kernel: int = 5,
        lstm_hidden: int = 64,
        lstm_layers: int = 1,
        dropout: float = 0.3,
        n_motor_types: int = 1,
        type_embed_dim: int = 8,
    ):
        super().__init__()

        if cnn_filters is None:
            cnn_filters = [32, 64]

        # Motor type embedding
        self.type_embedding = nn.Embedding(n_motor_types, type_embed_dim)

        # Conv1D expects (batch, channels, seq_len), so we permute in forward()
        self.conv1 = nn.Conv1d(
            n_features, cnn_filters[0], kernel_size=cnn_kernel, padding="same"
        )
        self.bn1 = nn.BatchNorm1d(cnn_filters[0])

        self.conv2 = nn.Conv1d(
            cnn_filters[0], cnn_filters[1], kernel_size=cnn_kernel, padding="same"
        )
        self.bn2 = nn.BatchNorm1d(cnn_filters[1])

        self.pool = nn.MaxPool1d(kernel_size=2)
        self.relu = nn.ReLU()

        self.lstm = nn.LSTM(
            input_size=cnn_filters[1],
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)

        # +type_embed_dim because we concatenate motor type embedding
        self.fc1 = nn.Linear(lstm_hidden * 2 + type_embed_dim, 32)
        self.fc2 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, motor_type=None):
        """
        x:          (batch, seq_len, n_features)
        motor_type: (batch,) int64 — motor type index. If None, uses type 0.
        """
        batch_size = x.size(0)

        # CNN expects (batch, channels, seq_len)
        x = x.permute(0, 2, 1)

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)

        # Back to (batch, seq_len', channels) for LSTM
        x = x.permute(0, 2, 1)

        # LSTM — use last hidden state from both directions
        lstm_out, _ = self.lstm(x)
        x = lstm_out[:, -1, :]  # last time step: (batch, 2*hidden)

        # Motor type embedding
        if motor_type is None:
            motor_type = torch.zeros(batch_size, dtype=torch.long, device=x.device)
        type_emb = self.type_embedding(motor_type)  # (batch, embed_dim)

        # Concatenate LSTM output with type embedding
        x = torch.cat([x, type_emb], dim=1)  # (batch, 2*hidden + embed_dim)

        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.sigmoid(self.fc2(x))

        return x.squeeze(-1)  # (batch,)
