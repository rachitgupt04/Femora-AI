import torch
import torch.nn as nn

class AttentionPooling(nn.Module):
    def __init__(self, input_dim=256, attention_dim=128):
        super().__init__()

        self.score = nn.Sequential(
            nn.Linear(input_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1)
        )

    def forward(self, x):
        weights = torch.softmax(self.score(x), dim=1)
        context = torch.sum(weights * x, dim=1)
        return context, weights.squeeze(-1)


class BiLSTMAttention(nn.Module):
    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=768,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.35)

        self.attention = AttentionPooling(
            input_dim=256,
            attention_dim=128
        )

        self.shared = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.age_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        self.sex_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        sequence, _ = self.lstm(x)
        sequence = self.dropout(sequence)

        context, attention_weights = self.attention(sequence)
        shared = self.shared(context)

        return {
            "age": self.age_head(shared),
            "sex_logits": self.sex_head(shared),
            "attention": attention_weights
        }

