
import joblib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "experiments" / "single_model"

vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
model = joblib.load(MODEL_DIR / "logistic_regression.joblib")


def analyze_email(email_text):
    email_vector = vectorizer.transform([str(email_text)])

    prediction = int(model.predict(email_vector)[0])
    probability = float(model.predict_proba(email_vector)[0][1])

    return {
        "agent": "email",
        "prediction": "suspicious" if prediction == 1 else "normal",
        "suspicious_probability": probability,
        "cnn_analysis": analyze_email_cnn(email_text)
    }


import json
import re
import torch
import torch.nn as nn


CNN_DIR = PROJECT_ROOT / "experiments" / "single_model" / "cnn"
CNN_DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

with open(CNN_DIR / "vocab.json", "r", encoding="utf-8") as f:
    cnn_vocab = json.load(f)


class EmailCNN(nn.Module):

    def __init__(self, vocab_size, embedding_dim=128):
        super(EmailCNN, self).__init__()

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=0
        )
        self.conv1 = nn.Conv1d(
            embedding_dim, 128, kernel_size=5, padding=2
        )
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Linear(128, 1)

    def forward(self, x):
        x = self.embedding(x)
        x = x.permute(0, 2, 1)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.squeeze(2)
        x = self.fc(x)

        return x.squeeze(1)


cnn_model = EmailCNN(vocab_size=len(cnn_vocab))
cnn_state = torch.load(
    CNN_DIR / "cnn_model.pth",
    map_location=CNN_DEVICE
)
cnn_model.load_state_dict(cnn_state)
cnn_model.to(CNN_DEVICE)
cnn_model.eval()


def analyze_email_cnn(email_text):

    tokens = re.findall(r"\b\w+\b", str(email_text).lower())

    token_ids = [
        cnn_vocab.get(token, 1)
        for token in tokens[:200]
    ]

    token_ids += [0] * (200 - len(token_ids))

    input_tensor = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=CNN_DEVICE
    )

    with torch.no_grad():
        logits = cnn_model(input_tensor)
        probability = torch.sigmoid(logits).item()

    prediction = int(probability >= 0.5)

    return {
        "agent": "email_cnn",
        "prediction": "suspicious" if prediction == 1 else "normal",
        "suspicious_probability": probability
    }
