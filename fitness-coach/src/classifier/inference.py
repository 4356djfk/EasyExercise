import sys
import os
from typing import Any
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from classifier.model.classifier import RiskClassifier
from classifier.data.dataset import encode_user_features, encode_action_features

RISK_LABELS = ["safe", "caution", "high"]


class RiskInference:
    def __init__(self, model_path: str = "models/classifier.pt"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = RiskClassifier(
            user_input_dim=12, action_input_dim=58,
            user_hidden_dims=[64, 128], action_hidden_dims=[128, 128],
            embed_dim=128, num_heads=4, fusion_hidden_dim=256,
            num_classes=3, dropout=0.3,
        )
        self.model = torch.jit.load(model_path, map_location=self.device)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, user: dict[str, Any], exercise: dict[str, Any]) -> dict[str, Any]:
        uf = encode_user_features(user).unsqueeze(0).to(self.device)
        af = encode_action_features(exercise).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(uf, af)
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu()
        label_idx = probs.argmax().item()
        return {
            "risk": RISK_LABELS[label_idx],
            "probability": round(probs[label_idx].item(), 4),
            "scores": {RISK_LABELS[i]: round(probs[i].item(), 4) for i in range(3)}
        }

    def predict_batch(self, user: dict[str, Any], exercises: list[dict]) -> list[dict]:
        results = []
        for ex in exercises:
            results.append(self.predict(user, ex))
        return results
