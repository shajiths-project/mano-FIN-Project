import numpy as np
import logging
from typing import Dict, Any
from models.tft_model import TFTWrapper

logger = logging.getLogger(__name__)

class TemporalAgent:
    """
    Agent 3 — Temporal Representation Agent
    Applies the Temporal Fusion Transformer (TFT) on patient sequences.
    """

    N_FEATURES = 8
    FEAT_NAMES = ["systolic_bp", "diastolic_bp", "heart_rate", "bmi", "age", "smoking_score", "cholesterol", "glucose"]

    def __init__(self, hidden: int = 64):
        self.tft = TFTWrapper(n_features=self.N_FEATURES, hidden=hidden)
        self._trained = False

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 40):
        # X: (N, 8). Convert to (N, 1, 8)
        X_seq = X[:, np.newaxis, :]
        self.tft.fit(X_seq, y, epochs=epochs)
        self._trained = True
        acc = self.tft.accuracy(X_seq, y)
        logger.info(f"[TemporalAgent] TFT trained — train accuracy: {acc:.3f}")

    def process(self, norm_features: np.ndarray) -> Dict[str, Any]:
        """ norm_features: (8,) """
        seq = norm_features[np.newaxis, np.newaxis, :] # (1, 1, 8)
        proba = self.tft.predict_proba(seq)
        emb = self.tft.extract_embeddings(seq)

        htn_prob = float(proba[0, 1])
        label = int(htn_prob >= 0.5)

        feat_imp = np.abs(emb[0])
        feat_imp = feat_imp / (feat_imp.sum() + 1e-8)
        
        # Approximate feature importance for 8 features by chunking the embedding
        chunk = max(1, len(feat_imp) // self.N_FEATURES)
        feat_scores = [float(feat_imp[i*chunk:(i+1)*chunk].mean()) for i in range(self.N_FEATURES)]
        feat_scores_norm = [v / (sum(feat_scores) + 1e-8) for v in feat_scores]

        result = {
            "tft_hypertension_prob": round(htn_prob, 4),
            "tft_prediction": label,
            "embedding_dim": len(emb[0]),
            "feature_importance": dict(zip(self.FEAT_NAMES, feat_scores_norm)),
        }
        logger.info(f"[TemporalAgent] TFT P(HTN)={htn_prob:.3f} label={label}")
        return result
