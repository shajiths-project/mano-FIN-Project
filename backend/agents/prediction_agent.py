import numpy as np
import logging
from typing import Dict, Any, List
from bayes_opt import BayesianOptimization
from models.oiesgp_model import OIESGPModel
from sklearn.model_selection import StratifiedKFold

logger = logging.getLogger(__name__)


def _make_bo_objective(X_train: np.ndarray, y_train: np.ndarray):
    """Return closure for Bayesian Optimisation (maximise CV accuracy)."""
    def objective(spectral_radius: float, input_scaling: float,
                  leaking_rate: float, ridge_alpha_log: float) -> float:
        ridge_alpha = 10 ** ridge_alpha_log
        from models.esn_model import EchoStateNetwork
        esn = EchoStateNetwork(
            reservoir_size  = 200,
            spectral_radius = spectral_radius,
            input_scaling   = input_scaling,
            leaking_rate    = leaking_rate,
            ridge_alpha     = ridge_alpha,
            mode            = "classify",
        )
        skf  = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        accs = []
        for tr, val in skf.split(X_train, y_train):
            try:
                esn.fit(X_train[tr], y_train[tr])
                accs.append(esn.score(X_train[val], y_train[val]))
            except Exception:
                accs.append(0.0)
        return float(np.mean(accs))
    return objective


class PredictionAgent:
    """
    Agent 4 — Prediction Agent

    1. Bayesian Optimization tunes ESN hyperparameters
    2. OIESGP (ESN + GP) predicts hypertension label + probability
    3. Returns: label, probability, confidence, model details
    """

    def __init__(self):
        self.model: OIESGPModel = None
        self.best_params: Dict  = {}
        self._trained = False

    # ── Training ──────────────────────────────────────────────
    def optimise_and_train(self, X: np.ndarray, y: np.ndarray,
                           init_points: int = 3, n_iter: int = 7):
        """Run BO then train final OIESGP on optimised params."""
        pbounds = {
            "spectral_radius": (0.5, 0.99),
            "input_scaling":   (0.01, 0.5),
            "leaking_rate":    (0.3, 1.0),
            "ridge_alpha_log": (-5, -1),
        }
        optimizer = BayesianOptimization(
            f=_make_bo_objective(X, y),
            pbounds=pbounds,
            random_state=42, verbose=0,
        )
        optimizer.maximize(init_points=init_points, n_iter=n_iter)

        bp = optimizer.max["params"]
        self.best_params = {
            "spectral_radius": round(bp["spectral_radius"], 4),
            "input_scaling":   round(bp["input_scaling"], 4),
            "leaking_rate":    round(bp["leaking_rate"], 4),
            "ridge_alpha":     round(10 ** bp["ridge_alpha_log"], 6),
            "bo_accuracy":     round(optimizer.max["target"], 4),
        }
        logger.info(f"[PredictionAgent] BO best: {self.best_params}")
        self._train_model(X, y)

    def train(self, X: np.ndarray, y: np.ndarray):
        """Quick train with default hyperparameters (no BO)."""
        self._train_model(X, y)

    def _train_model(self, X: np.ndarray, y: np.ndarray):
        params = {k: v for k, v in self.best_params.items()
                  if k in ("spectral_radius", "input_scaling",
                            "leaking_rate", "ridge_alpha")}
        self.model = OIESGPModel(**params) if params else OIESGPModel()
        self.model.fit(X, y)
        self._trained = True
        logger.info("[PredictionAgent] OIESGP trained")

    # ── Inference ─────────────────────────────────────────────
    def predict(self, X_seq: np.ndarray) -> Dict[str, Any]:
        """
        X_seq: (1, seq_len, n_features)
        Returns prediction dict.
        """
        if not self._trained:
            raise RuntimeError("PredictionAgent not trained.")

        labels, probas = self.model.predict(X_seq)
        prob     = float(probas[0])
        label    = int(labels[0])
        conf     = self.model.confidence(prob)

        result = {
            "hypertension":        label,
            "hypertension_prob":   round(prob, 4),
            "confidence":          round(conf, 1),
            "best_params":         self.best_params,
        }
        logger.info(f"[PredictionAgent] HTN={label} prob={prob:.3f} conf={conf:.1f}%")
        return result
