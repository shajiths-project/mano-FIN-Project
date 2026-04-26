import numpy as np
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, Matern
from sklearn.preprocessing import StandardScaler
from models.esn_model import EchoStateNetwork
from typing import Tuple
import warnings
warnings.filterwarnings("ignore")


class OIESGPModel:
    """
    Optimized Integrated Echo State Gaussian Process (OIESGP) — Classification

    Pipeline:
      1. ESN processes each patient's temporal sequence → reservoir feature vector
      2. StandardScaler normalises features
      3. GaussianProcessClassifier trained on ESN features
         → outputs P(hypertension=1) with calibrated uncertainty

    Hyperparameters optimised externally by Bayesian Optimization.
    """

    def __init__(
        self,
        reservoir_size:  int   = 300,
        spectral_radius: float = 0.95,
        input_scaling:   float = 0.1,
        sparsity:        float = 0.1,
        ridge_alpha:     float = 1e-3,
        leaking_rate:    float = 0.8,
        random_state:    int   = 42,
    ):
        self.esn = EchoStateNetwork(
            reservoir_size  = reservoir_size,
            spectral_radius = spectral_radius,
            input_scaling   = input_scaling,
            sparsity        = sparsity,
            ridge_alpha     = ridge_alpha,
            leaking_rate    = leaking_rate,
            random_state    = random_state,
            mode            = "classify",
        )
        kernel = Matern(nu=1.5) + RBF(length_scale=1.0)
        self.gp = GaussianProcessClassifier(
            kernel          = kernel,
            random_state    = random_state,
            n_restarts_optimizer = 2,
            warm_start      = False,
        )
        self.scaler      = StandardScaler()
        self._is_fitted  = False
        self._use_esn    = True   # fallback: use ESN-Ridge if GP too slow

    # ──────────────────────────────────────────────────────────
    def fit(self, X: np.ndarray, y: np.ndarray):
        """X: (n, T, F), y: (n,) binary {0,1}"""
        # Step 1: get ESN reservoir features
        feats = self.esn.get_features(X)             # (n, 2*N)
        feats_s = self.scaler.fit_transform(feats)

        # Step 2: reduce to manageable size for GP
        max_gp = min(300, len(feats_s))
        rng    = np.random.RandomState(42)
        idx    = rng.choice(len(feats_s), max_gp, replace=False)

        # PCA-like: take top-50 dims via SVD to speed up GP
        U, S, Vt = np.linalg.svd(feats_s[idx], full_matrices=False)
        k = min(50, feats_s.shape[1])
        self._Vt_k = Vt[:k]                          # projection matrix
        feats_reduced = feats_s[idx] @ self._Vt_k.T  # (max_gp, k)

        self.gp.fit(feats_reduced, y[idx])
        self._is_fitted = True
        return self

    def _transform(self, feats_s: np.ndarray) -> np.ndarray:
        return feats_s @ self._Vt_k.T

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (predicted_labels, probabilities P(HTN=1))"""
        if not self._is_fitted:
            raise RuntimeError("OIESGP not fitted.")
        feats   = self.esn.get_features(X)
        feats_s = self.scaler.transform(feats)
        feats_r = self._transform(feats_s)
        proba   = self.gp.predict_proba(feats_r)[:, 1]   # P(HTN=1)
        labels  = (proba >= 0.5).astype(int)
        return labels, proba

    def confidence(self, proba: float) -> float:
        """Distance from 0.5 → confidence 50-99%."""
        return float(50 + abs(proba - 0.5) * 98)
