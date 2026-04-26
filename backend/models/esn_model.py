import numpy as np
from sklearn.linear_model import RidgeClassifier, Ridge
import warnings
warnings.filterwarnings("ignore")


class EchoStateNetwork:
    """
    Echo State Network — Reservoir Computing for temporal sequences.

    Training:  X shape (n_patients, seq_len, n_features)
    Inference: X shape (1, seq_len, n_features)

    The reservoir processes each time step sequentially and the
    final state is used as a feature vector for classification/regression.
    """

    def __init__(
        self,
        reservoir_size: int = 300,
        spectral_radius: float = 0.95,
        input_scaling:   float = 0.1,
        sparsity:        float = 0.1,
        ridge_alpha:     float = 1e-3,
        leaking_rate:    float = 0.8,
        random_state:    int   = 42,
        mode:            str   = "classify",   # "classify" | "regress"
    ):
        self.reservoir_size = reservoir_size
        self.spectral_radius = spectral_radius
        self.input_scaling   = input_scaling
        self.sparsity        = sparsity
        self.ridge_alpha     = ridge_alpha
        self.leaking_rate    = leaking_rate
        self.mode            = mode
        self.rng = np.random.RandomState(random_state)

        self._W    = None    # Reservoir (N×N)
        self._W_in = None    # Input     (N×F)
        self._model = None
        self._is_fitted = False
        self._build_reservoir()

    # ── Build ────────────────────────────────────────────────
    def _build_reservoir(self):
        N = self.reservoir_size
        W = self.rng.randn(N, N)
        mask = self.rng.rand(N, N)
        W[mask > self.sparsity] = 0.0
        eigs = np.linalg.eigvals(W)
        sr   = np.max(np.abs(eigs))
        if sr > 0:
            W *= self.spectral_radius / sr
        self._W = W

    def _init_input_weights(self, n_features: int):
        self._W_in = self.rng.randn(self.reservoir_size, n_features) * self.input_scaling

    # ── Dynamics ─────────────────────────────────────────────
    def _step(self, state: np.ndarray, u: np.ndarray) -> np.ndarray:
        pre = self._W @ state + self._W_in @ u
        return (1 - self.leaking_rate) * state + self.leaking_rate * np.tanh(pre)

    def _run_sequence(self, seq: np.ndarray) -> np.ndarray:
        """
        seq: (T, F)  → final reservoir state (N,)
        Also returns mean state for richer features.
        """
        n_features = seq.shape[1]
        if self._W_in is None:
            self._init_input_weights(n_features)

        state  = np.zeros(self.reservoir_size)
        states = []
        for t in range(len(seq)):
            state = self._step(state, seq[t])
            states.append(state.copy())

        states = np.array(states)          # (T, N)
        # Concatenate final + mean state → richer feature
        return np.concatenate([states[-1], states.mean(axis=0)])

    def _collect_features(self, X: np.ndarray) -> np.ndarray:
        """X: (n, T, F) → features (n, 2*N)"""
        n_features = X.shape[2]
        if self._W_in is None:
            self._init_input_weights(n_features)
        return np.array([self._run_sequence(X[i]) for i in range(len(X))])

    # ── Fit / Predict ─────────────────────────────────────────
    def fit(self, X: np.ndarray, y: np.ndarray):
        """X: (n, T, F), y: (n,)"""
        feats = self._collect_features(X)
        if self.mode == "classify":
            self._model = RidgeClassifier(alpha=self.ridge_alpha)
        else:
            self._model = Ridge(alpha=self.ridge_alpha)
        self._model.fit(feats, y)
        self._is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(self._collect_features(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Soft probability via decision function sigmoid."""
        feats = self._collect_features(X)
        scores = self._model.decision_function(feats)
        if scores.ndim == 1:
            prob = 1 / (1 + np.exp(-scores))
            return np.column_stack([1 - prob, prob])
        return scores

    def get_features(self, X: np.ndarray) -> np.ndarray:
        """Return raw reservoir features (n, 2*N) for GP layer."""
        return self._collect_features(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        preds = self.predict(X)
        return float(np.mean(preds == y))
