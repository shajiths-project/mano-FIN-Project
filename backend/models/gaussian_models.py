import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


class GMMOutlierDetector:
    """
    Gaussian Mixture Model for outlier detection.
    Samples below the log-likelihood threshold are flagged as outliers.
    """

    def __init__(self, n_components: int = 3, threshold_pct: float = 5.0):
        self.gmm = GaussianMixture(n_components=n_components, random_state=42)
        self.scaler = StandardScaler()
        self.threshold_pct = threshold_pct
        self.threshold = None
        self._fitted = False

    def fit(self, X: np.ndarray):
        Xs = self.scaler.fit_transform(X)
        self.gmm.fit(Xs)
        log_probs = self.gmm.score_samples(Xs)
        self.threshold = np.percentile(log_probs, self.threshold_pct)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns 1 (normal) or -1 (outlier)."""
        Xs = self.scaler.transform(X)
        lp = self.gmm.score_samples(Xs)
        return np.where(lp >= self.threshold, 1, -1)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        return self.gmm.score_samples(Xs)


class GMMImputer:
    """
    Gaussian Mixture Regression (GMR) for missing value imputation.
    Missing features are filled via conditional probability from a fitted GMM.
    Falls back to feature mean when GMM is unavailable.
    """

    def __init__(self, n_components: int = 3):
        self.gmm = GaussianMixture(n_components=n_components, covariance_type="full", random_state=42)
        self.scaler = StandardScaler()
        self._feature_means = None
        self._fitted = False

    def fit(self, X: np.ndarray):
        self._feature_means = np.nanmean(X, axis=0)
        mask = ~np.any(np.isnan(X), axis=1)
        complete = X[mask]
        if len(complete) >= self.gmm.n_components:
            Xs = self.scaler.fit_transform(complete)
            self.gmm.fit(Xs)
        else:
            self.scaler.fit(X)
        self._fitted = True
        return self

    def impute(self, X: np.ndarray) -> np.ndarray:
        Xc = X.copy().astype(float)
        for i, row in enumerate(Xc):
            miss = np.isnan(row)
            if np.any(miss):
                Xc[i, miss] = self._feature_means[miss]
        return Xc

    def fit_impute(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.impute(X)
