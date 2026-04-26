import numpy as np
import logging
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.impute import SimpleImputer
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

# We assume X has 8 features: systolic_bp, diastolic_bp, heart_rate, bmi, age, smoking_score, cholesterol, glucose
# For Temporal Agent, we might only need the sequences of the first 4, but let's normalise all 8.
FEATURE_COLS = ["systolic_bp", "diastolic_bp", "heart_rate", "bmi", "age", "smoking_score", "cholesterol", "glucose"]

class DataProcessingAgent:
    """
    Agent 2 — Data Processing

    • Imputes missing values via SimpleImputer
    • Standardizes features
    • Outlier detection via GMM
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.gmm = GaussianMixture(n_components=3, random_state=42)
        self.imputer = SimpleImputer(strategy='mean')
        self._fitted = False
        self._threshold = None

    def fit(self, X: np.ndarray):
        """ X: (n_samples, n_features) """
        X_imp = self.imputer.fit_transform(X)
        self.scaler.fit(X_imp)
        X_norm = self.scaler.transform(X_imp)
        self.gmm.fit(X_norm)
        lp = self.gmm.score_samples(X_norm)
        self._threshold = np.percentile(lp, 5)
        self._fitted = True
        logger.info("[DataProcessingAgent] fit complete")

    def process(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Takes raw patient data dict, returns normalised array format and outlier flags.
        """
        # Extract features in order
        vals = []
        for f in FEATURE_COLS:
            val = patient_data.get(f)
            vals.append(np.nan if val is None else float(val))
            
        arr = np.array([vals], dtype=np.float32)
        
        if self._fitted:
            arr_imp = self.imputer.transform(arr)
            arr_norm = self.scaler.transform(arr_imp)
            lp = self.gmm.score_samples(arr_norm)
            is_outlier = bool(np.any(lp < self._threshold))
        else:
            arr_norm = arr
            is_outlier = False

        result = {
            "normalized_features": arr_norm[0].tolist(),  # 1D array of 8 features
            "is_outlier": is_outlier,
            "outlier_warning": "⚠️ Unusual reading pattern detected." if is_outlier else None,
        }
        return result
