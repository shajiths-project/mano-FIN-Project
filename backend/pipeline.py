"""
Pipeline — Orchestrates all 5 agents end-to-end.
On first startup, trains all models on synthetic data.
"""
import logging
import numpy as np
from typing import Dict, Any

from agents.user_agent import UserAgent
from agents.data_processing_agent import DataProcessingAgent
from agents.temporal_agent import TemporalAgent
from agents.prediction_agent import PredictionAgent
from agents.bp_status_agent import BPStatusAgent
from utils.synthetic_data import generate_training_data

logger = logging.getLogger(__name__)


class HypertensionPipeline:
    """End-to-end orchestrator for the 5-agent hypertension prediction pipeline."""

    def __init__(self):
        self.user_agent       = UserAgent()
        self.data_agent       = DataProcessingAgent()
        self.temporal_agent   = TemporalAgent(hidden=64)
        self.prediction_agent = PredictionAgent()
        self.bp_status_agent  = BPStatusAgent()
        self._ready = False

    # ------------------------------------------------------------------
    def initialise(self, n_train: int = 1000, run_bo: bool = False):
        """Train all models on synthetic data. Called once at startup."""
        logger.info("🚀 Training pipeline on synthetic data…")
        X, y_regr = generate_training_data(n_samples=n_train)
        y = ((y_regr[:, 0] >= 130) | (y_regr[:, 1] >= 80)).astype(int)

        # Agent 2 — fit preprocessing
        self.data_agent.fit(X)
        X_norm = np.array([
            self.data_agent.process(
                dict(zip(
                    ["systolic_bp","diastolic_bp","heart_rate","bmi","age",
                     "smoking_score","cholesterol","glucose"], row
                ))
            )["normalized_features"]
            for row in X
        ])

        # Agent 3 — train TFT
        self.temporal_agent.train(X_norm, y, epochs=20)

        # Agent 4 — train OIESGP (with BO if requested)
        if run_bo:
            self.prediction_agent.optimise_and_train(X_norm, y, init_points=3, n_iter=5)
        else:
            self.prediction_agent.train(X_norm[:, np.newaxis, :], y)

        self._ready = True
        logger.info("✅ Pipeline ready")

    # ------------------------------------------------------------------
    def predict(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        if not self._ready:
            self.initialise()

        log = {}

        # ── Agent 1: User Agent ──────────────────────────────────────
        ua_result = self.user_agent.process(readings=[patient_data], extra=patient_data)
        log["user_agent"] = {
            "valid":    ua_result["valid"],
            "warnings": ua_result["warnings"],
            "errors":   ua_result["errors"],
        }
        if not ua_result["valid"]:
            return {"success": False, "errors": ua_result["errors"], "pipeline_log": log}

        enriched = ua_result["data"][0] if ua_result["data"] else patient_data # Extract the enriched reading

        # ── Agent 2: Data Processing ─────────────────────────────────
        dp_result = self.data_agent.process(enriched)
        log["data_processing_agent"] = {
            "is_outlier":      dp_result["is_outlier"],
            "outlier_warning": dp_result["outlier_warning"],
        }
        norm_features = np.array(dp_result["normalized_features"])

        # ── Agent 3: Temporal Representation ─────────────────────────
        ta_result = self.temporal_agent.process(norm_features)
        log["temporal_agent"] = ta_result

        # ── Agent 4: Prediction ───────────────────────────────────────
        pred_result = self.prediction_agent.predict(norm_features[np.newaxis, np.newaxis, :])
        log["prediction_agent"] = pred_result

        # ── Agent 5: BP Status ────────────────────────────────────────
        # BPStatusAgent process(readings, prediction, temporal, extra)
        status_result = self.bp_status_agent.process(
            readings=[enriched],       # list of 1 raw dict
            prediction=pred_result,    # output from prediction agent
            temporal=ta_result,        # output from temporal agent
            extra=enriched             # using enriched as extra
        )
        log["bp_status_agent"] = status_result

        return {
            "success":                  True,
            "predicted_systolic_bp":    enriched.get("systolic_bp"), # Mocking it with input since we don't predict BP values directly
            "predicted_diastolic_bp":   enriched.get("diastolic_bp"),
            "confidence":               pred_result.get("confidence", 0),
            "bp_category":              status_result["bp_category"],
            "risk_level":               status_result["risk_level"],
            "framingham_score":         status_result["framingham_score"],
            "recommendations":          status_result["recommendations"],
            "pipeline_log":             log,
        }


# Singleton
pipeline = HypertensionPipeline()
