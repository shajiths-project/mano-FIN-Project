import logging
from typing import Dict, Any, List
from utils.framingham import FraminghamCalculator

logger = logging.getLogger(__name__)


class BPStatusAgent:
    """
    Agent 5 — Blood Pressure Status Agent

    • Classifies Blood Pressure using AHA/ACC 2017 thresholds
    • Calculates Framingham 10-year CVD risk score
    • Fuses: OIESGP prediction + TFT prediction → final risk level
    • Generates personalised clinical recommendations
    """

    framingham = FraminghamCalculator()

    FEAT_NAMES = ["systolic_bp", "diastolic_bp", "heart_rate", "bmi"]

    def classify_bp(self, sbp: float, dbp: float) -> str:
        if sbp >= 180 or dbp >= 120:  return "Hypertensive Crisis"
        elif sbp >= 140 or dbp >= 90: return "Stage 2 Hypertension"
        elif sbp >= 130 or dbp >= 80: return "Stage 1 Hypertension"
        elif sbp >= 120:              return "Elevated"
        else:                         return "Normal"

    def process(
        self,
        readings:   List[Dict],
        prediction: Dict[str, Any],
        temporal:   Dict[str, Any],
        extra:      Dict[str, Any],   # age, gender, smoking, cholesterol …
    ) -> Dict[str, Any]:

        # Use last reading for BP classification
        last  = readings[-1]
        sbp   = float(last.get("systolic_bp", 120))
        dbp   = float(last.get("diastolic_bp", 80))
        hr    = float(last.get("heart_rate", 75))
        bmi   = float(last.get("bmi", 25))

        bp_category = self.classify_bp(sbp, dbp)

        # Fuse predictions: average of OIESGP prob + TFT prob
        oiesgp_prob = prediction.get("hypertension_prob", 0.5)
        tft_prob    = temporal.get("tft_hypertension_prob", 0.5)
        fused_prob  = 0.6 * oiesgp_prob + 0.4 * tft_prob
        final_label = int(fused_prob >= 0.5)

        # Risk level
        if fused_prob >= 0.75 or bp_category in ("Hypertensive Crisis", "Stage 2 Hypertension"):
            risk_level = "High"
        elif fused_prob >= 0.40 or bp_category in ("Stage 1 Hypertension", "Elevated"):
            risk_level = "Medium"
        else:
            risk_level = "Low"

        # Framingham score (uses extra demographic data if provided)
        frs_data = {
            "systolic_bp":     sbp,
            "age":             extra.get("age", 45),
            "gender":          extra.get("gender", "male"),
            "cholesterol":     extra.get("cholesterol", 200),
            "smoking_status":  extra.get("smoking_status", "never"),
            "diabetes":        extra.get("diabetes", False),
            "family_history":  extra.get("family_history", False),
        }
        frs = self.framingham.calculate(frs_data)

        recs = self._recommendations(
            bp_category, risk_level, fused_prob, sbp, dbp, hr, bmi, extra
        )

        result = {
            "bp_category":       bp_category,
            "hypertension":      final_label,
            "hypertension_prob": round(fused_prob, 4),
            "risk_level":        risk_level,
            "framingham_score":  round(frs, 1),
            "recommendations":   recs,
            "bp_metrics": {
                "systolic_bp":  sbp,
                "diastolic_bp": dbp,
                "heart_rate":   hr,
                "bmi":          bmi,
                "map":          round((sbp + 2*dbp) / 3, 1),
                "pulse_pressure": round(sbp - dbp, 1),
            },
        }
        logger.info(f"[BPStatusAgent] cat={bp_category} risk={risk_level} HTN={final_label} FRS={frs:.1f}%")
        return result

    def _recommendations(self, category, risk, prob, sbp, dbp, hr, bmi, extra) -> List[str]:
        recs = []
        if category == "Hypertensive Crisis":
            recs.append("🚨 URGENT: Seek emergency medical care immediately")
        elif category == "Stage 2 Hypertension":
            recs.append("💊 Consult a physician — antihypertensive medication very likely needed")
            recs.append("📊 Monitor blood pressure at least twice daily")
        elif category == "Stage 1 Hypertension":
            recs.append("🩺 Schedule a doctor visit within 1 month")
            recs.append("🥗 Adopt DASH diet — reduce sodium to <2,300 mg/day")
        elif category == "Elevated":
            recs.append("⚠️ Lifestyle changes strongly recommended")
            recs.append("🔁 Recheck BP regularly every 1–2 weeks")
        else:
            recs.append("✅ Blood pressure readings are in the normal range — keep it up!")

        if hr > 100:
            recs.append("💓 Elevated resting heart rate — consider aerobic exercise training")
        elif hr < 55:
            recs.append("💓 Low resting heart rate — monitor for symptoms of bradycardia")
        if bmi >= 30:
            recs.append("🏃 5–10% weight reduction can lower SBP by 5–10 mmHg")
        elif bmi >= 25:
            recs.append("🏋️ Reducing BMI below 25 decreases cardiovascular risk significantly")
        if str(extra.get("smoking_status", "never")).lower() == "current":
            recs.append("🚭 Quit smoking — largest modifiable cardiovascular risk factor")
        if prob >= 0.6:
            recs.append("🧬 High hypertension probability — regular monitoring strongly advised")
        recs.append("💧 Reduce salt intake and increase potassium-rich foods")
        recs.append("🛌 Aim for 7–9 hours of sleep per night to support BP regulation")
        return recs[:8]
