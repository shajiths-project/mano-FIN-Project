import logging
from typing import Dict, Any, List
import numpy as np

logger = logging.getLogger(__name__)

FEATURE_COLS = ["systolic_bp", "diastolic_bp", "heart_rate", "bmi"]
VALID_RANGES = {
    "systolic_bp":  (60,  250, "Systolic BP"),
    "diastolic_bp": (40,  150, "Diastolic BP"),
    "heart_rate":   (30,  200, "Heart Rate"),
    "bmi":          (10,  60,  "BMI"),
}


class UserAgent:
    """
    Agent 1 — User Agent

    Validates each time-step reading in the patient's sequence.
    Checks:
      • Clinical range for each feature
      • Systolic > Diastolic per reading
      • Generates warnings for borderline values
      • Enriches each reading with MAP and pulse pressure
    """

    def process(self, readings: List[Dict[str, Any]],
                extra: Dict[str, Any]) -> Dict[str, Any]:

        if not readings:
            return {"valid": False, "errors": ["No readings provided."],
                    "warnings": [], "data": [], "extra": extra}

        errors, warnings_ = [], []

        for i, r in enumerate(readings):
            step = i + 1
            for field, (lo, hi, label) in VALID_RANGES.items():
                val = r.get(field)
                if val is None:
                    continue
                if not (lo <= float(val) <= hi):
                    errors.append(f"Reading {step} — {label} ({val}) outside range [{lo}, {hi}]")

            sbp = r.get("systolic_bp", 0)
            dbp = r.get("diastolic_bp", 0)
            if sbp and dbp and sbp <= dbp:
                errors.append(f"Reading {step} — Systolic ({sbp}) must be > Diastolic ({dbp})")

            # Warnings on last reading (most recent)
            if i == len(readings) - 1:
                if sbp >= 180 or dbp >= 120:
                    warnings_.append("🚨 Crisis BP range in latest reading")
                elif sbp >= 140 or dbp >= 90:
                    warnings_.append("Stage 2 Hypertension range detected")
                elif sbp >= 130 or dbp >= 80:
                    warnings_.append("Stage 1 Hypertension range detected")
                elif sbp >= 120:
                    warnings_.append("Elevated blood pressure range")
                hr = r.get("heart_rate", 75)
                if hr > 100: warnings_.append("Elevated heart rate (tachycardia)")
                elif hr < 60: warnings_.append("Low heart rate (bradycardia)")
                bmi = r.get("bmi", 25)
                if bmi >= 30:   warnings_.append("Obesity — significant risk factor")
                elif bmi >= 25: warnings_.append("Overweight")

        # Enrich readings
        enriched = []
        for r in readings:
            e = dict(r)
            sbp = r.get("systolic_bp", 120)
            dbp = r.get("diastolic_bp", 80)
            if sbp and dbp:
                e["map"]           = round((sbp + 2*dbp) / 3, 2)
                e["pulse_pressure"] = round(sbp - dbp, 2)
            enriched.append(e)

        logger.info(f"[UserAgent] {len(readings)} readings, valid={len(errors)==0}, warnings={len(warnings_)}")
        return {
            "valid":    len(errors) == 0,
            "errors":   errors,
            "warnings": warnings_,
            "data":     enriched,
            "extra":    extra,
        }
