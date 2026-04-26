import uuid
from fastapi import APIRouter, HTTPException
from database.models import PatientInput, PredictionResponse, PredictionResult
from pipeline import pipeline
import logging

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/predict", response_model=PredictionResponse, summary="Predict hypertension risk")
async def predict(patient: PatientInput):
    """
    Run the full 5-agent pipeline on patient data and return:
    - Predicted BP values
    - Risk level (Low / Medium / High)
    - BP category (Normal → Hypertensive Crisis)
    - Framingham 10-year risk score
    - Personalised recommendations
    """
    patient_id = str(uuid.uuid4())
    data = patient.model_dump()

    try:
        result = pipeline.predict(data)
    except Exception as e:
        logger.error(f"Pipeline error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    if not result["success"]:
        raise HTTPException(status_code=422, detail=result.get("errors", ["Validation failed"]))

    from database.models import RiskLevel, BPCategory
    prediction = PredictionResult(
        patient_id=patient_id,
        predicted_systolic_bp=result["predicted_systolic_bp"],
        predicted_diastolic_bp=result["predicted_diastolic_bp"],
        risk_level=RiskLevel(result["risk_level"]),
        bp_category=BPCategory(result["bp_category"]),
        framingham_score=result["framingham_score"],
        confidence=result["confidence"],
        recommendations=result["recommendations"],
        pipeline_log=result["pipeline_log"],
    )

    return PredictionResponse(success=True, patient_id=patient_id, result=prediction)


@router.get("/pipeline-status", summary="Check pipeline readiness")
async def pipeline_status():
    return {
        "ready": pipeline._ready,
        "message": "Pipeline trained and ready" if pipeline._ready else "Pipeline initialising…"
    }
