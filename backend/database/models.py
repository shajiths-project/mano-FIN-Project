from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
from enum import Enum
import uuid


class SmokingStatus(str, Enum):
    NEVER = "never"
    FORMER = "former"
    CURRENT = "current"


class RiskLevel(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class BPCategory(str, Enum):
    NORMAL = "Normal"
    ELEVATED = "Elevated"
    STAGE1 = "Stage 1 Hypertension"
    STAGE2 = "Stage 2 Hypertension"
    CRISIS = "Hypertensive Crisis"


class PatientInput(BaseModel):
    # Required
    systolic_bp: float = Field(..., ge=60, le=250, description="Systolic BP (mmHg)")
    diastolic_bp: float = Field(..., ge=40, le=150, description="Diastolic BP (mmHg)")
    heart_rate: float = Field(..., ge=30, le=200, description="Heart Rate (bpm)")
    bmi: float = Field(..., ge=10.0, le=60.0, description="BMI (kg/m²)")
    age: int = Field(..., ge=18, le=100, description="Age (years)")
    smoking_status: SmokingStatus = Field(..., description="Smoking status")
    gender: str = Field(..., description="male or female")
    # Optional
    cholesterol: Optional[float] = Field(None, ge=100, le=400)
    physical_activity: Optional[float] = Field(None, ge=0, le=7)
    family_history: Optional[bool] = Field(None)
    diabetes: Optional[bool] = Field(None)
    glucose: Optional[float] = Field(None, ge=50, le=400)

    class Config:
        json_schema_extra = {
            "example": {
                "systolic_bp": 145,
                "diastolic_bp": 92,
                "heart_rate": 80,
                "bmi": 30.5,
                "age": 55,
                "smoking_status": "current",
                "gender": "male",
                "cholesterol": 240,
                "physical_activity": 1,
                "family_history": True,
                "diabetes": False,
                "glucose": 110,
            }
        }


class PredictionResult(BaseModel):
    patient_id: str
    predicted_systolic_bp: float
    predicted_diastolic_bp: float
    risk_level: RiskLevel
    bp_category: BPCategory
    framingham_score: float
    confidence: float
    recommendations: List[str]
    pipeline_log: dict
    created_at: datetime = Field(default_factory=datetime.utcnow)


class PredictionResponse(BaseModel):
    success: bool
    patient_id: str
    result: PredictionResult
