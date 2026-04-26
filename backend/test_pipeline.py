import sys
import logging

logging.basicConfig(level=logging.INFO)

from pipeline import pipeline

data = {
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
    "glucose": 110
}

try:
    print("Running pipeline...")
    res = pipeline.predict(data)
    print("Success:")
    print(res)
except Exception as e:
    print("Error:")
    logger = logging.getLogger("test")
    logger.exception(e)
