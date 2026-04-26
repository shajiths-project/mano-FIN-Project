"""
Synthetic patient data generator for training the ML pipeline.
Generates clinically realistic hypertension data with proper correlations.
"""
import numpy as np
import pandas as pd


def generate_training_data(n_samples: int = 2000, random_state: int = 42) -> tuple:
    """
    Generate synthetic patient data with realistic BP correlations.
    Returns: (X, y_sbp, y_dbp, y_labels)
    """
    rng = np.random.RandomState(random_state)

    age          = rng.randint(18, 85, n_samples).astype(float)
    bmi          = rng.normal(27, 6, n_samples).clip(14, 55)
    smoking      = rng.choice([0, 1, 2], n_samples, p=[0.55, 0.20, 0.25])   # never/former/current
    cholesterol  = rng.normal(200, 45, n_samples).clip(100, 400)
    heart_rate   = rng.normal(75, 12, n_samples).clip(40, 180)
    glucose      = rng.normal(100, 25, n_samples).clip(55, 400)
    activity     = rng.choice(range(8), n_samples).astype(float)
    family_h     = rng.choice([0, 1], n_samples, p=[0.7, 0.3]).astype(float)
    gender       = rng.choice([0, 1], n_samples, p=[0.5, 0.5])              # 0=F, 1=M

    # Clinically-motivated BP formula
    sbp_base = (
        100
        + 0.45 * age
        + 0.8  * bmi
        + 3.5  * smoking
        + 0.04 * cholesterol
        + 0.05 * glucose
        - 1.5  * activity
        + 5.0  * family_h
        + rng.normal(0, 8, n_samples)
    )
    dbp_base = (
        60
        + 0.2  * age
        + 0.45 * bmi
        + 2.0  * smoking
        + 0.02 * cholesterol
        - 1.0  * activity
        + 3.0  * family_h
        + rng.normal(0, 5, n_samples)
    )

    sbp = np.clip(sbp_base, 80, 220)
    dbp = np.clip(dbp_base, 50, 130)
    # ensure sbp > dbp
    dbp = np.minimum(dbp, sbp - 10)

    # Feature matrix (order matches FEATURE_COLS in data_processing_agent)
    X = np.column_stack([sbp, dbp, heart_rate, bmi, age, smoking, cholesterol, glucose])
    y = np.column_stack([sbp, dbp])

    return X, y
