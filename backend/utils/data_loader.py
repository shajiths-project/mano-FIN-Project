"""
Data loader for the hypertension temporal dataset.

Dataset format:
  patient_id | time_step | systolic_bp | diastolic_bp | heart_rate | bmi | hypertension

Each patient has multiple time_steps (typically 0–9).
We group by patient_id and build proper temporal sequences for ESN/TFT.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List
import warnings
warnings.filterwarnings("ignore")

FEATURES = ["systolic_bp", "diastolic_bp", "heart_rate", "bmi"]
TARGET   = "hypertension"
SEQ_LEN  = 10       # default sequence length per patient


def load_dataset(filepath: str) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Load patient time-series dataset from CSV.

    Returns:
        X      : (n_patients, seq_len, n_features)  float32
        y      : (n_patients,)                       int   {0, 1}
        df     : original DataFrame (for reference)
    """
    df = pd.read_csv(filepath)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Ensure required columns exist
    required = ["patient_id", "time_step"] + FEATURES + [TARGET]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")

    df = df.sort_values(["patient_id", "time_step"]).reset_index(drop=True)

    X_list, y_list = [], []
    for _, group in df.groupby("patient_id", sort=True):
        seq   = group[FEATURES].values.astype(np.float32)     # (T, 4)
        label = int(group[TARGET].mode()[0])                   # majority vote

        # Pad or truncate to SEQ_LEN
        T = len(seq)
        if T >= SEQ_LEN:
            seq = seq[:SEQ_LEN]
        else:
            pad  = np.tile(seq[-1], (SEQ_LEN - T, 1))          # repeat last row
            seq  = np.vstack([seq, pad])

        X_list.append(seq)
        y_list.append(label)

    X = np.array(X_list, dtype=np.float32)   # (n, SEQ_LEN, 4)
    y = np.array(y_list, dtype=np.int32)      # (n,)
    return X, y, df


def get_flat_features(X: np.ndarray) -> np.ndarray:
    """Flatten sequences (n, T, F) → (n, T*F) for simple ML models."""
    return X.reshape(len(X), -1)


def get_last_step_features(X: np.ndarray) -> np.ndarray:
    """Return only the final time step: (n, T, F) → (n, F)."""
    return X[:, -1, :]


def get_feature_stats(X: np.ndarray) -> dict:
    """Compute mean and std for each feature across all patients/steps."""
    flat = X.reshape(-1, X.shape[-1])
    return {
        "mean": flat.mean(axis=0).tolist(),
        "std":  flat.std(axis=0).tolist(),
        "cols": FEATURES,
    }


def normalize_dataset(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score normalise across all time steps and patients."""
    flat  = X.reshape(-1, X.shape[-1])
    mean  = flat.mean(axis=0)
    std   = flat.std(axis=0) + 1e-8
    X_norm = (X - mean) / std
    return X_norm.astype(np.float32), mean, std


def readings_to_sequence(readings: List[dict], mean: np.ndarray,
                          std: np.ndarray) -> np.ndarray:
    """
    Convert a list of patient readings (dicts with FEATURES keys) to a
    normalised (1, SEQ_LEN, n_features) array for inference.
    """
    arr = np.array([[r[f] for f in FEATURES] for r in readings], dtype=np.float32)
    T   = len(arr)
    if T >= SEQ_LEN:
        arr = arr[:SEQ_LEN]
    else:
        pad = np.tile(arr[-1], (SEQ_LEN - T, 1))
        arr = np.vstack([arr, pad])
    arr_norm = (arr - mean) / std
    return arr_norm[np.newaxis, :, :]    # (1, SEQ_LEN, 4)
