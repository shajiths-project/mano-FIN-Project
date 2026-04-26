from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    APP_NAME: str = "Hypertension AI Prediction System"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Database
    MONGODB_URL: str = "mongodb://localhost:27017"
    DATABASE_NAME: str = "hypertension_ai"

    # Security
    SECRET_KEY: str = "hypertension-ai-secret-key-2024"

    # ESN Parameters (tuned by Bayesian Optimization)
    ESN_RESERVOIR_SIZE: int = 200
    ESN_SPECTRAL_RADIUS: float = 0.95
    ESN_INPUT_SCALING: float = 0.1
    ESN_SPARSITY: float = 0.1
    ESN_RIDGE_ALPHA: float = 1e-4

    # Bayesian Optimization
    BO_INIT_POINTS: int = 5
    BO_N_ITER: int = 10

    class Config:
        env_file = ".env"

settings = Settings()
