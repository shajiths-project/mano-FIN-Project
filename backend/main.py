import logging
import sys
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from config import settings
from database.connection import connect_to_mongo, close_mongo_connection
from routers.prediction import router as prediction_router
from routers.patients import router as patients_router
from routers.reports import router as reports_router
from pipeline import pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ──────────────────────────────────────────────────────
    await connect_to_mongo(settings.MONGODB_URL, settings.DATABASE_NAME)
    logger.info("🧠 Initialising ML pipeline (training on synthetic data)…")
    pipeline.initialise(n_train=1000, run_bo=False)   # set run_bo=True to enable Bayesian Opt
    logger.info("✅ System ready")
    yield
    # ── Shutdown ─────────────────────────────────────────────────────
    await close_mongo_connection()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Agentic AI Framework for Personalized Hypertension Risk Assessment "
        "using ESN, OIESGP, TFT, GMR/GMM, and Bayesian Optimization."
    ),
    lifespan=lifespan,
)

# ── CORS ─────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────
app.include_router(prediction_router, prefix="/api/v1/prediction", tags=["Prediction"])
app.include_router(patients_router,   prefix="/api/v1/patients",   tags=["Patients"])
app.include_router(reports_router,    prefix="/api/v1/reports",    tags=["Reports"])


@app.get("/", tags=["System"])
async def root():
    return {
        "system":  settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status":  "running",
        "docs":    "/docs",
        "agents":  ["UserAgent", "DataProcessingAgent", "TemporalAgent", "PredictionAgent", "BPStatusAgent"],
    }


@app.get("/health", tags=["System"])
async def health():
    return {"status": "healthy", "pipeline_ready": pipeline._ready}


if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG)
