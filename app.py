"""FastAPI application entrypoint for VoxDesk.

Run locally on Windows PowerShell:
    uvicorn app:app --reload --port 8000
or:
    python app.py
"""
import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router as calls_router
from config import settings
from services.database import init_db

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("voxdesk")


@asynccontextmanager
async def lifespan(app: FastAPI):
    db_path = init_db()
    logger.info("VoxDesk started | DB=%s", db_path)
    logger.info(
        "Providers | STT=%s | LLM=%s",
        settings.resolve_stt_provider(),
        settings.resolve_llm_provider(),
    )
    yield
    logger.info("VoxDesk shutting down cleanly.")


app = FastAPI(
    title="VoxDesk — AI Receptionist & Call Management Agent",
    description=(
        "Rooman AI Challenge (Reception Voice Agent). Accepts caller audio, transcribes "
        "speech (English, Hindi, Kannada), detects intent, extracts caller details, "
        "flags emergencies for human handoff, and stores structured records in SQLite."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

app.include_router(calls_router)


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=False,
    )
