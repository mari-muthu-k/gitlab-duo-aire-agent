from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from config.logging import configure_logging
from config.settings import settings
from routers import agents, health, mcp
from utils.exception import ExceptionBase

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("aire.startup", extra={"model": settings.model_name})
    # Warm Redis connection at startup so first request isn't slow
    try:
        from db.cache import _get_redis
        _get_redis()
    except Exception:
        pass  # Redis optional — falls back to in-memory
    yield
    logger.info("aire.shutdown")


app = FastAPI(
    title="AIRE MCP Server",
    description=(
        "AI Repo Agent — Governance & Compliance checks for AI repositories.\n\n"
        "**MCP endpoints** (GitLab Duo Agent Platform):\n"
        "- `GET  /mcp/tools`       — tool manifest\n"
        "- `POST /mcp/tools/call`  — tool execution\n\n"
        "**REST endpoints** (legacy / direct use):\n"
        "- `POST /agents/aigovernor/evaluate`\n"
        "- `POST /agents/datatrust/evaluate`\n"
    ),
    version="1.0.0",
    root_path="/api/v1",
    lifespan=lifespan,
    openapi_url="/openapi.json",
)

app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(health.router,  prefix="/health")
app.include_router(agents.router,  prefix="/agents")
app.include_router(mcp.router,     prefix="/mcp")


# Exception handlers
@app.exception_handler(ExceptionBase)
async def aire_exception_handler(request: Request, exc: ExceptionBase):
    return JSONResponse(
        status_code=exc.status_code,
        content={"message": exc.message},
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.exception("unhandled_exception", extra={"path": str(request.url.path)})
    return JSONResponse(
        status_code=500,
        content={"message": "Internal server error."},
    )
