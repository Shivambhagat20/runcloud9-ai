"""runcloud9-ai FastAPI application."""

from __future__ import annotations

import logging

from fastapi import FastAPI

from app.routes.chat import router as chat_router
from app.routes.postmortem import router as postmortem_router
from app.routes.reel import router as reel_router


def _configure_app_logging() -> None:
    """Print INFO logs from the app package, such as token counts per model call.

    Uvicorn configures only its own loggers, so app logs below WARNING are lost without this.
    """
    app_logger = logging.getLogger("app")
    if app_logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s: %(message)s"))
    app_logger.addHandler(handler)
    app_logger.setLevel(logging.INFO)


_configure_app_logging()

app = FastAPI(title="runcloud9-ai", version="0.1.0")
app.include_router(postmortem_router)
app.include_router(reel_router)
app.include_router(chat_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
