"""HTTP entry point for Cloud Run: the docs agent as an A2A service plus a health check (/health; Cloud Run reserves /healthz).

Run locally: PORT=8080 python -m support_agent.serve
"""
from __future__ import annotations

import os

import uvicorn
from starlette.responses import JSONResponse
from starlette.routing import Route

from .a2a_link import build_app

VERSION = os.getenv("APP_VERSION", "dev")


async def health(_request):
    return JSONResponse({"status": "ok", "version": VERSION})


def create_app():
    base_url = os.getenv("PUBLIC_BASE_URL", f"http://localhost:{os.getenv('PORT', '8080')}")
    app = build_app(base_url)
    app.router.routes.append(Route("/health", health))
    return app


if __name__ == "__main__":
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.getenv("PORT", "8080")))
