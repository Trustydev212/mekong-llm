"""Public web chat for a mekong checkpoint: FastAPI app, CPU inference, server-sent events.

Protections for an open link: per-IP rate limit, input size caps, a small generation queue,
security headers. Conversations are logged (the page tells users so); IPs are never stored.

Usage:
    python -m mekong.serve.chat_server --checkpoint runs/sft/long-v1/checkpoint.pt --port 8300
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mekong.serve.streaming_inference import Engine, Settings

STATIC = Path(__file__).parent / "static"
MODES = {
    "exact": Settings(temperature=0.0),
    "creative": Settings(temperature=0.7, top_k=40),
}
RATE_N, RATE_WINDOW = 15, 300  # requests per IP per window (seconds)
ASSETS = ("app.css", "app.js", "mascot.js")


def versioned_index() -> str:
    """index.html with a content hash on each asset URL, so a redeploy is never hidden by
    browser or CDN caches holding the previous CSS/JS."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    for name in ASSETS:
        digest = hashlib.sha256((STATIC / name).read_bytes()).hexdigest()[:10]
        html = html.replace(f'/static/{name}"', f'/static/{name}?v={digest}"')
    return html


class ChatIn(BaseModel):
    passage: str = Field("", max_length=4000)
    question: str = Field(..., min_length=1, max_length=500)
    mode: str = "exact"


class FeedbackIn(BaseModel):
    id: str = Field(..., max_length=40)
    rating: str = Field(..., pattern="^(up|down|wrong)$")
    note: str = Field("", max_length=500)


def create_app(engine: Engine, log_dir: Path | None, workers: int = 2) -> FastAPI:
    """``log_dir=None`` disables local logs (e.g. when a fronting proxy stores them)."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    slots = threading.BoundedSemaphore(workers)
    hits: dict[str, deque] = defaultdict(deque)
    log_lock = threading.Lock()
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
    index_html = versioned_index()

    def log(row: dict) -> None:
        if log_dir is None:
            return
        path = log_dir / f"{datetime.now():%Y-%m-%d}.jsonl"
        with log_lock, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def allow(ip: str) -> bool:
        now, q = time.time(), hits[ip]
        while q and now - q[0] > RATE_WINDOW:
            q.popleft()
        if len(q) >= RATE_N:
            return False
        q.append(now)
        return True

    @app.middleware("http")
    async def headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' https://fonts.googleapis.com; "
            "font-src https://fonts.gstatic.com; img-src 'self' data:; frame-ancestors 'none'"
        )
        if request.url.path.startswith("/static/") and "v" in request.query_params:
            resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return resp

    @app.get("/")
    def index() -> HTMLResponse:
        return HTMLResponse(index_html, headers={"Cache-Control": "no-cache"})

    @app.get("/api/info")
    def info() -> dict:
        return {"model": engine.name, "params": "91M", "max_passage": 4000, "max_question": 500}

    @app.post("/api/chat")
    def chat(body: ChatIn, request: Request) -> StreamingResponse:
        ip = (
            request.headers.get("x-client-ip")
            or request.headers.get("cf-connecting-ip")
            or (request.client.host if request.client else "?")
        )
        if not allow(ip):
            raise HTTPException(429, "Bạn hỏi hơi nhanh, đợi vài phút rồi thử lại nhé.")
        settings = MODES.get(body.mode, MODES["exact"])
        if not slots.acquire(timeout=20):
            raise HTTPException(503, "Máy chủ đang bận, thử lại sau ít giây.")
        try:
            ids, cut = engine.fit_prompt(body.passage, body.question, settings.max_new)
        except Exception:
            slots.release()
            raise
        msg_id, start = uuid.uuid4().hex[:12], time.time()

        def events():
            parts: list[str] = []
            try:
                yield _sse("meta", {"id": msg_id, "cut": cut})
                for piece in engine.stream(ids, settings, seed=int(start)):
                    parts.append(piece)
                    yield _sse("delta", {"t": piece})
                ms = int((time.time() - start) * 1000)
                yield _sse("done", {"ms": ms, "answer": "".join(parts)})
                log(
                    {
                        "type": "chat",
                        "id": msg_id,
                        "ts": datetime.now().isoformat(timespec="seconds"),
                        "model": engine.name,
                        "mode": body.mode,
                        "passage": body.passage,
                        "question": body.question,
                        "answer": "".join(parts),
                        "cut": cut,
                        "ms": ms,
                    }
                )
            finally:
                slots.release()

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/feedback")
    def feedback(body: FeedbackIn) -> JSONResponse:
        log(
            {
                "type": "feedback",
                "id": body.id,
                "rating": body.rating,
                "note": body.note,
                "ts": datetime.now().isoformat(timespec="seconds"),
            }
        )
        return JSONResponse({"ok": True})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, default=Path("tokenizer/mekong-bpe-8k.json"))
    ap.add_argument("--log-dir", type=Path, default=Path("runs/chat-logs"))
    ap.add_argument("--no-log", action="store_true", help="do not write local chat logs")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container")
    ap.add_argument("--port", type=int, default=8300)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    engine = Engine(args.checkpoint, args.tokenizer, args.threads)
    app = create_app(engine, None if args.no_log else args.log_dir, args.workers)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
