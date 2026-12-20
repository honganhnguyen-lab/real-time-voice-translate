"""WebSocket server: receives 16 kHz mono PCM16 from the extension, returns subtitles.

Protocol (ws://127.0.0.1:8765/ws):
  client -> {"type": "config", "source_lang": "auto|en|vi|ko|ja", "target_langs": ["en", "vi"]}
  client -> binary frames of little-endian int16 PCM, 16 kHz, mono
  client -> {"type": "flush"}            (finalize whatever is buffered)
  server -> {"type": "ready", "asr": ..., "mt": ...}
  server -> {"type": "partial", "id", "lang", "text"}          text still being spoken
  server -> {"type": "final", "id", "lang", "text", "start", "end"}
  server -> {"type": "translation", "id", "final", "text", "translations": {"en": ..., "vi": ...}}

File transcription (not live), used by the page at http://127.0.0.1:8765/:
  POST /api/jobs   multipart: file, source_lang, target_langs ("en,vi")  -> job
  GET  /api/jobs/{id}                                                     -> job with segments so far
"""
import asyncio
import json
import logging
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from asr import load_asr
from config import LANGUAGES, SAMPLE_RATE, settings
from files import FileJobs
from streaming import StreamSession, TranslationWorker
from translator import load_translator

log = logging.getLogger("voice-translate")
models = {}
# Whisper is not thread-safe and saturates the GPU anyway: one transcription at a time.
asr_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")


@asynccontextmanager
async def lifespan(_app):
    log.info("Loading Whisper (%s backend)...", settings.asr_backend)
    models["asr"] = load_asr(settings)
    log.info("Loaded %s", models["asr"].name)
    log.info("Loading translator %s...", settings.mt_model)
    models["mt"] = load_translator(settings)
    # Process the translator's instructions for every language pair now (about 1.4 s each with the
    # LLM), so the first subtitle of a video isn't delayed.
    for src in LANGUAGES:
        for tgt in ("en", "vi"):
            models["mt"].translate("Xin chào." if src == "vi" else "Hello.", src, tgt)
    models["files"] = FileJobs(models["asr"], models["mt"], settings, asr_executor)
    log.info("Loaded %s. Listening on ws://%s:%d/ws", models["mt"].name, settings.host, settings.port)
    log.info("Transcribe a file: http://%s:%d/", settings.host, settings.port)
    yield
    asr_executor.shutdown(wait=False)


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    return {"ok": True, "asr": models["asr"].name, "mt": models["mt"].name}


WEB_DIR = Path(__file__).parent / "web"


@app.get("/")
async def transcribe_page():
    return FileResponse(WEB_DIR / "transcribe.html")


@app.get("/icon.png")
async def icon():
    return FileResponse(Path(__file__).parent.parent / "extension" / "icons" / "icon128.png")


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...), source_lang: str = Form("auto"), target_langs: str = Form("en")):
    suffix = Path(file.filename or "").suffix[:10]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="vt-upload-") as tmp:
        await run_in_threadpool(shutil.copyfileobj, file.file, tmp)
    job = models["files"].start(tmp.name, file.filename or "upload", source_lang, target_langs.split(","))
    log.info("file job %s: %s (%s -> %s)", job.id, job.filename, job.source_lang, ",".join(job.target_langs))
    return {**job.to_dict(), "asr": models["asr"].name, "mt": models["mt"].name}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    job = models["files"].jobs.get(job_id)
    if not job:
        raise HTTPException(404, "This job doesn't exist anymore. The server may have restarted.")
    return job.to_dict()


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    loop = asyncio.get_running_loop()
    outbox: asyncio.Queue[dict] = asyncio.Queue()
    session: StreamSession | None = None
    finals_at: dict[int, float] = {}  # final id -> time it was sent, for the latency log
    # Timing diagnostics, logged every 10 s.
    stats = {"audio_start": None, "audio_samples": 0, "passes": []}

    def emit(event):  # called from the translation thread
        loop.call_soon_threadsafe(outbox.put_nowait, event)

    worker = TranslationWorker(models["mt"], settings, emit)
    busy = asyncio.Lock()

    async def run(flush=False):
        async with busy:
            started = time.perf_counter()
            events = await loop.run_in_executor(asr_executor, session.process, flush)
            took_ms = (time.perf_counter() - started) * 1000
        stats["passes"].append(took_ms)
        for event in events:
            if event["type"] == "final":
                finals_at[event["id"]] = time.perf_counter()
                log.info("final #%d [%s] whisper %.0f ms: %s", event["id"], event["lang"], took_ms, event["text"][:80])
            worker.submit(event)
            await outbox.put(event)

    async def ticker():
        while True:
            await asyncio.sleep(0.05)
            if session and session.ready() and not busy.locked():
                try:
                    await run()
                except Exception:
                    log.exception("processing failed")
                    await outbox.put({"type": "error", "message": "processing failed"})

    async def sender():
        while True:
            event = await outbox.get()
            if event["type"] == "translation" and event["final"] and event["id"] in finals_at:
                log.info("final #%d translated in %.0f ms", event["id"],
                         (time.perf_counter() - finals_at.pop(event["id"])) * 1000)
            event["server_ts"] = time.time() * 1000
            await ws.send_text(json.dumps(event, ensure_ascii=False))

    async def reporter():
        while True:
            await asyncio.sleep(10)
            if not session or stats["audio_start"] is None:
                continue
            wall = time.perf_counter() - stats["audio_start"]
            audio = stats["audio_samples"] / SAMPLE_RATE
            passes, stats["passes"] = stats["passes"], []
            log.info("stats: audio %.1fs received in %.1fs (%.1fs behind) | %d whisper passes, avg %.0f ms, max %.0f ms"
                     " | buffer %.1fs | language %s",
                     audio, wall, wall - audio, len(passes), sum(passes) / len(passes) if passes else 0,
                     max(passes, default=0), session.buffered_seconds, session.current_language)

    tasks = [asyncio.create_task(ticker()), asyncio.create_task(sender()), asyncio.create_task(reporter())]
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                if session:
                    if stats["audio_start"] is None:
                        stats["audio_start"] = time.perf_counter()
                    stats["audio_samples"] += len(msg["bytes"]) // 2
                    pcm = np.frombuffer(msg["bytes"], dtype="<i2").astype(np.float32) / 32768.0
                    session.add_audio(pcm)
                continue
            data = json.loads(msg.get("text") or "{}")
            if data.get("type") == "config":
                src, tgts = data.get("source_lang", "auto"), data.get("target_langs", ["en"])
                worker.configure(tgts)
                if session:
                    session.configure(src)
                else:
                    session = StreamSession(models["asr"], settings, src)
                await outbox.put({"type": "ready", "asr": models["asr"].name, "mt": models["mt"].name,
                                  "source_lang": session.source_lang, "target_langs": worker.target_langs})
            elif data.get("type") == "client_stats":
                log.info("stats: browser got %d subtitle events, server->page avg %s ms, max %s ms",
                         data.get("n", 0), data.get("relay_avg_ms"), data.get("relay_max_ms"))
            elif data.get("type") == "flush" and session:
                await run(flush=True)
    except WebSocketDisconnect:
        pass
    finally:
        worker.stop()
        for task in tasks:
            task.cancel()


if __name__ == "__main__":
    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_dir / "server.log")])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
