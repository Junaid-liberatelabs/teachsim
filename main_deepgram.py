"""
Low-latency STT backend — Deepgram Nova-3 (WebSocket streaming).

Apples-to-apples analog of main.py (ElevenLabs). Same topology, so the same
index.html and llm_service.py are reused unchanged:

    browser mic --16kHz PCM16 binary--> FastAPI /ws --raw PCM16--> Deepgram realtime WS
                 <----- partial / committed transcript JSON (normalized) --------

Deepgram speaks a different message shape than ElevenLabs, so dg_to_browser()
normalizes its Results/UtteranceEnd events into the SAME partial_transcript /
committed_transcript messages the browser already handles. Committed sentences
fan out to the 4 students, exactly like main.py.

Run alongside the ElevenLabs one for comparison:
    uv run uvicorn main:app          --port 8000     # ElevenLabs
    uv run uvicorn main_deepgram:app --port 8001     # Deepgram   -> http://localhost:8001

The UI (index.html) is transport-agnostic; only the H1 label still says ElevenLabs.
"""

import asyncio
import json
import os
import ssl
from pathlib import Path
from urllib.parse import urlencode

import certifi
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from websockets.asyncio.client import connect as ws_connect

from llm_service import student_replies

load_dotenv()

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
# "en-US" = Nova-3 Monolingual ($0.29/hr). Set DG_LANGUAGE=multi in .env to test
# Nova-3 Multilingual / code-switching ($0.35/hr) without touching code.
DG_LANGUAGE = os.getenv("DG_LANGUAGE", "en-US")
INDEX_HTML = Path(__file__).parent / "index.html"

# Same certifi CA bundle rationale as main.py — macOS Python builds often lack system
# CA certs, which otherwise fails wss:// with CERTIFICATE_VERIFY_FAILED.
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())

# Nova-3, 16kHz PCM16 mono — matches exactly what the browser already sends.
#   interim_results -> live partials (like ElevenLabs partial_transcript)
#   endpointing/utterance_end 1000ms -> commit a sentence on ~1s silence,
#     mirroring main.py's vad_silence_threshold_secs=1.0 for a fair comparison.
#     (Drop these to ~300 for lower commit latency — Deepgram's real advantage.)
DG_PARAMS = {
    "model": "nova-3",
    "language": "en",
    "encoding": "linear16",
    "sample_rate": "16000",
    "channels": "1",
    "interim_results": "true",
    "smart_format": "true",
    "endpointing": "300",
    "utterance_end_ms": "1000",
    "vad_events": "true",
}
DG_URL = "wss://api.deepgram.com/v1/listen?" + urlencode(DG_PARAMS)

app = FastAPI()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.websocket("/ws")
async def stt_proxy(browser: WebSocket):
    """Proxy one browser mic session to one Deepgram realtime session."""
    await browser.accept()

    if not DEEPGRAM_API_KEY:
        await browser.send_text(json.dumps(
            {"message_type": "error", "error": "DEEPGRAM_API_KEY not set in .env"}
        ))
        await browser.close()
        return

    try:
        dg = await ws_connect(
            DG_URL,
            additional_headers={"Authorization": f"Token {DEEPGRAM_API_KEY}"},
            ssl=SSL_CONTEXT,
            max_size=None,
        )
    except Exception as exc:  # connection/auth failure -> tell the UI, don't hang
        await browser.send_text(json.dumps(
            {"message_type": "error", "error": f"Deepgram connect failed: {exc}"}
        ))
        await browser.close()
        return

    # Deepgram may split one utterance into several is_final segments; we buffer them
    # and only "commit" the whole sentence when speech ends (speech_final/UtteranceEnd).
    committed_buf: list[str] = []

    async def browser_to_dg():
        """Forward mic PCM straight through (Deepgram takes raw bytes — no base64)."""
        try:
            while True:
                msg = await browser.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                data = msg.get("bytes")
                if data is not None:
                    await dg.send(data)
                    continue
                text = msg.get("text")
                if text is not None:
                    ctrl = json.loads(text)
                    if ctrl.get("type") in ("commit", "stop"):
                        # Force Deepgram to flush a final result immediately.
                        await dg.send(json.dumps({"type": "Finalize"}))
        except WebSocketDisconnect:
            pass
        finally:
            try:
                await dg.send(json.dumps({"type": "CloseStream"}))
            except Exception:
                pass

    async def commit(sentence: str):
        """Send a committed transcript, then fan it out to the students."""
        await browser.send_text(json.dumps(
            {"message_type": "committed_transcript", "text": sentence}
        ))
        for reply in await student_replies(sentence):
            await browser.send_text(json.dumps({"message_type": "student_reply", **reply}))

    async def dg_to_browser():
        """Normalize Deepgram messages into the browser's partial/committed shapes."""
        nonlocal committed_buf
        try:
            async for raw in dg:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", "ignore")
                data = json.loads(raw)
                mtype = data.get("type")

                if mtype == "Results":
                    alt = (data.get("channel", {}).get("alternatives") or [{}])[0]
                    text = (alt.get("transcript") or "").strip()
                    is_final = data.get("is_final", False)
                    speech_final = data.get("speech_final", False)

                    if not is_final:
                        if text:  # live partial = buffered finals + current interim
                            live = " ".join([*committed_buf, text]).strip()
                            await browser.send_text(json.dumps(
                                {"message_type": "partial_transcript", "text": live}
                            ))
                        continue

                    if text:
                        committed_buf.append(text)
                    if speech_final and committed_buf:  # end of utterance
                        sentence = " ".join(committed_buf).strip()
                        committed_buf = []
                        await commit(sentence)

                elif mtype == "UtteranceEnd":
                    # Fallback commit if speech_final never arrived but silence did.
                    if committed_buf:
                        sentence = " ".join(committed_buf).strip()
                        committed_buf = []
                        await commit(sentence)
        except Exception:
            pass

    try:
        await asyncio.gather(browser_to_dg(), dg_to_browser())
    finally:
        await dg.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main_deepgram:app", host="127.0.0.1", port=8001)
