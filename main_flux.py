"""
Low-latency STT backend — Deepgram Flux (v2 WebSocket streaming).

Same topology and UI as main.py / main_deepgram.py (index.html + llm_service reused),
but Flux is a different protocol from Nova-3:

  - endpoint  wss://api.deepgram.com/v2/listen   (v2, not v1)
  - model     flux-general-en                    (English; flux-general-multi for multi)
  - messages  TurnInfo events, NOT Results/is_final/speech_final
  - turns     native turn detection (eot_threshold) — no endpointing/utterance_end

Flux emits one message type, "TurnInfo", with an `event`:
    Update / StartOfTurn / EagerEndOfTurn / TurnResumed  -> live partial
    EndOfTurn                                            -> commit -> students
Each TurnInfo carries the FULL cumulative turn transcript, so unlike Nova-3 there's
no segment buffering — we read `transcript` straight off the message.

Run alongside the others for comparison:
    uv run uvicorn main_flux:app --port 8002     # -> http://localhost:8002

Latency note: EagerEndOfTurn fires a high-confidence "speaker is probably done"
BEFORE EndOfTurn — you can pre-draft the student replies on it and cancel on
TurnResumed. Left out here to keep this a clean apples-to-apples first test; see the
comment in flux_to_browser() for where that hook would go.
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
INDEX_HTML = Path(__file__).parent / "index.html"

SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())

# flux-general-en, 16kHz PCM16 — matches the browser. eot_threshold is the confidence
# at which Flux declares a turn finished (0.5–0.9; higher = waits for more certainty).
FLUX_PARAMS = {
    "model": "flux-general-en",
    "encoding": "linear16",
    "sample_rate": "16000",
    "eot_threshold": "0.7",
    # "eager_eot_threshold": "0.5",   # enable to also get EagerEndOfTurn events
}
FLUX_URL = "wss://api.deepgram.com/v2/listen?" + urlencode(FLUX_PARAMS)

app = FastAPI()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.websocket("/ws")
async def stt_proxy(browser: WebSocket):
    """Proxy one browser mic session to one Deepgram Flux session."""
    await browser.accept()

    if not DEEPGRAM_API_KEY:
        await browser.send_text(json.dumps(
            {"message_type": "error", "error": "DEEPGRAM_API_KEY not set in .env"}
        ))
        await browser.close()
        return

    try:
        dg = await ws_connect(
            FLUX_URL,
            additional_headers={"Authorization": f"Token {DEEPGRAM_API_KEY}"},
            ssl=SSL_CONTEXT,
            max_size=None,
        )
    except Exception as exc:  # connection/auth failure -> tell the UI, don't hang
        await browser.send_text(json.dumps(
            {"message_type": "error", "error": f"Deepgram Flux connect failed: {exc}"}
        ))
        await browser.close()
        return

    async def browser_to_flux():
        """Forward mic PCM straight through. Flux decides turns itself — no Finalize."""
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
                    if ctrl.get("type") == "stop":
                        break  # close the Flux socket in finally
        except WebSocketDisconnect:
            pass
        finally:
            await dg.close()

    async def commit(sentence: str):
        """Send a committed transcript, then fan it out to the students."""
        await browser.send_text(json.dumps(
            {"message_type": "committed_transcript", "text": sentence}
        ))
        for reply in await student_replies(sentence):
            await browser.send_text(json.dumps({"message_type": "student_reply", **reply}))

    async def flux_to_browser():
        """Normalize Flux TurnInfo events into the browser's partial/committed shapes."""
        try:
            async for raw in dg:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", "ignore")
                data = json.loads(raw)
                if data.get("type") != "TurnInfo":
                    continue

                event = data.get("event")
                text = (data.get("transcript") or "").strip()

                if event == "EndOfTurn":
                    if text:
                        await commit(text)
                    continue

                # Update / StartOfTurn / EagerEndOfTurn / TurnResumed -> live caption.
                # (To cut latency: on EagerEndOfTurn, pre-draft student_replies here and
                #  cancel the task if a TurnResumed follows.)
                if text:
                    await browser.send_text(json.dumps(
                        {"message_type": "partial_transcript", "text": text}
                    ))
        except Exception:
            pass

    try:
        await asyncio.gather(browser_to_flux(), flux_to_browser())
    finally:
        await dg.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main_flux:app", host="127.0.0.1", port=8002)
