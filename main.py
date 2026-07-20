"""
Low-latency STT backend — ElevenLabs Scribe v2 Realtime (WebSocket streaming).

Topology (server-side streaming — API key never touches the browser):

    browser mic --16kHz PCM16 binary--> FastAPI /ws --base64 JSON--> ElevenLabs realtime WS
                 <----- partial / committed transcript JSON (forwarded verbatim) ------

Run standalone:   uv run uvicorn main:app --port 8000   then open http://localhost:8000
Or drive it from testingvoice.ipynb (starts this app in a background thread).

The UI lives in index.html (served at /). Production note (FastAPI "In production"):
this proxy holds one browser<->ElevenLabs session per connection, so a multi-process
deployment needs sticky sessions at the load balancer to keep a session on one worker.
"""

import asyncio
import base64
import json
import os
import ssl
from pathlib import Path

import certifi
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from websockets.asyncio.client import connect as ws_connect

from llm_service import student_replies

load_dotenv()

ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
INDEX_HTML = Path(__file__).parent / "index.html"

# Verify TLS against certifi's CA bundle — many macOS Python builds ship without
# system CA certs, which otherwise fails wss:// with CERTIFICATE_VERIFY_FAILED.
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())

# scribe_v2_realtime + pcm_16000 to match what the browser sends.
# commit_strategy=vad -> ElevenLabs auto-commits a segment on ~silence, mirroring the
# app's current VAD segmentation but with live partials and no upload round-trip.
EL_URL = (
    "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
    "?model_id=scribe_v2_realtime"
    "&audio_format=pcm_16000"
    "&commit_strategy=vad"
    "&vad_silence_threshold_secs=1.0"
)

app = FastAPI()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.websocket("/ws")
async def stt_proxy(browser: WebSocket):
    """Proxy one browser mic session to one ElevenLabs realtime session."""
    await browser.accept()

    if not ELEVENLABS_API_KEY:
        await browser.send_text(json.dumps(
            {"message_type": "error", "error": "ELEVENLABS_API_KEY not set in .env"}
        ))
        await browser.close()
        return

    try:
        el = await ws_connect(
            EL_URL,
            additional_headers={"xi-api-key": ELEVENLABS_API_KEY},
            ssl=SSL_CONTEXT,
            max_size=None,
        )
    except Exception as exc:  # connection/auth failure -> tell the UI, don't hang
        await browser.send_text(json.dumps(
            {"message_type": "error", "error": f"ElevenLabs connect failed: {exc}"}
        ))
        await browser.close()
        return

    async def browser_to_el():
        """Forward mic PCM (binary) as base64 chunks; handle control text messages."""
        try:
            while True:
                msg = await browser.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                data = msg.get("bytes")
                if data is not None:
                    await el.send(json.dumps({
                        "message_type": "input_audio_chunk",
                        "audio_base_64": base64.b64encode(data).decode("ascii"),
                        "sample_rate": 16000,
                    }))
                    continue
                text = msg.get("text")
                if text is not None:
                    ctrl = json.loads(text)
                    if ctrl.get("type") in ("commit", "stop"):
                        # Flush: empty chunk with commit=true forces a committed transcript.
                        await el.send(json.dumps({
                            "message_type": "input_audio_chunk",
                            "audio_base_64": "",
                            "commit": True,
                            "sample_rate": 16000,
                        }))
        except WebSocketDisconnect:
            pass
        finally:
            await el.close()

    async def el_to_browser():
        """Forward ElevenLabs messages verbatim; fan committed transcripts to the class."""
        try:
            async for raw in el:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", "ignore")
                await browser.send_text(raw)  # own-speech UI unchanged
                try:
                    msg = json.loads(raw)
                except (ValueError, TypeError):
                    continue
                # End of a teacher sentence -> ask the students and send back replies.
                if msg.get("message_type") == "committed_transcript":
                    text = (msg.get("text") or "").strip()
                    if text:
                        for reply in await student_replies(text):
                            await browser.send_text(json.dumps(
                                {"message_type": "student_reply", **reply}
                            ))
        except Exception:
            pass

    try:
        await asyncio.gather(browser_to_el(), el_to_browser())
    finally:
        await el.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000)
