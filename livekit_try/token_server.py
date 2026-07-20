"""
Token + static server for the LiveKit STT demo (the browser's entry point).

The browser cannot join a LiveKit room without a JWT, and that JWT can only be
signed with LIVEKIT_API_SECRET. That secret must stay server-side — exactly like
the ElevenLabs key in main.py. So this small FastAPI app does two jobs:

    GET /            -> serve index_livekit.html
    GET /token       -> mint a short-lived, tightly-scoped join token

Run:  uv run uvicorn token_server:app --port 8000   then open http://localhost:8000

SECURITY: /token is the trust boundary of the whole system. In this demo it is
OPEN (anyone who reaches it gets a token) — fine for localhost, NOT for anything
public. Before exposing it, gate it behind your real auth so only a logged-in
teacher can mint a token, and keep the grants as narrow as they are here. See the
notes on each grant below.
"""

import os
import uuid
from datetime import timedelta
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

from livekit.api import (
    AccessToken,
    RoomAgentDispatch,
    RoomConfiguration,
    VideoGrants,
)

load_dotenv()

LIVEKIT_URL = os.environ.get("LIVEKIT_URL", "")
LIVEKIT_API_KEY = os.environ.get("LIVEKIT_API_KEY", "")
LIVEKIT_API_SECRET = os.environ.get("LIVEKIT_API_SECRET", "")
AGENT_NAME = "text-student-agent"  # must match main_livekit.py

INDEX_HTML = Path(__file__).parent / "index_livekit.html"

app = FastAPI()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/token")
async def token() -> JSONResponse:
    if not (LIVEKIT_URL and LIVEKIT_API_KEY and LIVEKIT_API_SECRET):
        return JSONResponse(
            {"error": "LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET not set in .env"},
            status_code=500,
        )

    # A fresh, unguessable room per session. If room names were predictable (or
    # reused), a second participant could join and hear the first one's audio.
    # One participant + one dispatched agent per room = no cross-talk.
    room_name = f"teachsim-{uuid.uuid4().hex}"
    identity = f"teacher-{uuid.uuid4().hex[:8]}"

    grant = VideoGrants(
        room_join=True,
        room=room_name,     # scoped to THIS room only, not "*"
        can_publish=True,   # send mic audio
        can_subscribe=True, # receive the agent's text stream
        # can_publish_data left default; no need to widen it.
    )

    jwt = (
        AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(identity)
        .with_ttl(timedelta(minutes=10))  # short-lived: a leaked token expires fast
        .with_grants(grant)
        # Explicitly dispatch our STT agent into this room. Because the agent is
        # named, it will NOT join unless a token asks for it like this.
        .with_room_config(
            RoomConfiguration(agents=[RoomAgentDispatch(agent_name=AGENT_NAME)])
        )
        .to_jwt()
    )

    return JSONResponse(
        {"url": LIVEKIT_URL, "token": jwt, "room": room_name, "identity": identity}
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("token_server:app", host="127.0.0.1", port=8000)
