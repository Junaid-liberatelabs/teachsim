# teachsim

Low-latency STT prototype for a teacher-training simulator. A teacher speaks; the
speech is transcribed live; each finished sentence is sent to 4 student personas
(parallel LLMs) who reply. Two transport approaches are included.

## Setup

```bash
uv sync
```

Create a `.env`:

```
ELEVENLABS_API_KEY=...      # approach 1
DEEPGRAM_API_KEY=...         # approach 1b (Deepgram Nova-3)
OPENAI_API_KEY=sk-...       # student LLM replies
# LangSmith tracing (optional — groups the 4 students under one run):
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=teachsim
# LiveKit (approach 2 only):
LIVEKIT_URL=wss://...
LIVEKIT_API_KEY=...
LIVEKIT_API_SECRET=...
```

Student personas + model live in `prompt.yml`.

## Approach 1 — WebSocket + ElevenLabs (`main.py`)

Browser mic → your FastAPI → ElevenLabs (STT) → transcript → 4 student LLMs → UI.
One self-contained server.

```bash
uv run uvicorn main:app --port 8000
```

Open http://localhost:8000 → **Start**, speak, pause. Your words show live; on each
pause the students reply in a 2×2 grid.

### Approach 1b — same, but Deepgram Nova-3 (`main_deepgram.py`)

Identical topology and UI, swapping ElevenLabs for Deepgram (cheaper, per-second billing).
Run it on a different port to compare latency side by side:

```bash
uv run uvicorn main_deepgram:app --port 8001    # → http://localhost:8001
```

Same page/metrics as approach 1 (the H1 label still says ElevenLabs — cosmetic only).

### Approach 1c — Deepgram Flux (`main_flux.py`)

Deepgram's conversational model with native turn detection (v2 protocol). Same UI,
uses the same `DEEPGRAM_API_KEY`.

```bash
uv run uvicorn main_flux:app --port 8002        # → http://localhost:8002
```

## Approach 2 — WebRTC + LiveKit (`main_livekit.py`)

Browser ↔ LiveKit server (WebRTC), an STT-only agent forwards transcripts to a text
LLM. Needs a LiveKit server (Cloud or self-hosted) and runs as 3 processes:

```bash
uv run python main_livekit.py dev                # STT agent worker
uv run uvicorn token_server:app --port 8000      # token + UI
```

Open http://localhost:8000.

## Files

| File | Role |
|------|------|
| `main.py` | Approach 1 server (WS proxy → ElevenLabs) |
| `main_deepgram.py` | Approach 1b server (WS proxy → Deepgram Nova-3) |
| `main_flux.py` | Approach 1c server (WS proxy → Deepgram Flux) |
| `index.html` | Approach 1 / 1b / 1c UI (shared) |
| `llm_service.py` | 4 student personas, replies in parallel (LangChain `ChatOpenAI`) |
| `prompt.yml` | Student personas + model |
| `main_livekit.py` | Approach 2 STT agent |
| `token_server.py` / `index_livekit.html` | Approach 2 token server + UI |
| `ARCHITECTURE.md` | How the two approaches differ |

See `ARCHITECTURE.md` for the design comparison.
