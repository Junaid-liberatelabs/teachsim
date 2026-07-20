# STT Latency Test — Architecture

Two ways we move mic audio to STT and get text back. Same goal, different topology.

---

## Approach 1 — WebSocket proxy (`main.py`)

The browser talks only to **our** server. We proxy audio to ElevenLabs and forward
transcripts back. One process, we own the whole path.

```
browser mic ──WS (PCM16)──► our FastAPI ──WS (base64)──► ElevenLabs
            ◄── transcript ─            ◄── transcript ──
```

**Components**
- **Browser** (`index.html`): captures mic, converts to 16 kHz PCM16, streams over one WebSocket.
- **FastAPI `/ws`** (`main.py`): a relay. Audio up → ElevenLabs; transcripts down → browser (forwarded verbatim). Two async tasks, one per direction.
- **ElevenLabs**: does the STT, auto-segments sentences on ~1s silence (VAD).

**Key properties**
- We sit **in the media path** — every audio byte flows through our server.
- The **API key never reaches the browser** — it only talks to us.
- Transport is TCP: reliable and ordered, but a late packet stalls everything behind it.
- Self-contained: `uvicorn main:app` and it runs.

**Best when:** prototype, low concurrency, we want one process we fully control.
**Hurts when:** many users (we relay all audio + need sticky sessions), or flaky networks.

---

## Approach 2 — WebRTC + LiveKit (`main_livekit.py`)

The browser talks to the **LiveKit server** (a media switchboard), **not** to us.
Our code joins the same "room" as a hidden participant. We're out of the media path.

```
browser mic ──WebRTC──► LiveKit server (SFU) ◄── agent worker (STT → LLM)
                              ▲
                        JWT   │
                     token server
```

**Components (3 processes + the LiveKit server)**
- **LiveKit server (SFU):** the WebRTC switchboard. Everyone sends media once; it forwards. Cloud or self-hosted.
- **Agent worker** (`main_livekit.py`): joins the room, runs STT only, fires the LLM on *final* transcripts, sends the reply back as a text stream. Declarative + event-driven.
- **Token server** (`token_server.py`): mints short-lived, room-scoped JWTs so the browser can join. **The trust boundary.**
- **Browser** (`index_livekit.html`): LiveKit JS SDK — fetches a token, joins over WebRTC, publishes mic, renders captions + reply.

**Key properties**
- We are **out of the media path** — the SFU carries audio; our workers stay stateless.
- Browser connects directly to a third party (the SFU), so the API secret can't ride along.
  Instead the token server **signs a scoped, expiring JWT**; the secret stays server-side.
- Transport is WebRTC/UDP: drops late packets instead of stalling, plus Opus codec,
  echo cancel, noise suppression, jitter buffer — all built in.

**Best when:** real concurrency, bad networks, or we want media features we don't build ourselves.
**Hurts when:** it's overkill — 3 processes + an SFU for a simple prototype.

---

## Side by side

| | WebSocket (`main.py`) | WebRTC + LiveKit |
|---|---|---|
| Who moves audio | Our server (in the path) | The SFU (we're out of it) |
| Browser talks to | Only us | SFU (media) + token server (auth) |
| Transport | WebSocket / TCP | WebRTC / UDP |
| Audio on wire | Raw PCM16 (~256 kbit/s) | Opus (~30 kbit/s) |
| Secret protection | Key stays server-side (natural) | Secret signs short-lived JWTs (deliberate) |
| Processes | 1 | 3 (+ SFU) |
| Scaling | Relay all media, sticky sessions | Stateless workers, SFU relays |

**The trade:** Approach 1 funnels everything through one server we own — simple, but
we're in the hot path. Approach 2 gets our code out of the media path and replaces it
with signed permission slips — more parts, but scales and handles bad networks for us.
