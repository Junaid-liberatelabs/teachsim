"""
Direct-audio classroom simulator — Gemini (no STT).

Topology (server-side key — the API key never touches the browser):

    browser mic --record 16kHz PCM16, encode WAV on Stop-->
        POST /simulate (multipart WAV)
            --> Gemini gemini-3-flash-preview
                system_instruction = direct_audio_prompt.yml  (SYSTEM_PROMPT)
                contents = [audio Part, short text cue]
                response_schema = SimulationResult  (strict JSON)
            <-- {responses: [...], llm_thinking_process: "..."}
    <-- JSON forwarded verbatim to the UI, which renders one card per student.

Unlike main.py (ElevenLabs STT -> text -> LLM), here the model listens to the raw
teacher audio and evaluates + simulates in a single call. No transcription step.

Run:  uv run uvicorn direct_audio_lllm:app --port 8001   then open http://localhost:8001
      (run from inside the direct_audio/ folder)
"""

import base64
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from google import genai
from google.genai import types
from langsmith import traceable
from openai import OpenAI
from pydantic import BaseModel, ValidationError

load_dotenv()

HERE = Path(__file__).parent
INDEX_HTML = HERE / "index.html"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MODEL = "gemini-3-flash-preview"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = "gpt-audio-mini"

# The whole classroom-simulator system prompt (role, 5 buckets, student profiles,
# Affective Language look-fors, and the exact JSON output contract) lives in the YAML.
SYSTEM_PROMPT = yaml.safe_load((HERE / "direct_audio_prompt.yml").read_text())["SYSTEM_PROMPT"]

# One text cue accompanies the audio so the model knows what the clip is.
AUDIO_CUE = (
    "The attached audio is the teacher's most recent turn (speech and tone). "
    "Evaluate it and return the students' responses as JSON per your instructions."
)

# gpt-4o-mini-audio-preview has no JSON mode, so lean harder on the prompt.
OPENAI_CUE = AUDIO_CUE + (
    " Respond with ONLY the JSON object described in your instructions — "
    "no markdown fences, no commentary before or after."
)


class StudentResponse(BaseModel):
    character: str
    response: str
    meeting_goals: bool
    llm_thinking_process: str


class SimulationResult(BaseModel):
    """Mirrors the JSON contract in direct_audio_prompt.yml exactly."""
    responses: list[StudentResponse]
    llm_thinking_process: str


# genai.Client reads the key from the env; build it once and reuse across requests.
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

app = FastAPI()


def _trace_inputs(inputs: dict) -> dict:
    """Redact raw audio bytes from the LangSmith trace — log size/mime, not the blob."""
    audio_bytes = inputs.get("audio_bytes") or b""
    return {
        "model": MODEL,
        "mime_type": inputs.get("mime_type"),
        "audio_bytes": len(audio_bytes),
    }


@traceable(run_type="llm", name="direct_audio_simulate", process_inputs=_trace_inputs)
def run_simulation(audio_bytes: bytes, mime_type: str) -> dict:
    """Send one teacher-turn clip straight to Gemini; return the parsed JSON dict.

    @traceable makes this a single LangSmith run: the audio size + model go in as
    inputs (bytes redacted by _trace_inputs) and the validated JSON comes out.
    """
    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            AUDIO_CUE,
        ],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=SimulationResult,
            temperature=0,
            # gemini-3 defaults to MEDIUM thinking (~95s here); LOW cuts reasoning
            # latency hard while keeping enough for per-turn bucket evaluation.
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.LOW
            ),
        ),
    )
    # response.parsed is a validated SimulationResult; .text is the raw JSON string.
    result: SimulationResult = response.parsed
    return result.model_dump()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.post("/simulate")
async def simulate(audio: UploadFile) -> JSONResponse:
    """Take one teacher-turn WAV, run it straight through Gemini, return the JSON."""
    if client is None:
        raise HTTPException(500, "GEMINI_API_KEY not set in .env")

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(400, "empty audio upload")

    try:
        result = run_simulation(audio_bytes, audio.content_type or "audio/wav")
    except Exception as exc:  # surface auth/model/quota errors to the UI, don't hang
        raise HTTPException(502, f"Gemini call failed: {exc}")

    return JSONResponse(result)


def _trace_inputs_openai(inputs: dict) -> dict:
    """Same redaction as _trace_inputs, but tag the OpenAI model."""
    audio_bytes = inputs.get("audio_bytes") or b""
    return {
        "model": OPENAI_MODEL,
        "audio_format": inputs.get("audio_format"),
        "audio_bytes": len(audio_bytes),
    }


def _extract_json(text: str) -> str:
    """Grab the outermost {...} — tolerates stray prose or ``` fences the model adds."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("no JSON object in model output")
    return text[start:end + 1]


@traceable(
    run_type="llm",
    name="direct_audio_simulate_openai",
    process_inputs=_trace_inputs_openai,
)
def run_simulation_openai(audio_bytes: bytes, audio_format: str) -> dict:
    """Send the clip to gpt-4o-mini-audio-preview; validate the JSON, retry once.

    This model supports neither JSON mode nor structured outputs, so the shape is
    only prompt-enforced. We validate against SimulationResult and retry a single
    time before giving up — same output contract as the Gemini path.
    """
    b64 = base64.b64encode(audio_bytes).decode("ascii")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": OPENAI_CUE},
            {"type": "input_audio", "input_audio": {"data": b64, "format": audio_format}},
        ]},
    ]

    last_err: Exception | None = None
    for _ in range(2):
        completion = openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            modalities=["text"],  # audio in, text out — no spoken output
            temperature=0,
            messages=messages,
        )
        raw = completion.choices[0].message.content or ""
        try:
            return SimulationResult.model_validate_json(_extract_json(raw)).model_dump()
        except (ValidationError, ValueError) as exc:
            last_err = exc
    raise ValueError(f"model returned unparseable JSON after retry: {last_err}")


@app.post("/simulate_openai")
async def simulate_openai(audio: UploadFile) -> JSONResponse:
    """Same as /simulate but routed through gpt-audio-mini."""
    if openai_client is None:
        raise HTTPException(500, "OPENAI_API_KEY not set in .env")

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(400, "empty audio upload")

    # UploadFile content_type is "audio/wav" -> OpenAI wants the bare format "wav".
    audio_format = (audio.content_type or "audio/wav").split("/")[-1]
    try:
        result = run_simulation_openai(audio_bytes, audio_format)
    except Exception as exc:
        raise HTTPException(502, f"OpenAI call failed: {exc}")

    return JSONResponse(result)



@traceable(
    run_type="llm",
    name="direct_audio_simulate_openai_with_schema",
    process_inputs=_trace_inputs_openai,
)
@app.post("/simulate_openai_schema")
async def simulate_openai_schema(audio: UploadFile) -> JSONResponse:
    if openai_client is None:
        raise HTTPException(500, "OPENAI_API_KEY not set in .env")

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(400, "empty audio upload")

    audio_format = (audio.content_type or "audio/wav").split("/")[-1]
    b64 = base64.b64encode(audio_bytes).decode("ascii")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": AUDIO_CUE},
            {"type": "input_audio", "input_audio": {"data": b64, "format": audio_format}},
        ]},
    ]

    try:
        # .parse() sends response_format={"type":"json_schema","strict":true,...}
        # generated from SimulationResult — the exact schema-enforcement path.
        completion = openai_client.chat.completions.parse(
            model=OPENAI_MODEL,
            modalities=["text"],
            temperature=0,
            messages=messages,
            response_format=SimulationResult,
        )
        parsed = completion.choices[0].message.parsed
        return JSONResponse({
            "schema_enforcement": "ACCEPTED",
            "model": OPENAI_MODEL,
            "result": parsed.model_dump() if parsed else None,
        })
    except Exception as exc:  # capture the raw API rejection verbatim
        return JSONResponse({
            "schema_enforcement": "REJECTED",
            "model": OPENAI_MODEL,
            "error_type": type(exc).__name__,
            "error": str(exc),
        })


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("direct_audio_lllm:app", host="127.0.0.1", port=8001)
