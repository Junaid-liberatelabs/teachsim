"""
Classroom LLM service for main.py.

When ElevenLabs commits a teacher sentence, main.py hands the text here. Each student
persona in prompt.yml replies in parallel. Stateless — no history, no session state.
"""

import asyncio
from pathlib import Path

import yaml
from langchain_openai import ChatOpenAI
from langsmith import traceable

_cfg = yaml.safe_load((Path(__file__).parent / "prompt.yml").read_text())
_shared = (_cfg.get("shared_instructions") or "").strip()
STUDENTS = _cfg["students"]

import os

from dotenv import load_dotenv

# This module is imported before main.py calls load_dotenv(), so load .env here too —
# otherwise OPENAI_API_KEY is None at import time and ChatOpenAI raises a key error.
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
llm = ChatOpenAI(model="gpt-5.4-nano", temperature=0, max_retries=2, api_key=OPENAI_API_KEY)


async def _ask(student: dict, transcript: str) -> dict:
    reply = await llm.ainvoke([
        {"role": "system", "content": f"{_shared}\n\n{student['system_prompt']}".strip()},
        {"role": "user", "content": transcript},
    ])
    return {"name": student["name"], "text": (reply.content or "").strip()}


@traceable(run_type="chain", name="student_replies")
async def student_replies(transcript: str) -> list[dict]:
    """Run every student concurrently; return [{name, text}, ...].

    @traceable makes this a single LangSmith run; the 4 ChatOpenAI calls nest under
    it, so the trace shows one student_replies function instead of 4 loose top-level
    runs. `transcript` in / list of replies out are captured as the run's I/O.
    """
    return await asyncio.gather(*(_ask(s, transcript) for s in STUDENTS))
