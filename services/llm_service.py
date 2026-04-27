import json
import os
import re
import asyncio

from openai import AsyncOpenAI
from dotenv import load_dotenv

# Import prompts from your core folder
from core.prompts import (
    JD_PROMPT,
    RESUME_PROMPT,
    CLASSIFY_PROMPT,
    SKILL_MAPPER_PROMPT
)

load_dotenv()

# Use AsyncOpenAI for non-blocking performance in FastAPI
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -----------------------------
# CONFIG (Loaded from .env)
# -----------------------------
DYNAMIC_INFERENCE_FLOOR = float(os.getenv("DYNAMIC_INFERENCE_FLOOR", 0.45))
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o")
MAX_RETRIES = 2


# -----------------------------
# NORMALIZE (LOCAL SAFETY)
# -----------------------------
def normalize(text):
    """Clean text for strict comparison while preserving tech symbols."""
    text = str(text or "").lower().strip()

    # Keep # (C#), + (C++), . (.NET)
    text = re.sub(r'[^a-z0-9\s#+.]', ' ', text)

    return " ".join(text.split())


# -----------------------------
# 1. ASYNC LLM CALL (RETRY SAFE)
# -----------------------------
async def call_llm(prompt: str) -> str:
    """Production async caller with automated retries and JSON enforcement."""

    for attempt in range(MAX_RETRIES + 1):
        try:
            extra_args = {}

            # Force JSON mode if prompt requests it
            if "JSON" in prompt:
                extra_args["response_format"] = {"type": "json_object"}

            res = await client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                **extra_args
            )

            return res.choices[0].message.content or ""

        except Exception as e:
            print(f"⚠️ OpenAI API Error (Attempt {attempt + 1}): {e}")

            if attempt < MAX_RETRIES:
                await asyncio.sleep(1)

    return ""


# -----------------------------
# 2. CLEAN OUTPUT (FAST & SECURE)
# -----------------------------
def clean_llm_output(text: str) -> str:
    """Strips markdown code blocks and extracts the central JSON object."""

    if not text:
        return ""

    # Remove Markdown wrappers
    text = re.sub(r'```', '', text).strip()

    # Locate outermost braces to isolate JSON
    start = text.find('{')
    end = text.rfind('}')

    if start != -1 and end != -1:
        return text[start:end + 1]

    return text


# -----------------------------
# 3. SAFE JSON PARSER
# -----------------------------
def safe_json_parse(text: str):
    """Safely converts string to dict with double-pass cleaning."""

    if not text:
        return {"error": "empty_response"}

    try:
        return json.loads(text)

    except Exception:
        # Second pass: intensive cleaning
        cleaned = clean_llm_output(text)

        try:
            return json.loads(cleaned)

        except Exception as e:
            print(f"❌ JSON Parse Critical Failure: {str(e)}")
            return {
                "error": "invalid_json_format",
                "raw": text[:200]
            }


# -----------------------------
# 4. JD & RESUME PARSERS
# -----------------------------
async def parse_jd(text: str):
    """Injects JD text into prompt and returns structured JSON."""
    prompt = JD_PROMPT.replace("{text}", text)
    response = await call_llm(prompt)
    return safe_json_parse(response)


async def parse_resume(text: str):
    """Injects Resume text into prompt and returns structured JSON."""
    prompt = RESUME_PROMPT.replace("{text}", text)
    response = await call_llm(prompt)
    return safe_json_parse(response)


# -----------------------------
# 5. CLASSIFIER
# -----------------------------
async def classify_job_type(role_name: str, description: str) -> str:
    """Determines if a role is TECH or NON-TECH."""

    prompt = (
        CLASSIFY_PROMPT
        .replace("{role_name}", role_name)
        .replace("{description}", description)
    )

    response = await call_llm(prompt)

    result = response.upper().strip()

    if "NON-TECH" in result:
        return "NON-TECH"
    if "TECH" in result:
        return "TECH"

    return "NON-TECH"


# -----------------------------
# 6. SEMANTIC MATCHER 
# -----------------------------
async def get_semantic_matches(jd_requirements: list, candidate_skills: list):
    """
    Maps candidate skills to JD requirements using LLM.
    Applies DYNAMIC_INFERENCE_FLOOR for strict filtering.
    """

    if not jd_requirements or not candidate_skills:
        return {"matches": [], "total_matches": 0}

    prompt = (
        SKILL_MAPPER_PROMPT
        .replace("{jd_requirements}", json.dumps(jd_requirements))
        .replace("{candidate_skills}", json.dumps(candidate_skills))
    )

    response = await call_llm(prompt)
    parsed = safe_json_parse(response)

    matches = parsed.get("matches", [])
    filtered_matches = []

    for m in matches:
        jd_skill = m.get("jd_skill")
        candidate_skill = m.get("candidate_skill")
        score = m.get("score")

        if not jd_skill or not candidate_skill:
            continue

        # Prevent noise (like 'c' matching 'c++')
        if len(normalize(jd_skill)) <= 1:
            continue

        try:
            if float(score or 0) >= DYNAMIC_INFERENCE_FLOOR:
                filtered_matches.append(m)
        except (ValueError, TypeError):
            continue

    return {
        "matches": filtered_matches,
        "total_matches": len(filtered_matches)
    }