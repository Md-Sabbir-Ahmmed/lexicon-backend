"""
Lexicon AI — Backend (FREE EDITION using Google Gemini)

Free tier: 1,500 requests/day — no credit card required
Get your free API key at: https://aistudio.google.com/apikey
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import os
import json
import logging
import httpx
from datetime import datetime

# ============ CONFIG ============
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")

MODEL = "gemini-2.0-flash"
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY environment variable required. "
        "Get your free key at https://aistudio.google.com/apikey"
    )

# ============ APP ============
app = FastAPI(
    title="Lexicon AI API (Free Edition)",
    version="1.0.0",
    description="AI vocabulary API powered by free Google Gemini",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Simple in-memory cache (no Redis needed for free tier)
memory_cache = {}
CACHE_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days


# ============ MODELS ============
class LookupRequest(BaseModel):
    word: str = Field(..., min_length=1, max_length=50)

class QuizRequest(BaseModel):
    word: str = Field(..., min_length=1, max_length=50)

class SentenceEvalRequest(BaseModel):
    word: str = Field(..., min_length=1, max_length=50)
    sentence: str = Field(..., min_length=3, max_length=500)

class SuggestRequest(BaseModel):
    level: str = Field(default="intermediate", pattern="^(beginner|intermediate|advanced)$")


# ============ HELPERS ============
def get_cached(key: str):
    if key in memory_cache:
        data, expiry = memory_cache[key]
        if datetime.utcnow().timestamp() < expiry:
            return data
        del memory_cache[key]
    return None


def set_cached(key: str, value, ttl: int = CACHE_TTL_SECONDS):
    memory_cache[key] = (value, datetime.utcnow().timestamp() + ttl)


async def call_gemini(prompt: str, max_tokens: int = 1200) -> str:
    """Call Gemini API and return JSON text."""
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{API_URL}?key={GEMINI_API_KEY}",
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": 0.7,
                        "maxOutputTokens": max_tokens,
                        "responseMimeType": "application/json",
                    },
                },
            )
            response.raise_for_status()
            data = response.json()
            candidates = data.get("candidates", [])
            if not candidates:
                raise HTTPException(status_code=502, detail="Empty response from AI")
            return candidates[0]["content"]["parts"][0]["text"].strip()
    except httpx.HTTPStatusError as e:
        logger.exception("Gemini API error")
        if e.response.status_code == 429:
            raise HTTPException(status_code=429, detail="Daily free quota reached — try tomorrow!")
        raise HTTPException(status_code=502, detail=f"AI service error: {e.response.status_code}")
    except Exception as e:
        logger.exception("Gemini call failed")
        raise HTTPException(status_code=502, detail=f"AI error: {str(e)}")


def safe_json(text: str):
    """Parse JSON defensively."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1] if "```" in text else text
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    raise HTTPException(status_code=502, detail="AI returned invalid JSON")


# ============ ROUTES ============
@app.get("/")
def root():
    return {
        "service": "Lexicon AI API (Free Edition)",
        "version": "1.0.0",
        "status": "operational",
        "powered_by": "Google Gemini (Free tier)",
        "endpoints": ["/lookup", "/quiz", "/evaluate", "/suggest", "/word-of-day", "/health"],
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "cache_entries": len(memory_cache),
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.post("/lookup")
async def lookup_word(req: LookupRequest):
    word = req.word.strip().lower()
    cache_key = f"lookup:{word}"
    cached = get_cached(cache_key)
    if cached:
        return cached

    prompt = f"""Generate a comprehensive dictionary entry for the English word "{word}".
Return ONLY valid JSON:

{{
  "word": "{word}",
  "pronunciation": "IPA like /ˈwɜːrd/",
  "partOfSpeech": "noun/verb/adjective/etc",
  "difficulty": "beginner|intermediate|advanced",
  "frequency": "common|uncommon|rare",
  "definitions": [{{"meaning": "primary definition", "example": "example sentence"}}],
  "synonyms": ["syn1","syn2","syn3","syn4"],
  "antonyms": ["ant1","ant2"],
  "etymology": "1-2 sentence origin story",
  "mnemonic": "memorable trick to remember this word",
  "register": "formal|neutral|informal",
  "collocations": ["phrase 1","phrase 2","phrase 3"]
}}

If "{word}" is not a real word, return: {{"error": "not a recognized word"}}"""

    text = await call_gemini(prompt, 900)
    data = safe_json(text)
    if "error" not in data:
        set_cached(cache_key, data)
    return data


@app.post("/quiz")
async def generate_quiz(req: QuizRequest):
    prompt = f"""Create a multiple-choice vocabulary question for "{req.word.strip().lower()}".
Return ONLY valid JSON:
{{"question": "text", "options": ["A","B","C","D"], "correctIndex": 0, "explanation": "why"}}"""
    text = await call_gemini(prompt, 500)
    return safe_json(text)


@app.post("/evaluate")
async def evaluate_sentence(req: SentenceEvalRequest):
    prompt = f"""A learner wrote this sentence using "{req.word}": "{req.sentence}"
Evaluate it. Return ONLY valid JSON:
{{"score": 8, "correct": true, "feedback": "2-3 sentences", "improved": "polished version"}}"""
    text = await call_gemini(prompt, 500)
    return safe_json(text)


@app.post("/suggest")
async def suggest_word(req: SuggestRequest):
    prompt = f"""Suggest ONE interesting {req.level} English vocabulary word.
Return ONLY: {{"word": "the_word"}}"""
    text = await call_gemini(prompt, 100)
    data = safe_json(text)
    word = "".join(c for c in data.get("word", "").lower() if c.isalpha() or c == "-").strip()
    if not word:
        raise HTTPException(status_code=502, detail="Could not generate word")
    return {"word": word, "level": req.level}


@app.get("/word-of-day")
async def word_of_day():
    today = datetime.utcnow().strftime("%Y-%m-%d")
    cache_key = f"wotd:{today}"
    cached = get_cached(cache_key)
    if cached:
        return cached

    import random
    level = random.choice(["intermediate", "advanced"])
    suggest_resp = await suggest_word(SuggestRequest(level=level))
    lookup_resp = await lookup_word(LookupRequest(word=suggest_resp["word"]))
    if "error" in lookup_resp:
        suggest_resp = await suggest_word(SuggestRequest(level=level))
        lookup_resp = await lookup_word(LookupRequest(word=suggest_resp["word"]))
    set_cached(cache_key, lookup_resp, ttl=60 * 60 * 24)
    return lookup_resp


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend_main:app", host="0.0.0.0", port=8000, reload=True)
