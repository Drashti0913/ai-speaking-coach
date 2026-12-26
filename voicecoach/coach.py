"""Step 2b: content and grammar feedback from an LLM (Gemini, REST API).

The LLM judges what was said (relevance, structure, grammar) and writes a
stronger version. It never sees the audio, only the transcript plus the
measured numbers from voice_metrics.py.
"""

import json

import requests

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# Tried in order. Free-tier quotas are per model, so falling back keeps the app working.
DEFAULT_MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

SYSTEM = """You are an interview speaking coach for job seekers, many of them
international students speaking English as a second language. You receive the
interview question, what a strong answer to that kind of question looks like,
a speech-to-text transcript of the spoken answer, and some measured speaking stats.

Rules:
- Be kind, specific and practical. Write in simple English.
- Judge whether the answer actually answers THIS question and follows the
  expected structure.
- The transcript was made by a speech model, so some words may be misheard
  (especially names, acronyms and conference names). Do not count likely
  mishearings as grammar mistakes; list them under possible_mishearings instead.
- Ignore filler words ("um", "uh") when judging grammar; they are counted elsewhere.
- In stronger_answer, use ONLY facts the speaker actually said. Never invent
  companies, numbers, papers, events or skills. If a part of the expected
  structure is missing (for example no result), do not make one up; mention it
  in improvements instead. Match the expected length, first person, natural
  spoken style, no bullet points.

Return JSON with exactly these keys:
{
  "relevance_score": 0-10,
  "relevance_summary": "one or two sentences: did it answer the question, would an interviewer remember it?",
  "structure_feedback": "one or two sentences comparing the answer to the expected structure",
  "strengths": ["up to 3 short points"],
  "improvements": ["up to 3 short, actionable points"],
  "grammar_score": 0-10,
  "grammar_fixes": [{"original": "...", "better": "...", "why": "short reason"}],
  "possible_mishearings": ["words that may have been misheard"],
  "stronger_answer": "..."
}
Give at most 6 grammar_fixes, the most important first."""


class CoachError(Exception):
    pass


def get_feedback(transcript_text: str, stats: dict, api_key: str,
                 models: list[str] | None = None, known_terms: list[str] | None = None,
                 question: str = "Tell me about yourself.",
                 structure: str = "Present, past, future. About 60 seconds.") -> dict:
    api_key = api_key.strip()  # a stray newline breaks the header
    terms = ""
    if known_terms:
        terms = ("Known names and terms, spelled correctly. If the transcript has a word "
                 "that sounds like one of these, assume the speaker said this term and use "
                 f"this spelling everywhere: {', '.join(known_terms)}\n\n")
    prompt = (f"Interview question: {question}\n"
              f"What a strong answer looks like: {structure}\n\n"
              + terms + f"Measured stats: {json.dumps(stats)}\n\n"
              f"Transcript:\n\"\"\"{transcript_text}\"\"\"")
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.4},
    }
    last_status = None
    for model in models or DEFAULT_MODELS:
        resp = requests.post(GEMINI_URL.format(model=model),
                             headers={"x-goog-api-key": api_key},
                             json=body, timeout=90)
        if resp.status_code in (404, 429, 503):  # not available / out of free quota / busy
            last_status = resp.status_code
            continue
        if resp.status_code != 200:
            # never echo the request or headers: they contain the key
            raise CoachError(f"Gemini returned HTTP {resp.status_code}")
        try:
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
        except (KeyError, IndexError, json.JSONDecodeError) as e:
            raise CoachError(f"Could not read Gemini's answer ({type(e).__name__})")
    raise CoachError(f"No Gemini model was available (last HTTP {last_status}). "
                     "The free tier allows a limited number of requests per day.")
