"""Step 1: speech to text with Deepgram.

Uses Deepgram's REST API directly (not the SDK), because the SDK's method
names change between versions. Filler words ("um", "uh") are kept on purpose,
since counting them is one of the app's main features.
"""

from dataclasses import dataclass

import requests

DEEPGRAM_URL = "https://api.deepgram.com/v1/listen"


@dataclass
class Word:
    text: str          # the word as spoken, e.g. "um"
    start: float       # seconds from the start of the recording
    end: float
    confidence: float  # 0 to 1, how sure Deepgram is about this word


@dataclass
class Transcript:
    text: str
    words: list[Word]
    duration: float    # length of the audio in seconds


def transcribe(audio_bytes: bytes, api_key: str, mimetype: str = "audio/wav",
               keyterms: list[str] | None = None) -> Transcript:
    params = {
        "model": "nova-3",
        "language": "en",
        "smart_format": "true",
        "punctuate": "true",
        "filler_words": "true",  # keep "um", "uh" in the transcript
    }
    if keyterms:
        # Keyterm prompting (nova-3): helps with names, companies and acronyms.
        params["keyterm"] = [t for t in keyterms if t][:50]
    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": mimetype,
    }
    resp = requests.post(DEEPGRAM_URL, params=params, headers=headers,
                         data=audio_bytes, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    alt = data["results"]["channels"][0]["alternatives"][0]
    words = [
        Word(
            text=w.get("punctuated_word", w["word"]),
            start=w["start"],
            end=w["end"],
            confidence=w.get("confidence", 0.0),
        )
        for w in alt.get("words", [])
    ]
    return Transcript(
        text=alt.get("transcript", ""),
        words=words,
        duration=data.get("metadata", {}).get("duration", 0.0),
    )
