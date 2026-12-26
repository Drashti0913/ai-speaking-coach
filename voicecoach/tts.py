"""Step 4: speak text back clearly with Azure neural text-to-speech (REST API)."""

from xml.sax.saxutils import escape

import requests

DEFAULT_VOICE = "en-US-AvaMultilingualNeural"


class TTSError(Exception):
    pass


def speak(text: str, key: str, region: str, rate: str = "0%",
          voice: str = DEFAULT_VOICE) -> bytes:
    """Return MP3 bytes. rate like "0%" (normal) or "-20%" (slower, for practice)."""
    ssml = (
        "<speak version='1.0' xml:lang='en-US'>"
        f"<voice name='{voice}'><prosody rate='{rate}'>{escape(text)}</prosody></voice>"
        "</speak>"
    )
    resp = requests.post(
        f"https://{region.strip()}.tts.speech.microsoft.com/cognitiveservices/v1",
        headers={
            "Ocp-Apim-Subscription-Key": key.strip(),
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": "audio-24khz-48kbitrate-mono-mp3",
            "User-Agent": "ai-speaking-coach",
        },
        data=ssml.encode("utf-8"),
        timeout=60,
    )
    if resp.status_code != 200:
        raise TTSError(f"Azure text-to-speech returned HTTP {resp.status_code}")
    return resp.content
