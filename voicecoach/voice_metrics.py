"""Step 2: measure how the answer was spoken.

Everything here is computed from the word timings and the raw audio, so it is
a measurement, not an opinion. The LLM coach (coach.py) handles content and
grammar separately.
"""

import io
import re
from dataclasses import dataclass, field

import librosa
import numpy as np

from voicecoach.transcribe import Transcript, Word

HARD_FILLERS = {"um", "uh", "uhm", "umm", "uhh", "erm", "er", "hmm", "mm", "mhm", "ah"}
# Phrases that are fine sometimes but become fillers when overused.
SOFT_FILLERS = ["basically", "actually", "you know", "kind of", "sort of",
                "so yeah", "i mean", "literally", "apart from that"]

LONG_PAUSE_SEC = 1.0       # a gap this long between words feels like getting stuck
UNCLEAR_CONFIDENCE = 0.70  # below this, the speech model was unsure what it heard
PACE_RANGE = (120, 160)    # comfortable words per minute for an interview answer


def _clean(text: str) -> str:
    return re.sub(r"[^\w']", "", text.lower())


@dataclass
class StuckMoment:
    at: float          # seconds into the recording
    kind: str          # "long pause" or "repeated words"
    detail: str        # what the listener heard around that moment


@dataclass
class VoiceReport:
    pace_wpm: float
    pace_label: str
    hard_fillers: dict[str, int]
    soft_fillers: dict[str, int]
    long_pauses: int
    stuck_moments: list[StuckMoment]
    unclear_words: list[Word]
    pitch_variation: float       # semitones; low = flat/monotone
    energy_label: str
    scores: dict[str, int] = field(default_factory=dict)  # 0-100 per area


def _context(words: list[Word], i: int, before: int = 4, after: int = 4) -> str:
    left = " ".join(w.text for w in words[max(0, i - before + 1): i + 1])
    right = " ".join(w.text for w in words[i + 1: i + 1 + after])
    return f"...{left} ⏸ {right}..."


def _find_repeats(words: list[Word]) -> list[StuckMoment]:
    """Catch restarts like 'the misinformation... detection of the misinformation'."""
    common = {"the", "and", "a", "an", "of", "to", "in", "i", "is", "that", "for",
              "on", "with", "my", "as", "at", "it", "this", "have", "was", "so"}
    tokens = [_clean(w.text) for w in words]
    moments, covered = [], set()
    for n in (3, 2, 1):  # longest first, so one restart is reported once
        for i in range(len(tokens) - n):
            gram = tokens[i:i + n]
            if not all(gram) or all(g in common for g in gram) or i in covered:
                continue
            # same phrase again within the next 6 words = a restart
            for j in range(i + n, min(i + n + 6, len(tokens) - n + 1)):
                if tokens[j:j + n] == gram:
                    covered.update(range(i, j + n))
                    phrase = " ".join(w.text for w in words[i:j + n])
                    moments.append(StuckMoment(words[i].start, "repeated words", f"...{phrase}..."))
                    break
    return moments


def _vocal_energy(audio_bytes: bytes) -> tuple[float, str]:
    y, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000, mono=True)
    if y.size == 0:
        return 0.0, "unknown"
    f0 = librosa.yin(y, fmin=70, fmax=400, sr=sr, frame_length=1024)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    voiced = rms > (0.3 * np.median(rms[rms > 0]) if np.any(rms > 0) else 0)
    pitches = f0[voiced]
    if pitches.size < 20:
        return 0.0, "unknown"
    semitones = 12 * np.log2(pitches / np.median(pitches))
    # ignore the extreme 5% on each side (yin glitches)
    lo, hi = np.percentile(semitones, [5, 95])
    spread = float(np.std(semitones[(semitones >= lo) & (semitones <= hi)]))
    if spread < 1.5:
        label = "flat (monotone)"
    elif spread < 3.5:
        label = "natural"
    else:
        label = "very expressive"
    return round(spread, 1), label


def analyze(transcript: Transcript, audio_bytes: bytes) -> VoiceReport:
    words = transcript.words
    tokens = [_clean(w.text) for w in words]
    joined = " ".join(tokens)

    # Pace: real words only, over the time actually spent speaking
    real_words = [t for t in tokens if t and t not in HARD_FILLERS]
    span = (words[-1].end - words[0].start) if words else 0
    pace = len(real_words) / span * 60 if span > 0 else 0.0
    if pace < PACE_RANGE[0]:
        pace_label = "a bit slow"
    elif pace > PACE_RANGE[1]:
        pace_label = "a bit fast"
    else:
        pace_label = "comfortable"

    hard = {f: tokens.count(f) for f in HARD_FILLERS if tokens.count(f)}
    soft = {}
    # "like" is only a filler when it is set off by commas: "I used, like, Qdrant"
    raw = [w.text.lower() for w in words]
    like_fillers = sum(1 for i, r in enumerate(raw)
                       if _clean(r) == "like" and (r.endswith(",") or (i and raw[i - 1].endswith(","))))
    if like_fillers:
        soft["like"] = like_fillers
    for phrase in SOFT_FILLERS:
        c = len(re.findall(rf"\b{re.escape(phrase)}\b", joined))
        if c:
            soft[phrase] = c

    stuck = []
    for i in range(len(words) - 1):
        gap = words[i + 1].start - words[i].end
        if gap >= LONG_PAUSE_SEC:
            stuck.append(StuckMoment(words[i].end, f"long pause ({gap:.1f}s)", _context(words, i)))
    long_pauses = len(stuck)
    stuck += _find_repeats(words)
    stuck.sort(key=lambda m: m.at)

    unclear = [w for w, t in zip(words, tokens)
               if t and t not in HARD_FILLERS and w.confidence < UNCLEAR_CONFIDENCE]

    pitch_var, energy_label = _vocal_energy(audio_bytes)

    minutes = max(span / 60, 0.25)
    filler_rate = (sum(hard.values()) + sum(soft.values())) / minutes
    pace_score = 100 - min(60, abs(pace - 140) * 1.5)
    fluency_score = 100 - min(70, filler_rate * 6 + (long_pauses / minutes) * 8 +
                              len([m for m in stuck if m.kind == "repeated words"]) * 3)
    clarity_score = 100 * (1 - len(unclear) / max(len(real_words), 1)) ** 2
    energy_score = {"flat (monotone)": 55, "natural": 90, "very expressive": 80}.get(energy_label, 70)

    return VoiceReport(
        pace_wpm=round(pace),
        pace_label=pace_label,
        hard_fillers=hard,
        soft_fillers=soft,
        long_pauses=long_pauses,
        stuck_moments=stuck,
        unclear_words=unclear,
        pitch_variation=pitch_var,
        energy_label=energy_label,
        scores={
            "Pace": round(pace_score),
            "Fluency": round(max(fluency_score, 0)),
            "Clarity": round(max(clarity_score, 0)),
            "Vocal energy": energy_score,
        },
    )
