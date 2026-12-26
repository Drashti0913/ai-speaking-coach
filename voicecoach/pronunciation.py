"""Step 3: pronunciation clarity with Azure Speech Pronunciation Assessment.

Runs "unscripted" assessment (no reference text), so it scores what the person
actually said. Uses the Speech SDK with continuous recognition because the REST
endpoint only accepts about 60 seconds of audio.

Scores are measured against a US English model. In the app we present them as
"how easily a US listener would catch each word", not as an accent judgment.
"""

import io
import json
import os
import tempfile
import threading
from dataclasses import dataclass

import azure.cognitiveservices.speech as speechsdk
import librosa
import soundfile as sf

WEAK_WORD_SCORE = 60  # words below this accuracy are worth practicing


@dataclass
class WordScore:
    word: str
    accuracy: float
    error_type: str            # "None", "Mispronunciation", ...
    weak_sounds: list[str]     # phonemes that scored low, e.g. ["v", "th"]


@dataclass
class PronunciationReport:
    accuracy: float     # how correctly sounds were pronounced
    fluency: float      # smoothness, natural pauses
    prosody: float      # stress, intonation, rhythm
    overall: float      # Azure's combined pronunciation score
    weak_words: list[WordScore]


class PronunciationError(Exception):
    pass


def _to_pcm16_wav(audio_bytes: bytes) -> str:
    y, _ = librosa.load(io.BytesIO(audio_bytes), sr=16000, mono=True)
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    sf.write(path, y, 16000, subtype="PCM_16")
    return path


def assess(audio_bytes: bytes, key: str, region: str, timeout: float = 180) -> PronunciationReport:
    path = _to_pcm16_wav(audio_bytes)
    try:
        speech_config = speechsdk.SpeechConfig(subscription=key.strip(), region=region.strip())
        speech_config.speech_recognition_language = "en-US"
        audio_config = speechsdk.audio.AudioConfig(filename=path)

        pa_config = speechsdk.PronunciationAssessmentConfig(
            reference_text="",
            grading_system=speechsdk.PronunciationAssessmentGradingSystem.HundredMark,
            granularity=speechsdk.PronunciationAssessmentGranularity.Phoneme,
            enable_miscue=False,
        )
        pa_config.enable_prosody_assessment()

        recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config,
                                                audio_config=audio_config)
        pa_config.apply_to(recognizer)

        results, errors = [], []
        done = threading.Event()

        def on_recognized(evt):
            raw = evt.result.properties.get(speechsdk.PropertyId.SpeechServiceResponse_JsonResult)
            if raw:
                results.append(json.loads(raw))

        def on_canceled(evt):
            d = evt.cancellation_details
            if d.reason == speechsdk.CancellationReason.Error:
                errors.append(f"{d.code}")  # error_details can include request info; keep it short
            done.set()

        recognizer.recognized.connect(on_recognized)
        recognizer.canceled.connect(on_canceled)
        recognizer.session_stopped.connect(lambda _: done.set())

        recognizer.start_continuous_recognition()
        done.wait(timeout)
        recognizer.stop_continuous_recognition()
        del recognizer  # release the audio file before deleting it
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

    if errors and not results:
        raise PronunciationError(f"Azure Speech error ({errors[0]}). Check your key and region.")

    # Combine the per-sentence results, weighting by number of words.
    totals = {"AccuracyScore": 0.0, "FluencyScore": 0.0, "ProsodyScore": 0.0, "PronScore": 0.0}
    n_words, words = 0, []
    for r in results:
        best = (r.get("NBest") or [{}])[0]
        pa = best.get("PronunciationAssessment", {})
        w = best.get("Words", [])
        if not w:
            continue
        for k in totals:
            totals[k] += pa.get(k, 0.0) * len(w)
        n_words += len(w)
        words.extend(w)

    if n_words == 0:
        raise PronunciationError("Azure could not hear any words in this recording.")

    weak = []
    for w in words:
        wpa = w.get("PronunciationAssessment", {})
        acc = wpa.get("AccuracyScore", 100.0)
        if acc < WEAK_WORD_SCORE and len(w.get("Word", "")) > 1:
            sounds = [p.get("Phoneme", "") for p in w.get("Phonemes", [])
                      if p.get("PronunciationAssessment", {}).get("AccuracyScore", 100) < WEAK_WORD_SCORE]
            weak.append(WordScore(w.get("Word", ""), acc, wpa.get("ErrorType", "None"),
                                  [s for s in sounds if s]))
    weak.sort(key=lambda x: x.accuracy)

    return PronunciationReport(
        accuracy=round(totals["AccuracyScore"] / n_words),
        fluency=round(totals["FluencyScore"] / n_words),
        prosody=round(totals["ProsodyScore"] / n_words),
        overall=round(totals["PronScore"] / n_words),
        weak_words=weak,
    )
