# AI Speaking Coach

**Live demo:** https://ai-speaking-coach.streamlit.app

Practice interview questions out loud and get measured feedback on pace,
filler words, pauses, vocal energy and word-level pronunciation clarity, plus
content and grammar feedback and a stronger version of your answer spoken
back clearly.

## Status
- [x] Record in the browser and transcribe (Deepgram, keyterm hints for names)
- [x] Pace, filler words, pauses, restarts, vocal energy (librosa)
- [x] Word-by-word pronunciation clarity (Azure Speech Pronunciation Assessment)
- [x] Content, grammar and a stronger answer (Gemini), spoken back (Azure TTS)
- [x] 20 interview questions in 5 sets, question-aware feedback (STAR etc.)
- [x] Practice session table, usage limits
- [x] Deployed on Streamlit Community Cloud

## Run locally
```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then add your keys
streamlit run app.py
```

## Project layout
```
app.py                  Streamlit screen only
voicecoach/
  transcribe.py         speech to text (Deepgram)
  voice_metrics.py      pace, fillers, pauses, restarts, vocal energy
  pronunciation.py      word and sound clarity (Azure)
  coach.py              content, grammar, stronger answer (Gemini)
  tts.py                text to speech (Azure)
  questions.py          interview question bank
  limits.py             per-session and daily usage limits
```

## Privacy
Recordings are processed in memory and not stored by the app. They are sent to
Deepgram (transcription), Microsoft Azure (pronunciation, text to speech) and
Google Gemini (transcript only, for content feedback).
