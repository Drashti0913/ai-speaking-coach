"""AI Voice Agent: speaking coach.

Run locally:  streamlit run app.py
"""

import hashlib
import html
import random

import soundfile as sf
import streamlit as st

from voicecoach.coach import CoachError, get_feedback
from voicecoach.limits import try_consume
from voicecoach.questions import QUESTION_SETS, STRUCTURES, all_questions
from voicecoach.pronunciation import PronunciationError, assess
from voicecoach.tts import TTSError, speak
from voicecoach.transcribe import transcribe
from voicecoach.voice_metrics import (HARD_FILLERS, LONG_PAUSE_SEC, SOFT_FILLERS,
                                      UNCLEAR_CONFIDENCE, _clean, analyze)

st.set_page_config(page_title="AI Speaking Coach", page_icon="🎙️", layout="centered")

st.title("🎙️ AI Speaking Coach")
st.caption("Practice real interview questions out loud. Your recording is sent to "
           "speech and AI services (Deepgram, Microsoft Azure, Google Gemini) for analysis "
           "and is never saved by this app. Free demo: up to 5 answers per visit.")

deepgram_key = st.secrets.get("DEEPGRAM_API_KEY", "")
gemini_key = st.secrets.get("GEMINI_API_KEY", "")
azure_key = st.secrets.get("AZURE_SPEECH_KEY", "")
azure_region = st.secrets.get("AZURE_SPEECH_REGION", "")
has_azure = bool(azure_key and azure_region and not azure_key.startswith("paste-"))
SESSION_LIMIT = int(st.secrets.get("SESSION_LIMIT", 5))   # answers per visitor session
DAILY_LIMIT = int(st.secrets.get("DAILY_LIMIT", 40))      # answers per day, whole app
MAX_SECONDS = 180                                          # longest recording we analyze
if not deepgram_key or deepgram_key.startswith("paste-"):
    st.error("Add your DEEPGRAM_API_KEY to .streamlit/secrets.toml to start.")
    st.stop()

# ---------- Pick a question ----------
st.session_state.setdefault("history", [])
cats = list(QUESTION_SETS)
c_cat, c_rand = st.columns([4, 1])
with c_rand:
    st.write("")
    if st.button("🎲 Random", help="Pick a random interview question"):
        cat, q = random.choice(all_questions())
        st.session_state["cat"] = cat
        st.session_state["q_text"] = q.text
with c_cat:
    category = st.selectbox("Question set", cats, key="cat")
q_texts = [q.text for q in QUESTION_SETS[category]]
if st.session_state.get("q_text") not in q_texts:
    st.session_state["q_text"] = q_texts[0]
q_text = st.selectbox("Question", q_texts, key="q_text")
question = next(q for q in QUESTION_SETS[category] if q.text == q_text)

st.markdown(f"### “{question.text}”")
st.caption(f"💡 {question.tip}")
if has_azure:
    q_audio_key = f"q|{question.text}"
    if st.button("🔊 Hear the interviewer ask it"):
        try:
            st.session_state[q_audio_key] = speak(question.text, azure_key, azure_region)
        except TTSError as e:
            st.error(str(e))
    if q_audio_key in st.session_state:
        st.audio(st.session_state[q_audio_key], format="audio/mp3", autoplay=True)

terms_text = st.text_input(
    "Names and terms the AI should know (optional, comma separated)",
    placeholder="Your name, companies, tools, e.g. LOTI AI, ICWSM, Qdrant, RAG",
    help="Helps the AI spell your name, companies and acronyms correctly.",
)
keyterms = [t.strip() for t in terms_text.split(",") if t.strip()]

audio = st.audio_input("Press the mic and answer out loud",
                       key=f"rec|{question.text}")  # new recorder for each question
if audio is None:
    st.stop()

audio_bytes = audio.getvalue()
audio_id = hashlib.sha256(audio_bytes + question.text.encode() +
                          "|".join(keyterms).encode()).hexdigest()

# Run the analysis once per recording (Streamlit reruns the script on every click).
if st.session_state.get("audio_id") != audio_id:
    try:
        seconds = sf.info(__import__("io").BytesIO(audio_bytes)).duration
    except Exception:
        seconds = 0
    if seconds > MAX_SECONDS:
        st.warning(f"That recording is {seconds:.0f} seconds. Please keep answers under "
                   f"{MAX_SECONDS // 60} minutes and try again.")
        st.stop()
    used = st.session_state.setdefault("analyses", 0)
    if used >= SESSION_LIMIT:
        st.warning(f"You've practiced {SESSION_LIMIT} answers this session, which is the limit "
                   "for this free demo. Come back later for more practice!")
        st.stop()
    if not try_consume(DAILY_LIMIT):
        st.warning("The free demo has reached today's practice limit. Please try again tomorrow!")
        st.stop()
    st.session_state.analyses = used + 1
    with st.spinner("Listening to your answer..."):
        try:
            transcript = transcribe(audio_bytes, deepgram_key, keyterms=keyterms)
        except Exception as e:
            st.error(f"Transcription failed ({type(e).__name__}). Try recording again.")
            st.stop()
    if len(transcript.words) < 10:
        st.warning("I couldn't hear enough words. Try again, a little closer to the mic.")
        st.stop()
    with st.spinner("Measuring pace, pauses and vocal energy..."):
        voice = analyze(transcript, audio_bytes)

    pron, pron_error = None, None
    if has_azure:
        with st.spinner("Checking pronunciation word by word..."):
            try:
                pron = assess(audio_bytes, azure_key, azure_region)
            except PronunciationError as e:
                pron_error = str(e)
            except Exception as e:
                pron_error = f"Pronunciation check failed ({type(e).__name__})."

    coach, coach_error = None, None
    if gemini_key and not gemini_key.startswith("paste-"):
        stats = {"pace_wpm": voice.pace_wpm, "filler_words": voice.hard_fillers,
                 "overused_phrases": voice.soft_fillers, "long_pauses": voice.long_pauses,
                 "vocal_energy": voice.energy_label}
        with st.spinner("Reviewing content and grammar..."):
            try:
                coach = get_feedback(transcript.text, stats, gemini_key, known_terms=keyterms,
                                     question=question.text,
                                     structure=STRUCTURES[question.kind])
            except CoachError as e:
                coach_error = str(e)
    record = {"Question": question.text, **voice.scores}
    if pron:
        record["Pronunciation"] = int(pron.overall)
    if coach:
        record["Relevance"] = int(coach.get("relevance_score", 0)) * 10
        record["Grammar"] = int(coach.get("grammar_score", 0)) * 10
    st.session_state.history.append(record)
    st.session_state.update(audio_id=audio_id, transcript=transcript, voice=voice,
                            coach=coach, coach_error=coach_error,
                            pron=pron, pron_error=pron_error, audio_cache={})

transcript = st.session_state.transcript
voice = st.session_state.voice
coach = st.session_state.coach
coach_error = st.session_state.coach_error
pron = st.session_state.pron
pron_error = st.session_state.pron_error
audio_cache = st.session_state.audio_cache


def play(label: str, text: str, rate: str = "0%", key: str = ""):
    """Button that generates speech once, then keeps showing the player."""
    cache_key = f"{rate}|{text}"
    if cache_key not in audio_cache and st.button(label, key=key or cache_key):
        try:
            audio_cache[cache_key] = speak(text, azure_key, azure_region, rate=rate)
        except TTSError as e:
            st.error(str(e))
    if cache_key in audio_cache:
        st.caption(label.replace("🔊 ", ""))
        st.audio(audio_cache[cache_key], format="audio/mp3")

# ---------- Score cards ----------
st.divider()
st.subheader("Your scores")
scores = dict(voice.scores)
if pron:
    scores["Pronunciation"] = int(pron.overall)
if coach:
    scores["Relevance"] = int(coach.get("relevance_score", 0)) * 10
    scores["Grammar"] = int(coach.get("grammar_score", 0)) * 10
cols = st.columns(3)
for i, (name, value) in enumerate(scores.items()):
    cols[i % 3].metric(name, f"{value}/100")

# ---------- How you sounded ----------
st.subheader("🗣️ How you sounded")
c1, c2, c3 = st.columns(3)
c1.metric("Pace", f"{voice.pace_wpm:.0f} wpm", voice.pace_label, delta_color="off")
c2.metric("Filler words", sum(voice.hard_fillers.values()) + sum(voice.soft_fillers.values()))
c3.metric("Vocal energy", voice.energy_label)
st.caption("A comfortable interview pace is about 120 to 160 words per minute. "
           "Vocal energy comes from how much your pitch rises and falls.")

if voice.hard_fillers or voice.soft_fillers:
    parts = [f"**{w}** × {c}" for w, c in {**voice.hard_fillers, **voice.soft_fillers}.items()]
    st.write("Fillers and overused phrases: " + ", ".join(parts))

# ---------- Where you got stuck ----------
st.subheader("⏸️ Where you got stuck")
if voice.stuck_moments:
    for m in voice.stuck_moments[:8]:
        mins, secs = divmod(int(m.at), 60)
        st.markdown(f"- `{mins}:{secs:02d}` **{m.kind}**: {html.escape(m.detail)}")
else:
    st.write("No long pauses or restarts. Nice and smooth!")

# ---------- Clarity ----------
st.subheader("🔍 Words a listener might miss")
if voice.unclear_words:
    chips = " ".join(f"`{w.text.strip('.,')}`" for w in voice.unclear_words[:15])
    st.markdown(chips)
    st.caption("The speech AI was unsure about these words, so a recruiter on a call "
               "might miss them too. Step 3 adds a detailed pronunciation check.")
else:
    st.write("The AI heard every word clearly.")
if coach and coach.get("possible_mishearings"):
    st.caption("Possibly misheard: " + "; ".join(coach["possible_mishearings"]))

# ---------- Pronunciation ----------
st.subheader("🎯 Pronunciation clarity")
if pron:
    p1, p2, p3 = st.columns(3)
    p1.metric("Sound accuracy", f"{pron.accuracy:.0f}/100")
    p2.metric("Flow", f"{pron.fluency:.0f}/100")
    p3.metric("Stress & rhythm", f"{pron.prosody:.0f}/100")
    st.caption("This shows how easily a US listener would catch each word. "
               "It is about clarity, not about losing your accent.")
    if pron.weak_words:
        st.markdown("**Words to practice** (tap to hear them said clearly and slowly):")
        seen = set()
        for i, w in enumerate(pron.weak_words):
            if w.word.lower() in seen or len(seen) >= 6:
                continue
            seen.add(w.word.lower())
            sounds = f" · weak sounds: {', '.join('/' + s + '/' for s in w.weak_sounds[:3])}" if w.weak_sounds else ""
            c_word, c_play = st.columns([2, 3])
            c_word.markdown(f"**{html.escape(w.word)}** — {w.accuracy:.0f}/100{sounds}")
            with c_play:
                play(f"🔊 {w.word}", w.word, rate="-30%", key=f"word{i}")
    else:
        st.write("Every word came through clearly. 🎉")
elif pron_error:
    st.warning(pron_error)
else:
    st.info("Add AZURE_SPEECH_KEY and AZURE_SPEECH_REGION to .streamlit/secrets.toml "
            "for a word-by-word pronunciation check.")

# ---------- Content and grammar ----------
st.subheader("💼 Would a recruiter follow you?")
if coach:
    st.write(coach.get("relevance_summary", ""))
    st.write(coach.get("structure_feedback", ""))
    s1, s2 = st.columns(2)
    with s1:
        st.markdown("**What worked**")
        for p in coach.get("strengths", []):
            st.markdown(f"- {p}")
    with s2:
        st.markdown("**What to improve**")
        for p in coach.get("improvements", []):
            st.markdown(f"- {p}")

    st.subheader("✏️ Grammar fixes")
    fixes = coach.get("grammar_fixes", [])
    if fixes:
        for f in fixes:
            st.markdown(f"- ~~{html.escape(f.get('original', ''))}~~ → "
                        f"**{html.escape(f.get('better', ''))}**  \n"
                        f"  <small>{html.escape(f.get('why', ''))}</small>",
                        unsafe_allow_html=True)
    else:
        st.write("No grammar issues found.")

    st.subheader("⭐ A stronger version of your answer")
    answer = coach.get("stronger_answer", "")
    st.info(answer)
    st.caption("Built only from what you said. Check names and facts before you use it.")
    if has_azure and answer:
        a1, a2 = st.columns(2)
        with a1:
            play("🔊 Hear it (normal speed)", answer, rate="0%", key="ans_normal")
        with a2:
            play("🔊 Practice mode (slower)", answer, rate="-20%", key="ans_slow")
elif coach_error:
    st.warning(f"Content and grammar review is unavailable right now: {coach_error}")
else:
    st.info("Add GEMINI_API_KEY to .streamlit/secrets.toml to get content, grammar "
            "and a stronger rewritten answer.")

# ---------- Transcript with highlights ----------
st.subheader("📝 Your transcript")
soft_words = {w for p in SOFT_FILLERS for w in p.split()}
pieces = []
words = transcript.words
for i, w in enumerate(words):
    t = _clean(w.text)
    text = html.escape(w.text)
    if t in HARD_FILLERS:
        text = f"<span style='background:#FAEEDA;color:#633806;padding:0 3px;border-radius:4px'>{text}</span>"
    elif w.confidence < UNCLEAR_CONFIDENCE:
        text = f"<span style='background:#FCEBEB;color:#791F1F;padding:0 3px;border-radius:4px'>{text}</span>"
    elif t in soft_words:
        text = f"<span style='border-bottom:2px dotted #BA7517'>{text}</span>"
    pieces.append(text)
    if i + 1 < len(words) and words[i + 1].start - w.end >= LONG_PAUSE_SEC:
        pieces.append("<b style='color:#888'> ⏸ </b>")
st.markdown("<div style='line-height:2'>" + " ".join(pieces) + "</div>", unsafe_allow_html=True)
st.caption("🟧 filler word · 🟥 might be unclear · dotted = overused phrase · ⏸ long pause")

# ---------- Practice session ----------
history = st.session_state.history
if history:
    st.divider()
    st.subheader(f"📊 Your practice session ({len(history)} answer{'s' if len(history) > 1 else ''})")
    st.dataframe(history, hide_index=True, width="stretch")
    if len(history) > 1:
        areas = [k for k in history[-1] if k != "Question"]
        first, last = history[0], history[-1]
        changes = [f"{a}: {first[a]} → {last[a]}" for a in areas if a in first]
        st.caption("First answer vs latest answer: " + " · ".join(changes))
    st.caption("Pick another question above and record again. "
               "This list clears when you close the page.")
