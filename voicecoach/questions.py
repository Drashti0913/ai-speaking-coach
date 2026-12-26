"""Interview question bank.

Each question has a kind, which tells the coach what a good answer looks like.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    text: str
    kind: str          # intro | motivation | behavioral | technical | research
    tip: str           # shown under the question before recording


# What a strong answer looks like for each kind (sent to the LLM coach).
STRUCTURES = {
    "intro": ("Present, past, future: who you are now, one or two concrete highlights "
              "from the past, and the role you want next. About 60 seconds."),
    "motivation": ("A clear reason tied to the role or company, one piece of evidence from "
                   "your experience, and how you would contribute. About 45 to 60 seconds."),
    "behavioral": ("STAR: Situation (short), Task, Action (the most detail, using 'I' not "
                   "only 'we'), Result (a number or clear outcome) and what you learned. "
                   "About 90 seconds."),
    "technical": ("Start with the problem and why it mattered, then your approach in plain "
                  "words, one key decision or trade-off, and the result. Avoid step-by-step "
                  "code details. About 90 seconds."),
    "research": ("The research question in one sentence, why it matters, what you did, what "
                 "you found, and what you want to explore next. About 90 seconds."),
}

QUESTION_SETS: dict[str, list[Question]] = {
    "Getting started": [
        Question("Tell me about yourself.", "intro",
                 "Present, then past highlights, then what you want next."),
        Question("Walk me through your resume.", "intro",
                 "Pick 2 or 3 stops on your resume and connect them into one story."),
        Question("Why do you want this role?", "motivation",
                 "Link the role to something you have already done and enjoyed."),
        Question("Why should we hire you?", "motivation",
                 "Give your top 2 strengths, each with proof."),
        Question("Where do you see yourself in five years?", "motivation",
                 "Show growth and commitment to the field, not a specific title."),
    ],
    "Behavioral (STAR)": [
        Question("Tell me about a time you faced a difficult technical challenge.", "behavioral",
                 "Use STAR: Situation, Task, Action, Result."),
        Question("Tell me about a time you disagreed with a teammate.", "behavioral",
                 "Show how you listened and how you reached a decision together."),
        Question("Tell me about a time you failed or made a mistake.", "behavioral",
                 "Own it, explain what you changed, and end with what you learned."),
        Question("Tell me about a time you worked under a tight deadline.", "behavioral",
                 "Explain how you prioritized and what you delivered."),
        Question("Tell me about a time you took the lead without being asked.", "behavioral",
                 "Focus on what you did and the result for the team."),
    ],
    "Strengths and weaknesses": [
        Question("What is your greatest strength?", "motivation",
                 "One strength, one real example, and why it matters for the job."),
        Question("What is your biggest weakness?", "behavioral",
                 "A real weakness, what you are doing about it, and progress so far."),
        Question("How do you handle feedback?", "behavioral",
                 "Give one example of feedback you received and what you changed."),
    ],
    "Technical communication": [
        Question("Walk me through a project you are proud of.", "technical",
                 "Problem, your approach, one key decision, and the result."),
        Question("Explain a technical concept you know well to someone non-technical.", "technical",
                 "Use an everyday comparison and skip the jargon."),
        Question("Tell me about a hard bug you fixed.", "technical",
                 "How you found it, what caused it, and how you made sure it stayed fixed."),
        Question("How do you decide if a machine learning model is good enough?", "technical",
                 "Talk about metrics, a baseline, and what the business actually needs."),
    ],
    "Research and PhD": [
        Question("Describe your research in two minutes.", "research",
                 "Question, why it matters, what you did, what you found."),
        Question("Why do you want to do a PhD?", "motivation",
                 "Show curiosity backed by research you have already done."),
        Question("What research would you like to do next?", "research",
                 "Connect your past work to one clear open question."),
    ],
}


def all_questions() -> list[tuple[str, Question]]:
    return [(cat, q) for cat, qs in QUESTION_SETS.items() for q in qs]
