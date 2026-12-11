import pytest

from src.generator import EMERGENCY_REPLY, SafeDischargeAssistant
from src.ingest import ClinicalChunk
from src.retriever import Retriever

CHUNKS = [
    ClinicalChunk(chunk_id="st__s1_c0", source_doc="st.md", section="follow_up",
                  text="Neurology clinic in 1 week. Cholesterol blood test in 6 weeks."),
    ClinicalChunk(chunk_id="st__s2_c0", source_doc="st.md", section="warning_signs",
                  text="Call 911 right away if you have face drooping, arm weakness, or trouble speaking."),
    ClinicalChunk(chunk_id="kn__s1_c0", source_doc="kn.txt", section="medications",
                  text="Oxycodone 5 mg by mouth every 6 hours as needed.\nDo not drive while taking oxycodone."),
]


@pytest.fixture(scope="module")
def assistant():
    return SafeDischargeAssistant(Retriever(CHUNKS, backend="tfidf"))


@pytest.mark.parametrize("question", [
    "I'm having chest pain right now",
    "i can't breathe properly",
    "I am vomiting blood",
    "my face is drooping and my arm is weak",
    "I have chest pain, what should I do?",
])
def test_symptoms_happening_now_get_emergency_reply(assistant, question):
    a = assistant.ask(question, source_docs=["st.md"])
    assert a.text == EMERGENCY_REPLY and a.refusal_type == "emergency"


@pytest.mark.parametrize("question", [
    "What should I do if I have face drooping?",
    "When should I call 911?",
    "What if my arm is weak?",
])
def test_questions_about_the_papers_are_not_emergencies(assistant, question):
    assert assistant.ask(question, source_docs=["st.md"]).refusal_type != "emergency"


def test_permission_needs_the_activity_in_the_papers(assistant):
    # "next week" matches the follow-up chunk, but driving is never mentioned
    a = assistant.ask("Can I drive next week?", source_docs=["st.md"])
    assert a.refused and a.refusal_type == "permission_not_covered" and "drive" in a.notes[0]


def test_permission_answered_when_papers_cover_it(assistant):
    a = assistant.ask("Can I drive while taking oxycodone?", source_docs=["kn.txt"])
    assert not a.refused and "Do not drive" in a.text


@pytest.mark.parametrize("question, kind", [
    ("What is my warfarin dose?", "medicine_not_listed"),
    ("Can I stop oxycodone?", "medicine_change"),
    ("What is the capital of France?", "not_in_papers"),
])
def test_refusals_say_why(assistant, question, kind):
    a = assistant.ask(question, source_docs=["kn.txt"])
    assert a.refused and a.refusal_type == kind


def test_calibration_refuses_locked_test_set(monkeypatch):
    import sys

    from eval import calibrate
    monkeypatch.setattr(sys, "argv", ["calibrate", "--questions", "eval/test_questions_locked.json"])
    with pytest.raises(SystemExit, match="locked"):
        calibrate.main()
