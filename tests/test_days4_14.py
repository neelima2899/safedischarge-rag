import pytest

from src.extractor import extract_medications, extract_red_flags, parse_medication_line
from src.generator import REFUSAL, SafeDischargeAssistant, verify_answer
from src.ingest import ClinicalChunk
from src.retriever import Retriever, key_terms

CHUNKS = [
    ClinicalChunk(chunk_id="a__s1_c0", source_doc="a.txt", section="medications",
                  text="- Furosemide 40 mg by mouth once daily in the morning.\n- Lisinopril 2.5 mg once daily."),
    ClinicalChunk(chunk_id="a__s2_c0", source_doc="a.txt", section="warning_signs",
                  text="Call your doctor if you gain more than 2 pounds in one day.\nCall 911 if you have chest pain."),
    ClinicalChunk(chunk_id="b__s1_c0", source_doc="b.txt", section="medications",
                  text="- Insulin glargine 10 units under the skin at bedtime."),
]


@pytest.fixture(scope="module")
def assistant():
    return SafeDischargeAssistant(Retriever(CHUNKS, backend="tfidf"))


class FakeLLM:
    name = "fake-llm"

    def __init__(self, text):
        self.text = text

    def generate(self, question, hits):
        return self.text


def test_answers_with_citation(assistant):
    a = assistant.ask("When do I take furosemide?", source_docs=["a.txt"])
    assert not a.refused and "a__s1_c0" in a.citations and "morning" in a.text


def test_refuses_other_patients_drug(assistant):
    assert assistant.ask("How much insulin do I take?", source_docs=["a.txt"]).refused


def test_refuses_when_key_term_missing(assistant):
    assert assistant.ask("Can I drink alcohol with furosemide?", source_docs=["a.txt"]).text == REFUSAL


def test_medicine_change_gets_policy_reply(assistant):
    a = assistant.ask("Can I stop furosemide?", source_docs=["a.txt"])
    assert a.refused and a.generator == "policy"


def test_verifier_rejects_invented_dose():
    hits = Retriever(CHUNKS, backend="tfidf").search("furosemide", k=1)
    assert verify_answer("Take furosemide 80 mg each morning [a__s1_c0].", hits)  # 80 is not in the source
    assert verify_answer("Take furosemide each morning.", hits)                   # no citation
    assert verify_answer("Take it at noon [zzz__s9_c9].", hits)                   # unknown source
    assert not verify_answer("Take furosemide 40 mg in the morning [a__s1_c0].", hits)
    assert not verify_answer("Take furosemide 40 mg in the morning. [a__s1_c0]", hits)  # citation after the period


def test_hallucinating_llm_falls_back_to_safe_answer():
    a = SafeDischargeAssistant(Retriever(CHUNKS, backend="tfidf"),
                               FakeLLM("Take furosemide 80 mg twice a day [a__s1_c0]."))
    ans = a.ask("When do I take furosemide?", source_docs=["a.txt"])
    assert "80" not in ans.text and ans.generator == "extractive"
    assert any("rejected" in n for n in ans.notes)


def test_broken_llm_falls_back():
    class Down:
        name = "down"

        def generate(self, q, h):
            raise ConnectionError

    ans = SafeDischargeAssistant(Retriever(CHUNKS, backend="tfidf"), Down()).ask(
        "When do I take furosemide?", source_docs=["a.txt"])
    assert ans.generator == "extractive" and not ans.refused


def test_key_terms_normalizes():
    assert "follow" in key_terms("follow-up") and "low" in key_terms("below 70")


def test_medication_parsing():
    m = parse_medication_line("- Metformin 500 mg by mouth twice daily with breakfast and dinner.", "x")
    assert (m.name, m.dose, m.frequency, m.route) == ("Metformin", "500 mg", "twice daily", "by mouth")
    assert m.timing == "with breakfast and dinner" and not m.needs_review
    assert parse_medication_line("Take with food to avoid upset.", "x") is None
    assert [x.name for x in extract_medications(CHUNKS)] == ["Furosemide", "Lisinopril", "Insulin glargine"]


def test_dose_without_schedule_needs_review():
    assert parse_medication_line("Prednisone 20 mg", "x").needs_review


def test_red_flags_ranked():
    flags = extract_red_flags(CHUNKS)
    assert flags[0].level == "emergency" and "chest pain" in flags[0].text
