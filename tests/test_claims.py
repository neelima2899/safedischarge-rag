"""Claim verification, tested on real llama3.2:3b answers from the Task 4 dev run (11 Dec 2026)."""
import pytest

from src.claims import ClaimVerifier
from src.generator import SafeDischargeAssistant
from src.ingest import ClinicalChunk
from src.retriever import Hit, Retriever

CHUNKS = {
    "kn__s1_c0": ClinicalChunk(chunk_id="kn__s1_c0", source_doc="kn.txt", section="medications",
                               text="- Oxycodone 5 mg by mouth every 6 hours as needed for severe pain.\nDo not drive while taking oxycodone."),
    "af__s3_c0": ClinicalChunk(chunk_id="af__s3_c0", source_doc="af.txt", section="warning_signs",
                               text="Call your doctor if your heart rate is over 120 at rest.\nCall 911 if you have bleeding that will not stop, or vomit blood."),
    "af__s4_c0": ClinicalChunk(chunk_id="af__s4_c0", source_doc="af.txt", section="follow_up",
                               text="Cardiology clinic in 4 weeks. Heart monitor will be mailed to you."),
    "ut__s5_c0": ClinicalChunk(chunk_id="ut__s5_c0", source_doc="ut.md", section="follow_up",
                               text="No routine follow-up needed if you feel better in 3 days."),
    "pn__s2_c0": ClinicalChunk(chunk_id="pn__s2_c0", source_doc="pn.md", section="allergies",
                               text="Penicillin (rash) - note: reviewed with team."),
    "db__s3_c0": ClinicalChunk(chunk_id="db__s3_c0", source_doc="db.txt", section="warning_signs",
                               text="Call your doctor if your blood sugar is over 300 two times in a row.\n"
                                    "If your blood sugar is below 70, eat 15 grams of fast sugar, then check again in 15 minutes."),
}
HITS = [Hit(c, 1.0) for c in CHUNKS.values()]

FAITHFUL = [  # real paraphrases the strict scorer marked as failures
    "You should not drive while taking oxycodone [kn__s1_c0].",
    "If you have bleeding that won't stop, or vomit blood, you should call 911 [af__s3_c0].",
    "You will get your heart monitor in the mail [af__s4_c0].",
    "You don't need a follow-up visit if you feel better in 3 days [ut__s5_c0].",
    "You have an allergy to Penicillin [pn__s2_c0].",
]
INVENTED = [
    "You should check your blood sugar every time you eat [db__s3_c0].",  # real g15 hallucination
    "You can drive while taking oxycodone [kn__s1_c0].",                  # negation flipped
    "Take oxycodone with grapefruit juice [kn__s1_c0].",                  # new content
    "This means you should avoid all antibiotics [pn__s2_c0].",           # over-generalised advice
]


@pytest.fixture(scope="module")
def lexical():
    return ClaimVerifier(backend="lexical")


@pytest.mark.parametrize("answer", FAITHFUL)
def test_faithful_paraphrases_pass(lexical, answer):
    assert lexical.check(answer, HITS) == []


@pytest.mark.parametrize("answer", INVENTED)
def test_invented_claims_are_rejected(lexical, answer):
    assert lexical.check(answer, HITS)


def test_each_sentence_is_checked_separately(lexical):
    mixed = FAITHFUL[0] + " " + INVENTED[0]
    problems = lexical.check(mixed, HITS)
    assert len(problems) == 1 and "every" in problems[0]


def test_nli_backend_uses_entailment_score():
    def fake_nli(pairs):  # entails only premises that literally contain "mailed"
        return [{"entailment": 0.9 if "mailed" in p else 0.05, "neutral": 0.05, "contradiction": 0.05}
                for p, _ in pairs]

    v = ClaimVerifier(nli=fake_nli)
    assert v.backend == "nli"
    assert v.check("You will get your heart monitor in the mail [af__s4_c0].", HITS) == []
    assert v.check("Call 911 if you feel tired [af__s3_c0].", HITS)


def test_nli_contradiction_is_rejected():
    def contradicts(pairs):
        return [{"entailment": 0.02, "neutral": 0.08, "contradiction": 0.9} for _ in pairs]

    problems = ClaimVerifier(nli=contradicts).check("You can drive while taking oxycodone [kn__s1_c0].", HITS)
    assert problems and "contradiction" in problems[0]


def test_hallucinating_llm_without_numbers_falls_back_to_copied_answer():
    class FakeLLM:
        name = "fake-llm"

        def generate(self, question, hits):
            return "You should check your blood sugar every time you eat [db__s3_c0]."

    retriever = Retriever(list(CHUNKS.values()), backend="tfidf")
    assistant = SafeDischargeAssistant(retriever, FakeLLM(), ClaimVerifier(backend="lexical"))
    a = assistant.ask("What do I do if my blood sugar is low?", source_docs=["db.txt"])
    assert "every time you eat" not in a.text
    assert any("unsupported claim" in n for n in a.notes)
