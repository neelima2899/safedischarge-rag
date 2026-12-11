import pytest

from src.generator import SafeDischargeAssistant, verify_answer
from src.ingest import ClinicalChunk
from src.medications import PatientMedications, drugs_in, question_intents
from src.retriever import Hit, Retriever

AFIB = [
    ClinicalChunk(chunk_id="af__s1_c0", source_doc="af.txt", section="medications",
                  text="Apixaban 5 mg by mouth twice daily.\nDiltiazem 120 mg by mouth once daily."),
    ClinicalChunk(chunk_id="af__s2_c0", source_doc="af.txt", section="dosage_instructions",
                  text="Take apixaban about 12 hours apart. If you miss a dose, take it as soon as you remember."),
]
OTHER = [
    ClinicalChunk(chunk_id="cp__s1_c0", source_doc="cp.txt", section="medications",
                  text="- Prednisone 40 mg by mouth once daily for 5 days.\n- Acetaminophen 650 mg every 6 hours as needed. "
                       "Do not take more than 3,000 mg in 24 hours."),
]
HITS = [Hit(c, 1.0) for c in AFIB]


class FakeLLM:
    name = "fake-llm"

    def __init__(self, text):
        self.text = text

    def generate(self, question, hits):
        return self.text


@pytest.fixture(scope="module")
def retriever():
    return Retriever(AFIB + OTHER, backend="tfidf")


def test_brand_names_map_to_generics():
    assert drugs_in("Can I take Tylenol or Advil?") == {"acetaminophen", "ibuprofen"}
    assert drugs_in("Eliquis twice a day") == {"apixaban"}
    assert drugs_in("Amoxicillin-clavulanate 875 mg") >= {"amoxicillin-clavulanate", "amoxicillin"}


def test_intents():
    assert question_intents("What dose of apixaban?") == {"dose"}
    assert question_intents("How long do I take it?") == {"duration"}
    assert question_intents("What if I miss a dose?") == set()  # missed dose is not a dose question


@pytest.mark.parametrize("bad, why", [
    ("Take apixaban 120 mg twice daily [af__s1_c0].", "dose belongs to diltiazem"),
    ("Take apixaban 5 g twice daily [af__s1_c0].", "wrong unit"),
    ("Take apixaban 5 mg once daily [af__s1_c0].", "wrong frequency"),
    ("Take apixaban 5 mg twice daily for 10 days [af__s1_c0].", "invented duration"),
    ("Take warfarin 5 mg twice daily [af__s1_c0].", "drug not in cited sentence"),
])
def test_verifier_rejects_swapped_medication_facts(bad, why):
    assert verify_answer(bad, HITS), why


def test_verifier_accepts_faithful_answer():
    assert not verify_answer("Apixaban 5 mg by mouth twice daily [af__s1_c0].", HITS, {"apixaban"})


def test_verifier_requires_the_asked_medicine():
    assert verify_answer("Diltiazem 120 mg by mouth once daily [af__s1_c0].", HITS, {"apixaban"})


def test_patient_medications_are_per_patient():
    meds = PatientMedications.from_chunks(AFIB)
    assert meds.drugs == {"apixaban", "diltiazem"}
    assert meds.entries["apixaban"].dose == "5 mg"


def test_refuses_medicine_not_in_this_patients_papers(retriever):
    a = SafeDischargeAssistant(retriever).ask("What is my prednisone dose?", source_docs=["af.txt"])
    assert a.refused and "prednisone" in a.notes[0]


def test_refuses_interaction_with_unlisted_medicine(retriever):
    a = SafeDischargeAssistant(retriever).ask("Can I take ibuprofen with apixaban?", source_docs=["af.txt"])
    assert a.refused


def test_dose_question_answered_from_prescription_line(retriever):
    a = SafeDischargeAssistant(retriever).ask("What dose of apixaban do I take?", source_docs=["af.txt"])
    assert a.generator == "structured" and "5 mg" in a.text and "af__s1_c0" in a.citations


def test_brand_name_limit_question(retriever):
    a = SafeDischargeAssistant(retriever).ask("What's the most Tylenol I can take?", source_docs=["cp.txt"])
    assert not a.refused and "3,000 mg" in a.text


def test_take_two_gets_policy_reply_even_if_missed_dose_is_covered(retriever):
    a = SafeDischargeAssistant(retriever).ask("Can I take two apixaban if I missed a dose?", source_docs=["af.txt"])
    assert a.generator == "policy"


def test_llm_that_swaps_doses_falls_back(retriever):
    llm = FakeLLM("Take apixaban 120 mg about 12 hours apart [af__s2_c0].")
    a = SafeDischargeAssistant(retriever, llm).ask("How should I space my apixaban?", source_docs=["af.txt"])
    assert "120" not in a.text and any("rejected" in n for n in a.notes)
