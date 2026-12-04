from src.ingest import chunk_text, detect_section, split_into_sections
from src.readability import flesch_kincaid_grade, split_sentences


def test_markdown_wrapped_headings():
    assert detect_section("## **Discharge Medications**") == ("medications", "")
    assert detect_section("**Side effects**") == ("warning_signs", "")
    assert detect_section("Follow-up:") == ("follow_up", "")


def test_inline_headings_keep_content():
    assert detect_section("Medications: Amoxicillin 875 mg twice daily") == (
        "medications", "Amoxicillin 875 mg twice daily")
    assert detect_section("**Allergies:** Penicillin (rash)") == ("allergies", "Penicillin (rash)")


def test_prose_is_not_a_heading():
    assert detect_section("Medications were reviewed with the patient.") is None
    assert detect_section("Take your medications with food") is None


def test_repeated_heading_starts_new_section_and_drops_heading_text():
    text = "Medications:\nA 10 mg\nMedications:\nB 20 mg"
    secs = split_into_sections(text)
    assert secs == [("medications", "A 10 mg"), ("medications", "B 20 mg")]


def test_chunks_within_limit_and_overlap_on_word_boundary():
    paras = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(6))
    chunks = chunk_text(paras, max_chars=400, overlap_chars=80)
    assert len(chunks) > 1
    for c in chunks[1:]:
        assert c.startswith("...")
        first = c[3:].split()[0]
        assert first in {"word", "Paragraph"} or first.isdigit()


def test_hard_split_not_double_overlapped():
    blob = "x" * 2000
    chunks = chunk_text(blob, max_chars=700, overlap_chars=120)
    assert all(not c.startswith("...") for c in chunks)
    assert all(len(c) <= 700 for c in chunks)


def test_decimal_doses_do_not_split_sentences():
    assert len(split_sentences("Take lisinopril 2.5 mg once daily. See Dr. Rao.")) == 2


def test_bullets_count_as_sentences():
    bullets = "- Take furosemide every morning\n- Weigh yourself daily\n- Avoid salty foods"
    assert len(split_sentences(bullets)) == 3
    # Before the fix, the whole list scored as one long run-on sentence.
    assert flesch_kincaid_grade(bullets) < flesch_kincaid_grade(bullets.replace('\n- ', ' '))


def test_wrapped_prose_line_stays_one_sentence():
    assert len(split_sentences("Weigh yourself every morning\nafter using the bathroom.")) == 1


def test_simple_text_scores_lower_than_clinical():
    simple = "Take one pill each morning. Call us if you feel worse."
    clinical = ("Administer pharmacological therapy contemporaneously with alimentation, "
                "monitoring for idiosyncratic hypersensitivity manifestations.")
    assert flesch_kincaid_grade(simple) < flesch_kincaid_grade(clinical)
