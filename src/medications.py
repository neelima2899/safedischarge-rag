"""V2 Task 4: medication awareness.

The V1 system matched words, so "What is my prednisone dose?" from a patient
who isn't on prednisone could be answered with another drug's sentence that
happened to contain "dose". This module knows which medicines exist, which
ones *this* patient has, what a question asks about them (dose, frequency,
duration, timing), and checks every medicine fact in an answer against that
same medicine's line in the source.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.extractor import MedicationEntry, parse_medication_line
from src.ingest import ClinicalChunk
from src.readability import split_sentences

# Generic names the system should recognise in questions, even when they are
# not in any note, so it can refuse "What is my warfarin dose?" by name.
COMMON_GENERICS = """
acetaminophen albuterol allopurinol alprazolam amiodarone amlodipine amoxicillin amoxicillin-clavulanate
apixaban aspirin atenolol atorvastatin azithromycin budesonide bupropion carvedilol cefdinir ceftriaxone
celecoxib cephalexin cetirizine ciprofloxacin citalopram clindamycin clonazepam clopidogrel colchicine
dabigatran dexamethasone diazepam diclofenac digoxin diltiazem diphenhydramine doxycycline duloxetine
empagliflozin enoxaparin escitalopram esomeprazole famotidine febuxostat fluconazole fluoxetine
fluticasone furosemide gabapentin glipizide heparin hydrochlorothiazide hydrocodone hydroxychloroquine
ibuprofen insulin iron ketorolac labetalol lamotrigine levetiracetam levofloxacin levothyroxine
lisinopril loratadine lorazepam losartan meloxicam metformin methotrexate methylprednisolone metoclopramide
metoprolol metronidazole montelukast morphine naproxen nifedipine nitrofurantoin nitroglycerin omeprazole
ondansetron oxycodone pantoprazole paracetamol potassium pravastatin prednisolone prednisone pregabalin
propranolol quetiapine ramipril ranitidine rivaroxaban rosuvastatin semaglutide sertraline simvastatin
sitagliptin spironolactone sumatriptan tamsulosin tiotropium tizanidine tramadol trazodone valsartan
vancomycin venlafaxine warfarin zolpidem
""".split()

BRANDS = {
    "tylenol": "acetaminophen", "panadol": "acetaminophen", "crocin": "acetaminophen", "dolo": "acetaminophen",
    "advil": "ibuprofen", "motrin": "ibuprofen", "brufen": "ibuprofen", "aleve": "naproxen",
    "lasix": "furosemide", "eliquis": "apixaban", "xarelto": "rivaroxaban", "coumadin": "warfarin",
    "plavix": "clopidogrel", "lipitor": "atorvastatin", "norvasc": "amlodipine", "glucophage": "metformin",
    "lantus": "insulin", "keflex": "cephalexin", "macrobid": "nitrofurantoin", "protonix": "pantoprazole",
    "flomax": "tamsulosin", "toradol": "ketorolac", "zyloprim": "allopurinol", "colcrys": "colchicine",
    "ventolin": "albuterol", "proair": "albuterol", "spiriva": "tiotropium", "augmentin": "amoxicillin-clavulanate",
    "zestril": "lisinopril", "toprol": "metoprolol", "cardizem": "diltiazem", "lovenox": "enoxaparin",
    "oxycontin": "oxycodone", "percocet": "oxycodone", "deltasone": "prednisone",
}

_DOSE = re.compile(r"(?P<amount>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>mg|mcg|g|ml|units?|tablets?|puffs?|drops?)\b", re.I)
_FREQ = re.compile(
    r"\b(?:once|twice|three times|four times)\s+(?:a\s+)?(?:daily|a day|per day|weekly)\b"
    r"|\bevery\s+\d+(?:\s*(?:to|-)\s*\d+)?\s+hours?\b|\bas needed\b",
    re.I,
)
_DUR = re.compile(r"\bfor\s+(?:\d+\s+(?:more\s+)?)(?:days?|weeks?)\b|\buntil the \w+ (?:passes|settles|ends)\b", re.I)

INTENTS = {
    "dose": re.compile(r"\b(dose|dosage|how much|how many (?:mg|units|pills|tablets)|strength|mg)\b", re.I),
    "frequency": re.compile(r"\bhow often\b|\bhow many times\b", re.I),
    "duration": re.compile(r"\bhow long\b|\bhow many (?:more )?(?:days|weeks)\b|\buntil when\b", re.I),
    "limit": re.compile(r"\b(?:the most|maximum|max|limit|too much)\b", re.I),
}
# "What if I miss a dose?" is about a missed dose, not about the dose amount.
_MISSED = re.compile(r"\bmiss(?:ed)?\b", re.I)


def _norm_amount(amount: str) -> str:
    return amount.replace(",", "")


def _norm_unit(unit: str) -> str:
    unit = unit.lower()
    return unit[:-1] if unit.endswith("s") and unit not in {"mcg"} else unit


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:-[a-z]+)*", text.lower())


def drugs_in(text: str) -> set[str]:
    """Generic names mentioned in text, with brand names mapped to generics."""
    found: set[str] = set()
    for w in _words(text):
        parts = [w, *w.split("-")] if "-" in w else [w]
        for p in parts:
            if p in BRANDS:
                found.add(BRANDS[p])
            elif p in LEXICON:
                found.add(p)
    # A combination name also counts as each of its parts.
    for d in list(found):
        if "-" in d:
            found.update(d.split("-"))
    return found


def question_intents(question: str) -> set[str]:
    if _MISSED.search(question):
        return set()
    return {name for name, pattern in INTENTS.items() if pattern.search(question)}


def doses_in(text: str) -> set[tuple[str, str]]:
    return {(_norm_amount(m["amount"]), _norm_unit(m["unit"])) for m in _DOSE.finditer(text)}


def phrases_in(pattern: re.Pattern[str], text: str) -> set[str]:
    return {re.sub(r"\s+", " ", m.group(0).lower()) for m in pattern.finditer(text)}


LEXICON: set[str] = set(COMMON_GENERICS)


@dataclass
class PatientMedications:
    """Everything known about one patient's medicines, built from their chunks only."""

    drugs: set[str]
    entries: dict[str, MedicationEntry]  # generic name -> the line that prescribes it

    @classmethod
    def from_chunks(cls, chunks: list[ClinicalChunk]) -> "PatientMedications":
        drugs: set[str] = set()
        entries: dict[str, MedicationEntry] = {}
        for c in chunks:
            drugs |= drugs_in(c.text)
            for line in c.text.splitlines():
                if line.strip().startswith("..."):
                    continue
                entry = parse_medication_line(line, c.chunk_id)
                if not entry:
                    continue
                for d in drugs_in(entry.name):
                    entries.setdefault(d, entry)
        return cls(drugs, entries)


def register_corpus_drugs(chunks: list[ClinicalChunk]) -> None:
    """Add medicine names found on prescription lines (e.g. a new drug in a new note) to the lexicon."""
    for c in chunks:
        for line in c.text.splitlines():
            entry = parse_medication_line(line, c.chunk_id)
            if entry:
                first = _words(entry.name)
                if first:
                    LEXICON.add(first[0])


def check_medication_facts(answer_sentences: list[tuple[str, list[str]]],
                           chunk_text: dict[str, str],
                           asked: set[str]) -> list[str]:
    """Verify medicine facts sentence by sentence.

    answer_sentences: (sentence without citations, cited chunk ids)
    For every medicine named in a sentence, each dose (amount + unit), frequency
    and duration in that sentence must appear in a cited source sentence that
    names the same medicine. This catches an LLM pairing apixaban with
    diltiazem's 120 mg, or "twice daily" with a once-daily drug.
    """
    problems: list[str] = []
    mentioned: set[str] = set()
    for sentence, cited in answer_sentences:
        named = drugs_in(sentence)
        mentioned |= named
        if not named:
            continue
        source_sents = [s for cid in cited for s in split_sentences(chunk_text.get(cid, ""))]
        for drug in named:
            same_drug = " ".join(s for s in source_sents if drug in drugs_in(s))
            if not same_drug:
                problems.append(f"'{drug}' is not in the cited source sentence")
                continue
            for amount, unit in doses_in(sentence) - doses_in(same_drug):
                problems.append(f"{drug} {amount} {unit} does not match the source")
            for label, pattern in (("frequency", _FREQ), ("duration", _DUR)):
                for phrase in phrases_in(pattern, sentence) - phrases_in(pattern, same_drug):
                    problems.append(f"{drug} {label} '{phrase}' does not match the source")
    if asked and not (asked & mentioned):
        problems.append(f"answer never mentions {', '.join(sorted(asked))}")
    return problems
