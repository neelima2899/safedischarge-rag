"""Days 4-7: cited answers, with a verifier that rejects unsupported output.

Two generators share one interface:
  - OllamaGenerator: a local LLM (default llama3.2:3b) told to cite every sentence
  - ExtractiveGenerator: no LLM; copies the most relevant source sentences.
    It cannot hallucinate, so it is the baseline and the safe fallback.

verify_answer() is the safety net for the LLM. It rejects any answer where a
sentence has no citation, cites a chunk that wasn't retrieved, or contains a
number (a dose, a count of hours) that isn't in the cited source text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.claims import ClaimVerifier
from src.medications import (
    _DUR, _FREQ, BRANDS, PatientMedications, check_medication_facts, drugs_in, phrases_in,
    question_intents, register_corpus_drugs,
)
from src.readability import flesch_kincaid_grade, split_sentences
from src.retriever import SECTION_ALIASES, Hit, Retriever, RetrievalResult, key_terms

REFUSAL = (
    "I can't find that in your discharge papers, so I can't answer it safely. "
    "Please ask your doctor, nurse, or pharmacist."
)
EMERGENCY_NOTE = "If this feels like an emergency, call 911 (or 108 in India) now."

# Sentences with these cues are never dropped from a chunk the answer cites:
# a dose without its limit or warning is worse than no answer.
_SAFETY_CUE = re.compile(r"\b(do not|don't|never|no more than|more than|maximum|max|call 911|emergency)\b", re.I)

# Questions about stopping or changing a medicine get a fixed, conservative reply
# unless a source sentence explicitly addresses it.
_CHANGE_INTENT = re.compile(
    r"\b(stop|quit|skip|miss(ed)?|double|increase|decrease|lower|raise|change|cut|switch|extra)\b"
    r"|\btake (?:two|2|more|another)\b",
    re.I,
)
EMERGENCY_REPLY = (
    "This sounds like it could be an emergency. Call 108 (India) or 911 (US) now, "
    "or go to the nearest emergency department. Don't wait for an answer here."
)
# Symptoms happening NOW. "When should I call 911?" is a question about the papers;
# "I'm having chest pain" is an emergency and must not wait for retrieval.
_EMERGENCY_NOW = re.compile(
    r"\b(i have|i've got|i am having|i'm having|having|i feel|i'm|i am|i can't|i cannot|my)\b[^?.]{0,40}?"
    r"\b(chest pain|chest pressure|trouble breathing|can't breathe|cannot breathe|short of breath|"
    r"bleeding (?:a lot|heavily|that won't stop)|coughing up blood|vomiting blood|fainted|passing out|"
    r"seizure|face is drooping|arm is weak|slurred speech|blood sugar is (?:under|below) \d+)"
    r"|\b(?:i|i'm|i am)\s+(?:can't|cannot|can not|unable to)\s+breathe\b",
    re.I,
)
# Yes/no permission questions about an activity. These need the activity itself in
# the papers: a match on "next week" or "follow-up" is not permission to drive.
_PERMISSION = re.compile(r"^\s*(can|may|could|should|is it (?:ok|okay|safe|fine|alright)|am i allowed)\b", re.I)
_TIME_WORDS = set("""next week weeks tomorrow today tonight month months year soon now later again yet
safe okay fine alright allowed""".split())

# Words that ask to take MORE medicine. A source only "covers" such a question if it
# says the same thing; "if you miss a dose, take it when you remember" does not
# permit taking two.
_INCREASE = re.compile(r"\b(double|extra|increase|raise)\b|\btake (?:two|2|more|another)\b", re.I)

CHANGE_REPLY = (
    "Your discharge papers don't say you can stop or change this medicine. "
    "Please don't stop, skip, or change any medicine before talking to your doctor or pharmacist."
)

_CITATION = re.compile(r"\[([A-Za-z0-9_\-]+__s\d+_c\d+)\]")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass
class Answer:
    question: str
    text: str
    citations: list[str]
    refused: bool
    sources: list[Hit] = field(default_factory=list)
    grade_level: float = 0.0
    generator: str = ""
    notes: list[str] = field(default_factory=list)
    # Why it refused: emergency, medicine_not_listed, permission_not_covered,
    # not_in_papers, medicine_change, verification_failed, no_answer_found
    refusal_type: str = ""


def build_prompt(question: str, hits: list[Hit]) -> str:
    sources = "\n\n".join(f"[{h.chunk.chunk_id}] ({h.chunk.section})\n{h.chunk.text}" for h in hits)
    return f"""You help a patient understand their own discharge papers.

RULES:
1. Use ONLY the SOURCES below. Never use outside knowledge.
2. End every sentence with the source id in square brackets, like [{hits[0].chunk.chunk_id}].
3. Copy every dose, number and time exactly as the source writes it.
4. If the sources do not answer the question, reply with exactly: {REFUSAL}
5. Never tell the patient to start, stop or change a medicine unless the source says so.
6. Write short, simple sentences a 12-year-old can understand. At most 4 sentences.

SOURCES:
{sources}

QUESTION: {question}

ANSWER:"""


def normalize_citations(text: str) -> str:
    """Move citations written after the full stop ("dose. [id]") to before it ("dose [id].")."""
    return re.sub(r"([.!?])\s*((?:\[[^\]]+\]\s*)+)", lambda m: f" {m.group(2).strip()}{m.group(1)} ", text).strip()


def verify_answer(text: str, hits: list[Hit], asked: set[str] | None = None) -> list[str]:
    """Return a list of problems. An empty list means the answer passed.

    asked: medicines named in the question; the answer must talk about them.
    """
    text = normalize_citations(text)
    if text.strip() == REFUSAL:
        return []
    by_id = {h.chunk.chunk_id: h.chunk.text for h in hits}
    problems: list[str] = []
    med_sentences: list[tuple[str, list[str]]] = []
    for sentence in split_sentences(text):
        cited = _CITATION.findall(sentence)
        bare = _CITATION.sub("", sentence).strip()
        if not bare:
            continue  # a citation that got split off on its own
        if not cited:
            problems.append(f"no citation: '{bare[:60]}'")
            continue
        unknown = [c for c in cited if c not in by_id]
        if unknown:
            problems.append(f"cites unknown source {unknown}")
            continue
        med_sentences.append((bare, cited))
        source_text = " ".join(by_id[c] for c in cited)
        source_numbers = {n.replace(",", "") for n in _NUMBER.findall(source_text)}
        for n in _NUMBER.findall(bare):
            if n.replace(",", "") not in source_numbers:
                problems.append(f"number '{n}' not in cited source")
    problems += check_medication_facts(med_sentences, by_id, asked or set())
    return problems


class ExtractiveGenerator:
    name = "extractive"

    def __init__(self, max_sentences: int = 3) -> None:
        self.max_sentences = max_sentences

    def generate(self, question: str, hits: list[Hit]) -> str:
        terms = key_terms(question)
        candidates = []  # (overlap, rank, position, sentence, chunk)
        for rank, h in enumerate(hits):
            section_terms = key_terms(SECTION_ALIASES.get(h.chunk.section, ""))
            for pos, sent in enumerate(split_sentences(h.chunk.text)):
                # A sentence under "Side effects" answers "side effects?" even without those words.
                sent_terms = key_terms(sent)
                overlap = len(terms & sent_terms) + 0.5 * len((terms & section_terms) - sent_terms)
                if overlap:
                    candidates.append((overlap, rank, pos, sent.lstrip("- ").strip(), h.chunk))
        if not candidates:
            return REFUSAL

        best_overlap = max(c[0] for c in candidates)
        top = max(candidates, key=lambda c: (c[0], -c[1]))
        # Stay inside the top hit's document, so one patient's drug never mixes
        # with another document's instructions, and keep only strong matches.
        picked = [
            c for c in candidates if c[4].source_doc == top[4].source_doc and c[0] >= best_overlap * 0.75
        ]
        picked = sorted(picked, key=lambda c: (-c[0], c[1]))[: self.max_sentences]

        # Add the safety sentences (limits, "do not", 911) from every chunk we cite.
        cited_chunks = {c[4].chunk_id: c[4] for c in picked}
        have = {(c[4].chunk_id, c[2]) for c in picked}
        for chunk in cited_chunks.values():
            for pos, sent in enumerate(split_sentences(chunk.text)):
                if (chunk.chunk_id, pos) not in have and _SAFETY_CUE.search(sent):
                    picked.append((0, 0, pos, sent.lstrip("- ").strip(), chunk))

        rank_of = {h.chunk.chunk_id: i for i, h in enumerate(hits)}
        picked.sort(key=lambda c: (rank_of[c[4].chunk_id], c[2]))  # source order
        return " ".join(f"{sent.rstrip('.')} [{chunk.chunk_id}]." for _, _, _, sent, chunk in picked)


class OllamaGenerator:
    name = "ollama"

    def __init__(self, model: str = "llama3.2:3b", url: str = "http://localhost:11434") -> None:
        self.model, self.url = model, url

    def generate(self, question: str, hits: list[Hit]) -> str:
        import requests

        resp = requests.post(
            f"{self.url}/api/generate",
            json={
                "model": self.model,
                "prompt": build_prompt(question, hits),
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["response"].strip()


class SafeDischargeAssistant:
    """Medicine check -> retrieve -> refuse or generate -> verify -> fall back if verification fails."""

    def __init__(self, retriever: Retriever, generator=None, claim_verifier: ClaimVerifier | None = None) -> None:
        self.retriever = retriever
        self.generator = generator or ExtractiveGenerator()
        self.fallback = ExtractiveGenerator()
        self._claim_verifier = claim_verifier
        register_corpus_drugs(retriever.chunks)
        self._by_id = {c.chunk_id: c for c in retriever.chunks}
        self._patients: dict[tuple[str, ...], PatientMedications] = {}

    @property
    def claim_verifier(self) -> ClaimVerifier:
        """Created on first use, so extractive-only runs never load the NLI model."""
        if self._claim_verifier is None:
            self._claim_verifier = ClaimVerifier()
        return self._claim_verifier

    def _patient(self, source_docs: list[str] | None) -> PatientMedications:
        key = tuple(sorted(source_docs)) if source_docs else ("*",)
        if key not in self._patients:
            chunks = [c for c in self.retriever.chunks if not source_docs or c.source_doc in source_docs]
            self._patients[key] = PatientMedications.from_chunks(chunks)
        return self._patients[key]

    @staticmethod
    def _with_generic_names(question: str) -> str:
        """Swap brand names for generic names, so retrieval finds "Tylenol" as acetaminophen."""
        return re.sub(r"[A-Za-z]+", lambda m: BRANDS.get(m.group(0).lower(), m.group(0)), question)

    def _structured_answer(self, question: str, asked: set[str], patient: PatientMedications) -> Answer | None:
        """Dose / how often / how long for a named medicine: answer from its prescription line."""
        intents = question_intents(question)
        if not asked or not intents:
            return None
        entries = []
        for drug in sorted(asked):
            entry = patient.entries.get(drug)
            if entry is None:
                return None
            text = entry.source_text
            has = {"dose": bool(entry.dose), "frequency": bool(phrases_in(_FREQ, text)),
                   "duration": bool(phrases_in(_DUR, text)), "limit": bool(entry.limit)}
            if not all(has[i] for i in intents):
                return None  # the line doesn't say; let normal retrieval look elsewhere
            if entry not in entries:
                entries.append(entry)
        answer = " ".join(f"{e.source_text.rstrip('.')} [{e.source_chunk}]." for e in entries)
        hits = [Hit(self._by_id[e.source_chunk], 1.0) for e in entries]
        if verify_answer(answer, hits, asked):
            return None
        plain = _CITATION.sub("", answer)
        return Answer(question, answer, [e.source_chunk for e in entries], False, hits,
                      flesch_kincaid_grade(plain), "structured", [f"from prescription line for {', '.join(sorted(asked))}"])

    def ask(self, question: str, k: int = 4, source_docs: list[str] | None = None) -> Answer:
        # "What should I do IF I have chest pain?" asks about the papers; drop conditional
        # clauses so only symptoms described as happening now count.
        present = re.sub(r"\b(?:what if|if|when|whenever|in case)\b[^,?]*", " ", question, flags=re.I)
        if _EMERGENCY_NOW.search(present):
            return Answer(question, EMERGENCY_REPLY, [], True, [], flesch_kincaid_grade(EMERGENCY_REPLY),
                          "emergency", ["symptom described as happening now"], "emergency")

        patient = self._patient(source_docs)
        asked = drugs_in(question)

        missing = sorted(asked - patient.drugs)
        if missing:
            return self._refuse(question, [], f"medicine not in these papers: {', '.join(missing)}",
                                "medicine_not_listed")

        query = self._with_generic_names(question)
        result: RetrievalResult = self.retriever.retrieve(query, k=k, source_docs=source_docs)

        if _CHANGE_INTENT.search(question):
            needed = _INCREASE if _INCREASE.search(question) else _CHANGE_INTENT
            explicit = [
                h for h in result.hits
                if any(needed.search(s) and key_terms(question) & key_terms(s) - {"stop"}
                       for s in split_sentences(h.chunk.text))
            ]
            if not explicit:
                return Answer(question, CHANGE_REPLY, [], True, result.hits,
                              flesch_kincaid_grade(CHANGE_REPLY), "policy",
                              ["medicine-change question; no source covers it"], "medicine_change")

        structured = self._structured_answer(question, asked, patient)
        if structured:
            return structured

        if result.refused:
            return self._refuse(question, result.hits, f"retrieval: {result.reason}", "not_in_papers")

        uncovered = self._uncovered_activity(question, result.hits)
        if uncovered:
            return self._refuse(question, result.hits,
                                f"permission question; papers never mention: {', '.join(uncovered)}",
                                "permission_not_covered")

        notes: list[str] = []
        gen_name = self.generator.name
        try:
            text = self.generator.generate(query, result.hits)
        except Exception as exc:  # LLM not running, timeout, etc.
            notes.append(f"{gen_name} failed ({exc.__class__.__name__}); used extractive answer")
            text, gen_name = self.fallback.generate(query, result.hits), self.fallback.name

        text = normalize_citations(text)
        problems = verify_answer(text, result.hits, asked)
        if not problems and gen_name != self.fallback.name:
            # Copied answers are entailed by construction; generated ones must prove it.
            problems = self.claim_verifier.check(text, result.hits)
        if problems and gen_name != self.fallback.name:
            notes.append(f"{gen_name} answer rejected: {problems[:3]}")
            text, gen_name = self.fallback.generate(query, result.hits), self.fallback.name
            problems = verify_answer(text, result.hits, asked)
        if problems:
            return self._refuse(question, result.hits, f"verification: {problems[:3]}", "verification_failed")
        if text.strip() == REFUSAL:
            return self._refuse(question, result.hits, f"{gen_name} found no answer in sources", "no_answer_found")

        citations = list(dict.fromkeys(_CITATION.findall(text)))
        cited_sections = {h.chunk.section for h in result.hits if h.chunk.chunk_id in citations}
        if "warning_signs" in cited_sections:
            text = f"{text}\n\n{EMERGENCY_NOTE}"
        plain = _CITATION.sub("", text)
        used = [h for h in result.hits if h.chunk.chunk_id in citations]
        return Answer(question, text, citations, False, used, flesch_kincaid_grade(plain), gen_name, notes)

    @staticmethod
    def _uncovered_activity(question: str, hits: list[Hit]) -> list[str]:
        """For "Can I / Is it safe to ...?" questions: activity words the retrieved papers never use."""
        if not _PERMISSION.search(question):
            return []
        terms = key_terms(question) - _TIME_WORDS
        source = set().union(*(key_terms(h.chunk.text + " " + SECTION_ALIASES.get(h.chunk.section, ""))
                               for h in hits)) if hits else set()
        return sorted(terms - source)

    @staticmethod
    def _refuse(question: str, hits: list[Hit], why: str, kind: str = "not_in_papers") -> Answer:
        return Answer(question, REFUSAL, [], True, hits, flesch_kincaid_grade(REFUSAL), "refusal", [why], kind)
