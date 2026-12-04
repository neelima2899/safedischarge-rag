"""Days 8-10: turn the medication and warning sections into structured data.

Rule-based on purpose: every field is copied from the source line, so the
schedule table can never contain a dose the note doesn't have. Anything the
rules can't read is kept as raw text and flagged, never guessed.
"""
from __future__ import annotations

import re

from pydantic import BaseModel

from src.ingest import ClinicalChunk
from src.readability import split_sentences

_DOSE = re.compile(r"(?P<amount>\d+(?:\.\d+)?)\s*(?P<unit>mg|mcg|g|ml|units?|tablets?|puffs?|drops?)\b", re.I)
_FREQUENCY = re.compile(
    r"\b(once|twice|three times|four times)\s+(?:a\s+)?(daily|a day|per day|weekly)\b"
    r"|\bevery\s+\d+(?:\s*(?:to|-)\s*\d+)?\s+hours?\b"
    r"|\bat bedtime\b|\bas needed\b",
    re.I,
)
_TIMING = re.compile(
    r"\b(in the morning|at night|at bedtime|with (?:food|meals|breakfast(?: and dinner)?)|"
    r"before (?:breakfast|meals|bed)|after (?:meals|breakfast))\b",
    re.I,
)
_DURATION = re.compile(r"\bfor\s+(?:\d+\s+more\s+|\d+\s+)?(?:days?|weeks?)\b|\bfor\s+\d+\s+more\s+days\b", re.I)
_LIMIT = re.compile(r"\b(?:do not take |no )?more than [\d,]+\s*(?:mg|mcg|g|units?|tablets?)\s+(?:in|per|a)\s+(?:24 hours|a day|day)\b", re.I)
_ROUTE = re.compile(r"\b(by mouth|under the skin|inhaled|on the skin|in the eye)\b", re.I)
_EMERGENCY = re.compile(r"\b(call 911|call 108|emergency|go to the (?:er|emergency))\b", re.I)
_URGENT = re.compile(r"\b(call your doctor|call (?:the )?clinic|call if|stop the medicine)\b", re.I)


class MedicationEntry(BaseModel):
    name: str
    dose: str | None = None
    frequency: str | None = None
    timing: str | None = None
    route: str | None = None
    duration: str | None = None
    limit: str | None = None  # e.g. "Do not take more than 3,000 mg in 24 hours"
    source_chunk: str
    source_text: str
    needs_review: bool = False


class RedFlag(BaseModel):
    level: str  # "emergency" | "urgent" | "info"
    text: str
    source_chunk: str


def _first(pattern: re.Pattern[str], text: str) -> str | None:
    m = pattern.search(text)
    return m.group(0).strip() if m else None


def parse_medication_line(line: str, chunk_id: str) -> MedicationEntry | None:
    line = line.strip().lstrip("-*• ").strip()
    dose = _DOSE.search(line)
    if not dose:
        return None
    name = line[: dose.start()].strip(" :,-")
    if not name or len(name) > 60:
        return None
    entry = MedicationEntry(
        name=name,
        dose=dose.group(0),
        frequency=", ".join(dict.fromkeys(m.group(0).strip() for m in _FREQUENCY.finditer(line))) or None,
        timing=_first(_TIMING, line),
        route=_first(_ROUTE, line),
        duration=_first(_DURATION, line),
        limit=_first(_LIMIT, line),
        source_chunk=chunk_id,
        source_text=line,
    )
    entry.needs_review = entry.frequency is None  # a dose with no schedule must be checked by a human
    return entry


def extract_medications(chunks: list[ClinicalChunk]) -> list[MedicationEntry]:
    meds: list[MedicationEntry] = []
    for c in chunks:
        if c.section != "medications":
            continue
        for line in c.text.splitlines():
            if line.strip().startswith("..."):
                continue  # overlap text copied from the previous chunk
            entry = parse_medication_line(line, c.chunk_id)
            if entry:
                meds.append(entry)
    return meds


def extract_red_flags(chunks: list[ClinicalChunk]) -> list[RedFlag]:
    flags: list[RedFlag] = []
    for c in chunks:
        if c.section != "warning_signs":
            continue
        for sent in split_sentences(c.text):
            level = "emergency" if _EMERGENCY.search(sent) else "urgent" if _URGENT.search(sent) else "info"
            flags.append(RedFlag(level=level, text=sent.strip(), source_chunk=c.chunk_id))
    order = {"emergency": 0, "urgent": 1, "info": 2}
    return sorted(flags, key=lambda f: order[f.level])
