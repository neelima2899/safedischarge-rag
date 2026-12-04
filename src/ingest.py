from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, Field


class ClinicalChunk(BaseModel):
    chunk_id: str
    source_doc: str
    section: str
    text: str
    char_count: int = Field(default=0)

    def model_post_init(self, __context: object) -> None:
        if self.char_count == 0:
            self.char_count = len(self.text)


# Heading phrases only (no anchors); anchoring is applied in detect_section so the
# same patterns work for standalone headings ("Medications:") and inline ones
# ("Medications: Furosemide 40 mg ...").
SECTION_PATTERNS: list[tuple[str, str]] = [
    ("allergies", r"(drug\s+)?allerg(y|ies)"),
    ("medications", r"(discharge\s+|home\s+|new\s+)?(medications?|meds|prescriptions?|medication\s+list)"),
    ("dosage_instructions", r"dosage|dosing|how\s+to\s+take(\s+your\s+medicines?)?|administration"),
    (
        "warning_signs",
        r"warning\s+signs?|red\s+flags?|when\s+to\s+(seek\s+(emergency\s+)?care|call(\s+your\s+doctor)?)|side\s+effects",
    ),
    ("follow_up", r"follow[\s-]?up(\s+appointments?)?|appointments?|next\s+steps"),
]

_STANDALONE = [(name, re.compile(rf"^(?:{pat})\s*:?$", re.I)) for name, pat in SECTION_PATTERNS]
# Inline headings must have a colon, so prose like "Medications were reviewed" is not a heading.
_INLINE = [(name, re.compile(rf"^(?:{pat})\s*:\s*(?P<rest>\S.*)$", re.I)) for name, pat in SECTION_PATTERNS]

_MARKUP = "#*_ \t"


def load_document_text(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        import fitz  # PyMuPDF; imported lazily so TXT/MD ingestion works without it

        with fitz.open(file_path) as doc:
            return "\n".join(page.get_text("text") for page in doc)
    if suffix in {".txt", ".md"}:
        return file_path.read_text(encoding="utf-8")
    raise ValueError(f"Unsupported file format: {file_path.suffix}")


def detect_section(line: str) -> tuple[str, str] | None:
    """Return (section_name, inline_content) if the line is a heading, else None."""
    cleaned = line.strip().strip(_MARKUP)
    if not cleaned:
        return None
    if len(cleaned) <= 80:
        for name, pattern in _STANDALONE:
            if pattern.match(cleaned):
                return name, ""
    # Inline form: "**Medications:** Furosemide 40 mg" -> strip markup around the label
    inline_candidate = re.sub(r"^[#*_\s]+", "", line.strip())
    inline_candidate = re.sub(r"^([^:]{1,60}?)[*_]+\s*:", r"\1:", inline_candidate)
    inline_candidate = re.sub(r"^([^:]{1,60}?:)[*_]+", r"\1", inline_candidate)
    for name, pattern in _INLINE:
        m = pattern.match(inline_candidate)
        if m:
            return name, m.group("rest").strip()
    return None


def split_into_sections(raw_text: str) -> list[tuple[str, str]]:
    current_section = "general"
    buffer: list[str] = []
    sections: list[tuple[str, str]] = []

    def flush() -> None:
        content = "\n".join(buffer).strip()
        if content:
            sections.append((current_section, content))

    for line in raw_text.splitlines():
        matched = detect_section(line)
        if matched:
            name, inline_content = matched
            # Every heading starts a new section, even a repeat of the same name,
            # and the heading text itself is never kept as body content.
            flush()
            current_section = name
            buffer = [inline_content] if inline_content else []
        else:
            buffer.append(line)

    flush()
    return sections


def _word_boundary_tail(text: str, n: int) -> str:
    if len(text) <= n:
        return text.strip()
    tail = text[-n:]
    space = tail.find(" ")
    return (tail[space + 1 :] if 0 <= space < len(tail) - 1 else tail).strip()


def chunk_text(text: str, max_chars: int = 700, overlap_chars: int = 120) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    hard_split: set[int] = set()  # indices of pieces that already carry overlap
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = ""
        if len(para) <= max_chars:
            current = para
        else:
            # Hard fallback for very long unbroken blocks: sliding window that
            # already overlaps, so it is excluded from the tail-overlap pass below.
            step = max(1, max_chars - overlap_chars)
            for start in range(0, len(para), step):
                piece = para[start : start + max_chars].strip()
                if piece:
                    hard_split.add(len(chunks))
                    chunks.append(piece)
                if start + max_chars >= len(para):
                    break

    if current:
        chunks.append(current)

    if overlap_chars <= 0 or len(chunks) < 2:
        return chunks

    overlapped = [chunks[0]]
    for i in range(1, len(chunks)):
        if i in hard_split and (i - 1) in hard_split:
            overlapped.append(chunks[i])
            continue
        tail = _word_boundary_tail(chunks[i - 1], overlap_chars)
        overlapped.append(f"...{tail}\n\n{chunks[i]}" if tail else chunks[i])
    return overlapped


def ingest_files(input_dir: Path, output_path: Path) -> list[ClinicalChunk]:
    all_chunks: list[ClinicalChunk] = []
    files: Iterable[Path] = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"}
    )

    for file_path in files:
        raw_text = load_document_text(file_path)
        for sec_idx, (section, sec_text) in enumerate(split_into_sections(raw_text)):
            for chunk_idx, piece in enumerate(chunk_text(sec_text)):
                all_chunks.append(
                    ClinicalChunk(
                        chunk_id=f"{file_path.stem}__s{sec_idx}_c{chunk_idx}",
                        source_doc=file_path.name,
                        section=section,
                        text=piece,
                    )
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for item in all_chunks:
            f.write(item.model_dump_json() + "\n")

    return all_chunks


if __name__ == "__main__":
    chunks = ingest_files(Path("data/raw"), Path("data/processed/chunks.jsonl"))
    print(f"Generated {len(chunks)} chunks -> data/processed/chunks.jsonl")
