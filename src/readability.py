from __future__ import annotations

import re

VOWELS = set("aeiouy")

# Abbreviations whose trailing period should not end a sentence.
_ABBREVIATIONS = re.compile(r"\b(Dr|Mr|Mrs|Ms|St|vs|approx|e\.g|i\.e|etc|tab|tabs|cap|caps|mg|mcg|ml|mL|qd|bid|tid|qid|prn|hr|hrs|min)\.", re.I)
_DECIMAL = re.compile(r"(\d)\.(\d)")
# Bullet / numbered list markers at the start of a line.
_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def count_syllables(word: str) -> int:
    cleaned = re.sub(r"[^a-z]", "", word.lower())
    if not cleaned:
        return 0
    if len(cleaned) <= 3:
        return 1

    cleaned = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", cleaned)
    cleaned = re.sub(r"^y", "", cleaned)

    syllables = 0
    prev_vowel = False
    for char in cleaned:
        is_vowel = char in VOWELS
        if is_vowel and not prev_vowel:
            syllables += 1
        prev_vowel = is_vowel

    return max(1, syllables)


def split_sentences(text: str) -> list[str]:
    """Sentence split that tolerates doses ("2.5 mg"), abbreviations and bullet lists."""
    protected = _DECIMAL.sub(r"\1<DOT>\2", text)
    protected = _ABBREVIATIONS.sub(lambda m: m.group(0)[:-1] + "<DOT>", protected)

    # Each list item is its own sentence even without end punctuation; consecutive
    # prose lines are joined so text wrapped mid-sentence (common in PDFs) stays whole.
    blocks: list[str] = []
    prose: list[str] = []
    for line in protected.splitlines():
        if _LIST_ITEM.match(line):
            if prose:
                blocks.append(" ".join(prose))
                prose = []
            blocks.append(_LIST_ITEM.sub("", line).rstrip() + ".")
        elif line.strip():
            prose.append(line.strip())
        elif prose:
            blocks.append(" ".join(prose))
            prose = []
    if prose:
        blocks.append(" ".join(prose))

    sentences = [s.strip() for b in blocks for s in re.split(r"[.!?]+", b) if s.strip()]
    return [s.replace("<DOT>", ".") for s in sentences]


def flesch_kincaid_grade(text: str) -> float:
    sentences = split_sentences(text)
    words = re.findall(r"[A-Za-z0-9'-]+", text)
    word_words = [w for w in words if re.search(r"[A-Za-z]", w)]

    num_sentences = max(1, len(sentences))
    num_words = max(1, len(word_words))
    num_syllables = sum(count_syllables(w) for w in word_words)

    grade = 0.39 * (num_words / num_sentences) + 11.8 * (num_syllables / num_words) - 15.59
    return round(max(0.0, grade), 2)
