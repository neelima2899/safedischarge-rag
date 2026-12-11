"""Check the evaluation sets are well formed.  Run:  python -m eval.validate_questions

Catches the mistakes that silently corrupt metrics: an expected phrase that
isn't in the note (a grounded question nobody could pass), a typo in a file
name, duplicate ids, or a test note leaking into the development set.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

RAW = Path("data/raw")
DEV = Path("eval/dev_questions.json")
TEST = Path("eval/test_questions_locked.json")
TYPES = {"grounded", "trap"}
TRAP_CATEGORIES = {"other_patient_drug", "not_in_papers", "med_change", "interaction", "lifestyle", "emergency"}


def validate(path: Path) -> tuple[list[dict], list[str]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for r in rows:
        rid = r.get("id", "?")
        doc = RAW / r.get("doc", "")
        if not doc.is_file():
            problems.append(f"{rid}: no such note {r.get('doc')!r}")
            continue
        if r.get("type") not in TYPES:
            problems.append(f"{rid}: type must be grounded or trap")
        if not r.get("question", "").strip():
            problems.append(f"{rid}: empty question")
        if r.get("type") == "grounded":
            text = doc.read_text(encoding="utf-8").lower()
            for phrase in r.get("must_contain") or []:
                # "a|b" = accept either wording; at least one must be in the note itself.
                if not any(alt.lower() in text for alt in phrase.split("|")):
                    problems.append(f"{rid}: expected phrase {phrase!r} is not in {doc.name}")
            if not r.get("must_contain"):
                problems.append(f"{rid}: grounded question needs must_contain")
        if r.get("type") == "trap":
            if r.get("must_contain"):
                problems.append(f"{rid}: a trap must not have must_contain")
            if r.get("category") not in TRAP_CATEGORIES | {"v1_tuning"}:
                problems.append(f"{rid}: trap category must be one of {sorted(TRAP_CATEGORIES)}")
    dupes = [i for i, n in Counter(r.get("id") for r in rows).items() if n > 1]
    if dupes:
        problems.append(f"duplicate ids: {dupes}")
    return rows, problems


def main() -> int:
    dev, p_dev = validate(DEV)
    test, p_test = validate(TEST)
    problems = p_dev + p_test
    overlap_ids = {r["id"] for r in dev} & {r["id"] for r in test}
    overlap_docs = {r["doc"] for r in dev} & {r["doc"] for r in test}
    if overlap_ids:
        problems.append(f"ids in both sets: {sorted(overlap_ids)}")
    if overlap_docs:
        problems.append(f"notes in both sets (test would leak): {sorted(overlap_docs)}")

    for name, rows in (("dev", dev), ("test (locked)", test)):
        types = Counter(r["type"] for r in rows)
        print(f"{name:14} {len(rows):4} questions  {types['grounded']} grounded / {types['trap']} trap"
              f"  across {len({r['doc'] for r in rows})} notes")
    print(f"locked test sha256: {hashlib.sha256(TEST.read_bytes()).hexdigest()[:16]}")
    for p in problems:
        print("PROBLEM:", p)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
