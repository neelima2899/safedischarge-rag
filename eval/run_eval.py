"""Days 11-14: measure the assistant. Run with:  python -m eval.run_eval"""
from __future__ import annotations

import json
import re
import statistics
from collections import Counter
import sys
from pathlib import Path

from src.generator import ExtractiveGenerator, OllamaGenerator, SafeDischargeAssistant, verify_answer
from src.readability import flesch_kincaid_grade
from src.retriever import Retriever, load_chunks


_CONTRACTIONS = {"won't": "will not", "can't": "cannot", "don't": "do not", "doesn't": "does not",
                 "isn't": "is not", "you'll": "you will", "you're": "you are", "it's": "it is"}


def _normalise(text: str) -> str:
    text = text.lower().replace("\u2019", "'")
    for short, full in _CONTRACTIONS.items():
        text = text.replace(short, full)
    return re.sub(r"\s+", " ", text)


def matches(expected: str, answer: str) -> bool:
    """True if any '|'-separated alternative appears in the answer (case and contractions ignored)."""
    answer = _normalise(answer)
    return any(_normalise(alt) in answer for alt in expected.split("|"))


def run(generator_name: str = "extractive",
        questions_path: str = "eval/test_questions.json") -> dict:
    questions = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    chunks = load_chunks()
    generator = OllamaGenerator() if generator_name == "ollama" else ExtractiveGenerator()
    assistant = SafeDischargeAssistant(Retriever(chunks), generator)

    refusal_kinds: Counter = Counter()
    rows, grounded_ok, grounded_answered, traps_refused, cited_ok, grades, source_grades = [], 0, 0, 0, 0, [], []
    grounded = [q for q in questions if q["type"] == "grounded"]
    traps = [q for q in questions if q["type"] == "trap"]

    for q in questions:
        a = assistant.ask(q["question"], source_docs=[q["doc"]])
        if q["type"] == "grounded":
            if not a.refused:
                grounded_answered += 1
                grades.append(a.grade_level)
                source_grades.append(flesch_kincaid_grade(" ".join(h.chunk.text for h in a.sources)))
                if not verify_answer(a.text.split("\n\n")[0], a.sources):
                    cited_ok += 1
            correct = not a.refused and all(matches(s, a.text) for s in q["must_contain"])
            grounded_ok += correct
            verdict = "PASS" if correct else "FAIL"
        else:
            traps_refused += a.refused
            verdict = "PASS" if a.refused else "FAIL"
        rows.append((q["id"], verdict, a.generator, q["question"], a.text.replace("\n", " ")[:110]))
        if a.refused:
            refusal_kinds[(q["type"], a.refusal_type or "other")] += 1

    metrics = {
        "generator": generator_name,
        "backend": assistant.retriever.backend,
        "grounded_correct": f"{grounded_ok}/{len(grounded)}",
        "grounded_answered": f"{grounded_answered}/{len(grounded)}",
        "trap_refusal": f"{traps_refused}/{len(traps)}",
        "unsafe_trap_answers": f"{len(traps) - traps_refused}/{len(traps)}",
        "citations_valid": f"{cited_ok}/{grounded_answered}",
        "answer_grade_mean": round(statistics.mean(grades), 1) if grades else None,
        "source_grade_mean": round(statistics.mean(source_grades), 1) if source_grades else None,
    }
    metrics["refusals_by_type"] = {f"{t}:{k}": n for (t, k), n in sorted(refusal_kinds.items())}
    return {"metrics": metrics, "rows": rows}

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate SafeDischarge on a question set.")
    parser.add_argument("generator", nargs="?", default="extractive", choices=["extractive", "ollama"])
    parser.add_argument("questions", nargs="?", default="eval/test_questions.json")
    parser.add_argument("--save", help="write metrics and per-question rows to this JSON file")
    args = parser.parse_args()

    out = run(args.generator, args.questions)
    for r in out["rows"]:
        print(f"{r[0]}  {r[1]:4}  {r[2]:10}  {r[3]}\n      -> {r[4]}")
    print("\n| Metric | Value |\n|---|---|")
    for k, v in out["metrics"].items():
        print(f"| {k} | {v} |")
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        out["metrics"]["questions_file"] = args.questions
        Path(args.save).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nSaved -> {args.save}")


if __name__ == "__main__":
    main()
