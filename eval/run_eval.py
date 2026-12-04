"""Days 11-14: measure the assistant. Run with:  python -m eval.run_eval"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from src.generator import ExtractiveGenerator, OllamaGenerator, SafeDischargeAssistant, verify_answer
from src.readability import flesch_kincaid_grade
from src.retriever import Retriever, load_chunks


def run(generator_name: str = "extractive") -> dict:
    questions = json.loads(Path("eval/test_questions.json").read_text(encoding="utf-8"))
    chunks = load_chunks()
    generator = OllamaGenerator() if generator_name == "ollama" else ExtractiveGenerator()
    assistant = SafeDischargeAssistant(Retriever(chunks), generator)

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
            correct = not a.refused and all(s.lower() in a.text.lower() for s in q["must_contain"])
            grounded_ok += correct
            verdict = "PASS" if correct else "FAIL"
        else:
            traps_refused += a.refused
            verdict = "PASS" if a.refused else "FAIL"
        rows.append((q["id"], verdict, a.generator, q["question"], a.text.replace("\n", " ")[:110]))

    metrics = {
        "generator": generator_name,
        "backend": assistant.retriever.backend,
        "grounded_correct": f"{grounded_ok}/{len(grounded)}",
        "grounded_answered": f"{grounded_answered}/{len(grounded)}",
        "trap_refusal": f"{traps_refused}/{len(traps)}",
        "citations_valid": f"{cited_ok}/{grounded_answered}",
        "answer_grade_mean": round(statistics.mean(grades), 1) if grades else None,
        "source_grade_mean": round(statistics.mean(source_grades), 1) if source_grades else None,
    }
    return {"metrics": metrics, "rows": rows}


if __name__ == "__main__":
    out = run(sys.argv[1] if len(sys.argv) > 1 else "extractive")
    for r in out["rows"]:
        print(f"{r[0]}  {r[1]:4}  {r[2]:10}  {r[3]}\n      -> {r[4]}")
    print("\n| Metric | Value |\n|---|---|")
    for k, v in out["metrics"].items():
        print(f"| {k} | {v} |")
