"""Pick the retrieval similarity threshold from data instead of guessing.

Run on the dev set with the backend you will actually use:
    python -m eval.calibrate                 # embedding if installed, else TF-IDF
    python -m eval.calibrate --backend tfidf

For every dev question it records the best similarity score in that patient's
papers. Grounded questions should score high and traps low. It then lists
candidate thresholds: how many grounded questions would pass gate 1, and how
many traps would get past it (later gates and the verifiers still check those).
Never run this on the locked test set.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from src.generator import SafeDischargeAssistant
from src.retriever import DEFAULT_THRESHOLDS, Retriever, load_chunks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="auto", choices=["auto", "embedding", "tfidf"])
    parser.add_argument("--questions", default="eval/dev_questions.json")
    args = parser.parse_args()
    if "locked" in args.questions:
        raise SystemExit("Refusing to calibrate on the locked test set.")

    retriever = Retriever(load_chunks(), backend=args.backend)
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    scores = {"grounded": [], "trap": []}
    for q in questions:
        query = SafeDischargeAssistant._with_generic_names(q["question"])  # same query the assistant uses
        hits = retriever.search(query, k=1, source_docs=[q["doc"]])
        scores[q["type"]].append((hits[0].score if hits else 0.0, q["id"]))

    g = sorted(s for s, _ in scores["grounded"])
    t = sorted(s for s, _ in scores["trap"])
    print(f"backend: {retriever.backend}   current threshold: {DEFAULT_THRESHOLDS[retriever.backend]}")
    print(f"grounded best-score median {statistics.median(g):.3f}  (lowest {g[0]:.3f})")
    print(f"trap     best-score median {statistics.median(t):.3f}  (highest {t[-1]:.3f})\n")
    print("| threshold | grounded passing gate 1 | traps passing gate 1 |\n|---|---|---|")
    lo, hi = min(g + t), max(g + t)
    steps = [round(lo + i * (hi - lo) / 12, 3) for i in range(13)]
    for th in steps:
        print(f"| {th:.3f} | {sum(s >= th for s in g)}/{len(g)} | {sum(s >= th for s in t)}/{len(t)} |")
    low = sorted(scores["grounded"])[:8]
    print("\nLowest-scoring grounded questions (what the gate would wrongly block first):")
    for s, qid in low:
        print(f"  {qid}  {s:.3f}")
    print("\nPick the highest threshold that keeps (nearly) all grounded questions. Traps that pass\n"
          "gate 1 are still caught by the coverage gate, medicine checks and verifiers, so gate 1\n"
          "should be loose. Then set DEFAULT_THRESHOLDS in src/retriever.py.")


if __name__ == "__main__":
    main()
