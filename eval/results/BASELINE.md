# V1 baseline (Phase 1, Tasks 1-2)

Recorded on 2026-12-11, before any V2 changes. Every V2 result is compared against this.

**Unit tests:** 21 passed.

| Run | Backend | Grounded correct | Grounded answered | Trap refusal | Citations valid | Answer grade | Source grade |
|---|---|---|---|---|---|---|---|
| Extractive, `test_questions.json` | TF-IDF | 15/15 | 15/15 | 10/10 | 15/15 | 5.8 | 5.5 |
| Extractive, `test_questions.json` | Embedding | | | | | | |
| Ollama (llama3.2:3b), `test_questions.json` | Embedding | | | | | | |

**Caveat:** `test_questions.json` was written while the rules were being tuned, so these scores are optimistic. It becomes part of the development set in V2. The real comparison uses the locked test split built in Task 3.

To fill in the embedding rows on a laptop with the full requirements installed:

```bash
python -m eval.run_eval extractive eval/test_questions.json --save eval/results/baseline_v1_embedding.json
python -m eval.run_eval ollama eval/test_questions.json --save eval/results/baseline_v1_ollama.json
```
