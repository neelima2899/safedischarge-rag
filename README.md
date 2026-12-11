# SafeDischarge 💊

An offline assistant that answers patients' questions about **their own** discharge papers. Every sentence it gives cites its source, and when the papers don't contain the answer, it refuses instead of guessing.

> ⚠️ Portfolio project with **synthetic data only**. Not medical advice and not for clinical use.

## Why
Patients leave hospital confused about doses, side effects and warning signs. A general chatbot can invent a dose that looks plausible. SafeDischarge is built so that it can't.

## How it works
```
question ─► retrieve from this patient's papers only
             ├─ gate 1: similarity too low?            ─► refuse
             ├─ gate 2: key terms missing from sources? ─► refuse
             └─ stop/skip/change-medicine question?     ─► "don't change without your doctor"
          ─► generate (local LLM via Ollama, or extractive)
          ─► verify: every sentence cited? every number present in the cited source?
             └─ fails ─► fall back to extractive answer, or refuse
          ─► answer + citations + reading grade (+ 911 note if a warning sign is cited)
```

| Module | Role |
|---|---|
| `src/ingest.py` | Splits PDF/TXT/MD into clinical sections (medications, allergies, dosage, warning signs, follow-up), then chunks them |
| `src/retriever.py` | Sentence-transformers + FAISS (TF-IDF fallback), per-patient filter, two refusal gates |
| `src/generator.py` | Ollama or extractive generator, citation and number verifier, safe fallbacks |
| `src/extractor.py` | Medication schedule table (dose, frequency, timing, limit) and ranked red flags |
| `src/readability.py` | Flesch-Kincaid grade with a dose-aware sentence splitter |
| `eval/run_eval.py` | 15 grounded and 10 trap questions with metrics |
| `app.py` | Streamlit UI: ask, medicine table, warning signs |

## Run it
```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.ingest               # data/raw -> data/processed/chunks.jsonl
python -m pytest -q tests          # 21 tests
python -m eval.run_eval            # extractive baseline
streamlit run app.py
```
Optional local LLM: install [Ollama](https://ollama.com), run `ollama pull llama3.2:3b`, then `python -m eval.run_eval ollama` and switch on "Use local LLM" in the app.

## Results
Fill this table in with your own runs. Report the held-out set separately from the tuning set.

| Setup | Grounded correct | Trap refusals | Citations valid | Answer grade |
|---|---|---|---|---|
| TF-IDF + extractive (tuning set) | 15/15 | 10/10 | 15/15 | 5.8 |
| Embeddings + extractive (held-out set) | | | | |
| Embeddings + Llama 3.2 3B (held-out set) | | | | |

## Limitations
- The evaluation set is small and synthetic, and the first one was used while building the rules, so its scores are optimistic.
- The TF-IDF backend only matches words, not meaning (for example, "heart" vs "cardiology").
- The extractor is rule-based and handles common English discharge formats only.

## How this was built
Built by Neelima Donkada with Claude (Anthropic) as an AI pair programmer. I set the goals, safety requirements and evaluation plan, reviewed and merged every change, and ran all experiments on my own machine. Commits co-authored by Claude are marked in the history.
