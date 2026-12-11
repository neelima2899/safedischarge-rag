"""V2 Task 5: claim-level semantic verification.

Task 4 checks medicine facts (dose, unit, frequency, duration). But an LLM can
also invent instructions that contain no numbers or drug names:

    "You should check your blood sugar every time you eat [diabetes__s3_c0]."

The note says "before breakfast and at bedtime". Every word is plausible and the
citation id is real, so the earlier checks pass. This module asks, for each
sentence (claim), whether the text it cites actually *says* it.

Backends:
  - "nli": a small natural-language-inference model from Hugging Face. It scores
    whether a premise (the cited text) entails, contradicts or is neutral to a
    hypothesis (the claim). Only "entails" passes.
  - "lexical": no model. The claim's content words must appear in the cited
    text, and a claim must not flip a negation ("Do not drive" -> "You can drive").
    Weaker, but needs no download, so it runs in CI and when offline.

Extractive and structured answers are copied from the source, so only LLM
answers go through this check.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from src.readability import split_sentences
from src.retriever import SECTION_ALIASES, Hit, key_terms

DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"

_CITATION = re.compile(r"\[([A-Za-z0-9_\-]+__s\d+_c\d+)\]")
_NEGATION = re.compile(r"\b(not|no|never|don't|do not|doesn't|cannot|can't|won't|avoid|stop)\b", re.I)
# Words an LLM adds when rephrasing that carry no claim of their own.
_FILLER = set("""should need means mean make sure important remember also okay please here
have you'll you're your this that will don won isn aren doesn didn""".split())
# Absolute words are a classic hallucination ("check every time you eat"): a claim
# may only use one if the cited text does too.
_ABSOLUTE = re.compile(r"\b(every|always|never|all|any|anytime|whenever|forever)\b", re.I)


@dataclass
class ClaimCheck:
    claim: str
    supported: bool
    score: float
    reason: str = ""


def _claims(text: str) -> list[tuple[str, list[str]]]:
    out = []
    for sentence in split_sentences(text):
        cited = _CITATION.findall(sentence)
        bare = _CITATION.sub("", sentence).strip()
        if bare:
            out.append((bare, cited))
    return out


def _negated(text: str) -> bool:
    return bool(_NEGATION.search(text))


class ClaimVerifier:
    def __init__(self, backend: str = "auto", model_name: str = DEFAULT_NLI_MODEL,
                 entail_threshold: float = 0.5, lexical_threshold: float = 0.75, nli=None) -> None:
        """nli: optional callable(list[(premise, hypothesis)]) -> list[dict label->prob], for tests."""
        self.entail_threshold = entail_threshold
        self.lexical_threshold = lexical_threshold
        self._nli = nli
        self.model_name = model_name
        self.backend = "nli" if nli else backend
        if self.backend == "auto":
            self.backend = "nli" if self._load_model() else "lexical"
        elif self.backend == "nli" and not self._nli and not self._load_model():
            raise RuntimeError(f"Could not load NLI model {model_name}")

    def _load_model(self) -> bool:
        try:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(self.model_name)
        except Exception:  # package missing, no network, etc.
            return False
        labels = [model.config.id2label[i].lower() for i in range(len(model.config.id2label))]

        def predict(pairs):
            out = []
            for logits in model.predict(pairs):
                exps = [math.exp(x - max(logits)) for x in logits]
                total = sum(exps)
                out.append({lab: e / total for lab, e in zip(labels, exps)})
            return out

        self._nli = predict
        return True

    # ---- one claim -------------------------------------------------------
    def _premises(self, cited: list[str], by_id: dict[str, str]) -> list[str]:
        texts = [by_id[c] for c in cited if c in by_id]
        sentences = [s for t in texts for s in split_sentences(t)]
        return sentences + texts  # single sentences and the whole cited chunk

    def _check_negation(self, claim: str, premises: list[str]) -> str:
        terms = key_terms(claim)
        best = max(premises, key=lambda p: len(terms & key_terms(p)), default="")
        if best and _negated(claim) != _negated(best):
            return "negation differs from the cited sentence"
        return ""

    def check_claim(self, claim: str, cited: list[str], by_id: dict[str, str],
                    sections: dict[str, str] | None = None) -> ClaimCheck:
        sections = sections or {}
        premises = self._premises(cited, by_id)
        if not premises:
            return ClaimCheck(claim, False, 0.0, "no cited text")
        negation_problem = self._check_negation(claim, premises)

        if self.backend == "nli":
            results = self._nli([(p, claim) for p in premises])
            best = max(results, key=lambda r: r.get("entailment", 0.0))
            score = best.get("entailment", 0.0)
            if score < self.entail_threshold:
                label = max(best, key=best.get)
                return ClaimCheck(claim, False, score, f"cited text does not entail it ({label})")
            # Trust a confident entailment over the negation heuristic.
            return ClaimCheck(claim, True, score)

        terms = key_terms(claim) - _FILLER
        # The cited section's own name counts as support ("visit" under "Next steps").
        labels = " ".join(SECTION_ALIASES.get(sections.get(c, ""), "") for c in cited)
        source_terms = set().union(*(key_terms(p) for p in premises)) | key_terms(labels)
        source_text = " ".join(premises)
        absolutes = {w.lower() for w in _ABSOLUTE.findall(claim)} - {w.lower() for w in _ABSOLUTE.findall(source_text)}
        if absolutes:
            return ClaimCheck(claim, False, 0.0, f"absolute word not in cited text: {', '.join(sorted(absolutes))}")
        score = len(terms & source_terms) / len(terms) if terms else 1.0
        if score < self.lexical_threshold:
            missing = sorted(terms - source_terms)
            return ClaimCheck(claim, False, score, f"words not in cited text: {', '.join(missing)}")
        if negation_problem:
            return ClaimCheck(claim, False, score, negation_problem)
        return ClaimCheck(claim, True, score)

    # ---- a whole answer --------------------------------------------------
    def check(self, text: str, hits: list[Hit]) -> list[str]:
        """Problems for every unsupported claim. Empty list = every claim is supported."""
        by_id = {h.chunk.chunk_id: h.chunk.text for h in hits}
        sections = {h.chunk.chunk_id: h.chunk.section for h in hits}
        problems = []
        for claim, cited in _claims(text):
            result = self.check_claim(claim, cited, by_id, sections)
            if not result.supported:
                problems.append(f"unsupported claim '{claim[:60]}': {result.reason}")
        return problems
