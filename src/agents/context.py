"""Context assembly: a token budget, priority-ordered admission and data boundaries.

The prompt has three competing consumers: conversation history, retrieved evidence
and room for the answer. ``ContextBudget`` decides what is admitted, in what order,
and records what was left out, so "why was this evidence not used" has an answer.

Token counts are estimates (no tokenizer dependency): one per CJK character plus
one per four other characters. They bound growth and are not billing figures.
"""

from __future__ import annotations

import json
import re

_CJK = re.compile(r"[\u4e00-\u9fff]")
# History and evidence are untrusted text. Strip anything that could imitate our
# own boundary markers before wrapping, and let JSON escaping handle quotes/newlines.
_FORGERY = re.compile(r"<{2,}|>{2,}|EVIDENCE_DATA|HISTORY_DATA", re.I)
_CITATION = re.compile(r"\[E\d+\]")
MIN_USEFUL_TOKENS = 60


def estimate_tokens(text: str) -> int:
    cjk = len(_CJK.findall(text))
    return cjk + (len(text) - cjk + 3) // 4


def neutralize(text: str) -> str:
    return _FORGERY.sub(" ", text)


def clip(text: str, tokens: int) -> tuple[str, bool]:
    """Longest prefix within ``tokens``. The ellipsis marks that text was cut."""
    if estimate_tokens(text) <= tokens:
        return text, False
    room = tokens - 1  # the ellipsis is part of the budget
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if estimate_tokens(text[:mid]) <= room:
            low = mid
        else:
            high = mid - 1
    return text[:low].rstrip() + "…", True


def data_block(label: str, payload) -> str:
    """Wrap data so the model can tell it from instructions; the system prompt names the markers."""
    return f"<<<{label}\n{json.dumps(payload, ensure_ascii=False)}\n{label}>>>"


def strip_citations(answer: str) -> str:
    """Old ``[E1]`` ids belong to an earlier request; keeping them would invite stale citations."""
    return _CITATION.sub("", answer)


class ContextBudget:
    def __init__(self, limit: int = 1800, item_tokens: int = 420, history_share: float = 0.25):
        if limit < MIN_USEFUL_TOKENS or item_tokens < MIN_USEFUL_TOKENS:
            raise ValueError("budget too small to carry any evidence")
        self.limit, self.item_tokens = limit, item_tokens
        self._history_cap = int(limit * history_share)
        self.used = 0
        self._seen: set[str] = set()
        self.stats = {"history_kept": 0, "history_dropped": 0, "evidence_kept": 0,
                      "evidence_truncated": 0, "dropped_duplicate": 0, "dropped_budget": 0}

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def fit_history(self, turns: list[dict]) -> list[dict]:
        """Newest turns first until the history share is full; returned oldest first."""
        kept: list[dict] = []
        spent = 0
        for turn in reversed(turns):
            safe = {"q": neutralize(turn["q"]), "a": neutralize(strip_citations(turn["a"]))}
            cost = estimate_tokens(safe["q"]) + estimate_tokens(safe["a"])
            if spent + cost > self._history_cap:
                break
            kept.append(safe)
            spent += cost
        kept.reverse()
        self.used += spent
        self.stats["history_kept"] += len(kept)
        self.stats["history_dropped"] += len(turns) - len(kept)
        return kept

    def admit(self, records: list[dict]) -> list[dict]:
        """Admit evidence in the order given (best first). Duplicates and overflow are counted, not hidden."""
        admitted: list[dict] = []
        for record in records:
            text = neutralize(record["text"])
            signature = json.dumps([record["source"], text], ensure_ascii=False, sort_keys=True)
            if signature in self._seen:
                self.stats["dropped_duplicate"] += 1
                continue
            allowed = min(self.item_tokens, self.remaining)
            if allowed < MIN_USEFUL_TOKENS:
                self.stats["dropped_budget"] += 1
                continue
            text, cut = clip(text, allowed)
            self._seen.add(signature)
            self.used += estimate_tokens(text)
            self.stats["evidence_kept"] += 1
            self.stats["evidence_truncated"] += cut
            admitted.append({**record, "text": text})
        return admitted

    def manifest(self) -> dict:
        return {"estimated_tokens": True, "limit": self.limit, "used": self.used, **self.stats}
