"""Deterministic context selection using questions and retrieved source text only."""

import math
from dataclasses import asdict, dataclass

from config import MAX_INPUT_LENGTH, MAX_QUESTION_CHARACTERS
from retrieval import BM25, build_rag_input

STRATEGIES = {
    "M3-A": "Original round-robin baseline",
    "M3-B": "Top-1 passage",
    "M3-C": "Rank-priority allocation",
    "M3-D": "Rank-weighted allocation",
    "M3-E": "Relevant chunks",
}


@dataclass(frozen=True)
class ContextConfig:
    strategy: str = "M3-A"
    top_k: int = 3
    max_input_length: int = 512
    weights: tuple = (0.7, 0.2, 0.1)
    chunk_tokens: int = 225
    overlap_tokens: int = 40

    def __post_init__(self):
        if self.strategy not in STRATEGIES:
            raise ValueError("Unknown context strategy.")
        if type(self.top_k) is not int or self.top_k not in (1, 2, 3):
            raise ValueError("Top-k must be 1, 2 or 3.")
        if self.strategy == "M3-A" and self.top_k != 3:
            raise ValueError("M3-A requires the original top-k of 3.")
        if self.strategy == "M3-B" and self.top_k != 1:
            raise ValueError("M3-B requires top-k 1.")
        if self.max_input_length != MAX_INPUT_LENGTH:
            raise ValueError("Only 512-token inputs are evaluated and supported here.")
        if len(self.weights) != 3 or any(not math.isfinite(w) or w <= 0 for w in self.weights):
            raise ValueError("Provide three finite, positive rank weights.")
        if (type(self.chunk_tokens) is not int or type(self.overlap_tokens) is not int
                or not 32 <= self.chunk_tokens <= 512 or not 0 <= self.overlap_tokens < self.chunk_tokens):
            raise ValueError("Require chunk size 32–512 and overlap smaller than the chunk.")

    def to_dict(self):
        return asdict(self)


@dataclass
class ContextInput:
    input_ids: list
    evidence: list
    segments: list
    prompt_text: str
    context_text: str
    available_context_tokens: int
    unused_tokens: int
    warning: str
    config: ContextConfig


def validation_grid():
    """Predeclared candidates; test results must not change this grid."""
    return {
        "M3-A": ContextConfig(),
        "M3-B": ContextConfig("M3-B", top_k=1),
        "M3-C-k2": ContextConfig("M3-C", top_k=2),
        "M3-C": ContextConfig("M3-C"),
        "M3-D-70-20-10": ContextConfig("M3-D"),
        "M3-D-60-30-10": ContextConfig("M3-D", weights=(0.6, 0.3, 0.1)),
        "M3-D-80-15-5": ContextConfig("M3-D", weights=(0.8, 0.15, 0.05)),
        "M3-E-200-30": ContextConfig("M3-E", chunk_tokens=200, overlap_tokens=30),
        "M3-E-225-40": ContextConfig("M3-E"),
        "M3-E-250-50": ContextConfig("M3-E", chunk_tokens=250, overlap_tokens=50),
    }


def weighted_allocation(lengths, budget, weights):
    """Capped proportional allocation with deterministic largest remainders."""
    allocated = [0] * len(lengths)
    remaining = min(budget, sum(lengths))
    while remaining > 0:
        active = [i for i, length in enumerate(lengths) if allocated[i] < length]
        total_weight = sum(weights[i] for i in active)
        quotas = {i: remaining * weights[i] / total_weight for i in active}
        grants = {i: min(lengths[i] - allocated[i], math.floor(quotas[i])) for i in active}
        for i, n in grants.items():
            allocated[i] += n
            remaining -= n
        # Ties follow rank; saturation is handled by the next proportional round.
        for i in sorted(active, key=lambda i: (-(quotas[i] % 1), i)):
            if remaining and allocated[i] < lengths[i]:
                allocated[i] += 1
                remaining -= 1
    return allocated


def token_windows(text, offsets, size, overlap):
    """Windows in original token coordinates, preferring nearby paragraph ends."""
    start = 0
    while start < len(offsets):
        end = min(start + size, len(offsets))
        if end < len(offsets):
            for candidate in range(end, start + max(size // 2, overlap + 1), -1):
                if "\n" in text[offsets[candidate - 1][1]:offsets[candidate][0]]:
                    end = candidate
                    break
        yield start, end
        if end == len(offsets):
            break
        start = max(start + 1, end - overlap)


def uncovered(start, end, covered):
    """Subtract previously supplied token intervals from a candidate window."""
    spans = [(start, end)]
    for left, right in covered:
        spans = [(a, b) for x, y in spans for a, b in
                 ((x, min(y, left)), (max(x, right), y)) if a < b]
    return spans


def select_context(question, hits, tokenizer, config=None):
    config = config or ContextConfig()
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a legal question in English.")
    if len(question) > MAX_QUESTION_CHARACTERS:
        raise ValueError("Question is too long.")
    hits = list(hits)[:config.top_k]
    if not hits:
        raise ValueError("No passages available.")
    prefix = tokenizer.encode(f"question: {question} context: ", add_special_tokens=False)
    separator = tokenizer.encode(" | ", add_special_tokens=False)
    capacity = config.max_input_length - len(prefix) - 1
    if capacity < 1:
        raise ValueError("Question is too long for the 512-token retrieval budget. Please shorten it.")
    warning = ("All retrieved BM25 scores are zero: no lexical match was found. "
               "The returned passages follow corpus order and may be unrelated."
               if all(score <= 0 for _, score in hits) else "")
    encodings = [tokenizer(str(row.source_text), add_special_tokens=False,
                          return_offsets_mapping=True, verbose=False) for row, _ in hits]
    tokens = [item["input_ids"] for item in encodings]
    offsets = [item["offset_mapping"] for item in encodings]
    selected = []

    def add(rank, start, end, chunk_score=None):
        if end > start:
            selected.append(dict(rank=rank + 1, token_start=start, token_end=end,
                char_start=offsets[rank][start][0], char_end=offsets[rank][end - 1][1],
                token_ids=tokens[rank][start:end], chunk_score=chunk_score))

    if config.strategy == "M3-A":
        # The original implementation remains the authority for the baseline.
        baseline_ids, original_evidence = build_rag_input(question, hits, tokenizer)
        for i, evidence in enumerate(original_evidence):
            add(i, 0, evidence["used_tokens"])
    elif config.strategy in ("M3-B", "M3-C"):
        remaining = capacity
        for i, ids in enumerate(tokens):
            cost = len(separator) if selected else 0
            n = min(len(ids), max(0, remaining - cost))
            if n:
                add(i, 0, n)
                remaining -= n + cost
    elif config.strategy == "M3-D":
        active = [i for i, ids in enumerate(tokens) if ids]
        while active and capacity - (len(active) - 1) * len(separator) < len(active):
            active.pop()
        budget = capacity - max(0, len(active) - 1) * len(separator)
        # Keep one token per participating rank, then weight the remaining space.
        allocations = [n + 1 for n in weighted_allocation(
            [len(tokens[i]) - 1 for i in active], budget - len(active),
            [config.weights[i] for i in active])]
        for i, n in zip(active, allocations):
            add(i, 0, n)
    else:
        candidates, texts = [], []
        for i, (row, _) in enumerate(hits):
            for start, end in token_windows(str(row.source_text), offsets[i], config.chunk_tokens, config.overlap_tokens):
                candidates.append((i, start, end))
                texts.append(str(row.source_text)[offsets[i][start][0]:offsets[i][end - 1][1]])
        if not candidates:
            raise ValueError("No source tokens available.")
        ranked = BM25(texts).search(question, k=len(texts))
        covered = [[] for _ in hits]
        seen_text = set()
        remaining = capacity
        for index, score in ranked:
            i, start, end = candidates[index]
            key = " ".join(texts[index].split())
            if key in seen_text:
                continue
            seen_text.add(key)
            for left, right in uncovered(start, end, covered[i]):
                cost = len(separator) if selected else 0
                n = min(right - left, max(0, remaining - cost))
                if n:
                    add(i, left, left + n, score)
                    covered[i].append((left, left + n))
                    remaining -= n + cost
            if remaining <= len(separator):
                break

    ids = list(prefix)
    context_ids = []
    for number, segment in enumerate(selected):
        if number:
            context_ids.extend(separator)
        context_ids.extend(segment["token_ids"])
        segment["context_order"] = number + 1
        segment["used_text"] = tokenizer.decode(segment["token_ids"], skip_special_tokens=True)
    ids.extend(context_ids)
    ids.append(tokenizer.eos_token_id)
    if config.strategy == "M3-A" and ids != baseline_ids:
        raise AssertionError("Baseline prompt differs from original input builder.")
    if len(ids) > config.max_input_length or not selected:
        raise ValueError("Unable to fit source context within the input budget.")
    evidence = []
    for i, (row, score) in enumerate(hits):
        segments = [s for s in selected if s["rank"] == i + 1]
        used = sum(len(s["token_ids"]) for s in segments)
        evidence.append(dict(rank=i + 1, passage_id=row.passage_id, document_id=row.document_id,
            citation=row.citation, url=row.url, bm25_score=score, full_source_text=row.source_text,
            used_text=" | ".join(s["used_text"] for s in segments), full_tokens=len(tokens[i]),
            used_tokens=used, truncated=used < len(tokens[i]), included=bool(used), segments=segments))
        for key in ("origin", "source_version", "document_date", "source_name", "location"):
            if key in row:
                evidence[-1][key] = row[key]
    budget = capacity - max(0, len(selected) - 1) * len(separator)
    return ContextInput(ids, evidence, selected, tokenizer.decode(ids, skip_special_tokens=True),
        tokenizer.decode(context_ids, skip_special_tokens=True), budget, config.max_input_length - len(ids), warning, config)
