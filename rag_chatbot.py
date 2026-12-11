"""Policy-grounded retrieval for the ShopEasy support chatbot."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

FALLBACK_ANSWER = "Information not found."

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
_STOP_WORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
    "or", "our", "please", "the", "their", "they", "this", "to", "we", "what",
    "when", "where", "which", "who", "with", "you", "your",
}
_SYNONYM_GROUPS = (
    {"refund", "money", "reimbursement"},
    {"return", "send", "back"},
    {"delivery", "shipping", "shipment", "deliver"},
    {"cancel", "cancellation"},
    {"warranty", "guarantee"},
    {"payment", "pay", "billing", "charge"},
)


def _tokens(text: str) -> list[str]:
    return [
        _normalize_token(token)
        for token in _TOKEN_PATTERN.findall(text.lower())
        if token not in _STOP_WORDS
    ]


def _normalize_token(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(
        ("ss", "us", "is")
    ):
        return token[:-1]
    return token


def _expanded_query_tokens(query: str) -> set[str]:
    query_tokens = set(_tokens(query))
    expanded = set(query_tokens)
    for group in _SYNONYM_GROUPS:
        if query_tokens.intersection(group):
            expanded.update(group)
    return expanded


def _split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    chunks: list[str] = []
    start = 0

    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(start + 1, end - overlap)

    return chunks


@dataclass(frozen=True)
class PolicyChunk:
    source: str
    text: str
    term_frequencies: Counter[str]


@dataclass(frozen=True)
class SearchResult:
    source: str
    text: str
    score: float


class PolicyRetriever:
    """Loads local policy files and ranks passages with a BM25 search."""

    def __init__(
        self,
        policy_directory: str | Path,
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be between zero and chunk_size")

        self.policy_directory = Path(policy_directory)
        self.chunks = self._load_chunks(chunk_size, chunk_overlap)
        self._average_length = (
            sum(sum(chunk.term_frequencies.values()) for chunk in self.chunks)
            / len(self.chunks)
            if self.chunks
            else 0.0
        )
        self._document_frequency: Counter[str] = Counter()
        for chunk in self.chunks:
            self._document_frequency.update(chunk.term_frequencies.keys())

    @property
    def document_count(self) -> int:
        return len({chunk.source for chunk in self.chunks})

    def _load_chunks(self, chunk_size: int, overlap: int) -> list[PolicyChunk]:
        if not self.policy_directory.is_dir():
            return []

        chunks: list[PolicyChunk] = []
        files = sorted(
            path
            for path in self.policy_directory.rglob("*")
            if path.is_file()
            and path.suffix.lower() in {".md", ".txt"}
            and not any(
                part.startswith(".")
                for part in path.relative_to(self.policy_directory).parts
            )
        )
        for path in files:
            content = path.read_text(encoding="utf-8", errors="replace").strip()
            if not content:
                continue
            source = path.relative_to(self.policy_directory).as_posix()
            for text in _split_into_chunks(content, chunk_size, overlap):
                frequencies = Counter(_tokens(text))
                if frequencies:
                    chunks.append(PolicyChunk(source, text, frequencies))
        return chunks

    def search(self, query: str, *, limit: int = 3) -> list[SearchResult]:
        if limit <= 0:
            raise ValueError("limit must be greater than zero")
        query_terms = _expanded_query_tokens(query)
        if not query_terms or not self.chunks:
            return []

        total_documents = len(self.chunks)
        average_length = self._average_length or 1.0
        results: list[SearchResult] = []
        for chunk in self.chunks:
            length = sum(chunk.term_frequencies.values())
            score = 0.0
            for term in query_terms:
                frequency = chunk.term_frequencies.get(term, 0)
                if not frequency:
                    continue
                document_frequency = self._document_frequency[term]
                inverse_frequency = math.log(
                    1
                    + (total_documents - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                denominator = frequency + 1.5 * (
                    1 - 0.75 + 0.75 * length / average_length
                )
                score += inverse_frequency * frequency * 2.5 / denominator
            if score > 0:
                results.append(SearchResult(chunk.source, chunk.text, score))

        results.sort(key=lambda result: result.score, reverse=True)
        if not results:
            return []
        minimum_relevant_score = results[0].score * 0.8
        return [
            result for result in results if result.score >= minimum_relevant_score
        ][:limit]


def answer_query(
    query: str,
    retriever: PolicyRetriever,
    *,
    limit: int = 3,
) -> tuple[str, list[str]]:
    """Return policy passages verbatim; never generate unsupported claims."""
    results = retriever.search(query, limit=limit)
    if not results:
        return FALLBACK_ANSWER, []

    answer = "\n\n".join(result.text for result in results)
    sources = list(dict.fromkeys(result.source for result in results))
    return answer, sources
