"""Deterministic hybrid retriever combining Okapi BM25 and TF-IDF n-gram cosine similarity via RRF."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from models import DocumentChunk, RetrievedChunk

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
    "for", "from", "had", "has", "have", "he", "her", "hi", "hello", "how", "i",
    "if", "in", "is", "it", "its", "me", "my", "of", "on", "or", "our", "please",
    "so", "thanks", "thank", "that", "the", "their", "them", "there", "these",
    "they", "this", "to", "us", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "you", "your",
}


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer with light stopword filtering and simple stem normalization."""
    tokens = TOKEN_RE.findall(text.lower())
    out: List[str] = []
    for tok in tokens:
        if len(tok) <= 1 or tok in STOPWORDS:
            continue
        # Light plural stripping for English nouns without introducing external stemmer deps
        if len(tok) > 4 and tok.endswith("ies"):
            tok = tok[:-3] + "y"
        elif len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


class _BM25Index:
    """Compact deterministic Okapi BM25 index."""

    def __init__(self, docs_tokens: Sequence[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs_tokens)
        self.doc_lens = np.array([len(d) for d in docs_tokens], dtype=np.float64)
        self.avgdl = float(self.doc_lens.mean()) if self.n_docs > 0 else 1.0
        self.doc_freqs: List[Counter[str]] = [Counter(d) for d in docs_tokens]

        df: Counter[str] = Counter()
        for counter in self.doc_freqs:
            for term in counter:
                df[term] += 1

        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query_tokens: Sequence[str], candidate_indices: Sequence[int]) -> np.ndarray:
        scores = np.zeros(len(candidate_indices), dtype=np.float64)
        if not query_tokens or not candidate_indices:
            return scores

        q_terms = Counter(query_tokens)
        for pos, doc_idx in enumerate(candidate_indices):
            tf_map = self.doc_freqs[doc_idx]
            dl = self.doc_lens[doc_idx]
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-9)))
            total = 0.0
            for term, q_weight in q_terms.items():
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                total += q_weight * idf * (tf * (self.k1 + 1.0)) / (tf + denom_norm)
            scores[pos] = total
        return scores


class HybridRetriever:
    """Hybrid BM25 + TF-IDF (1,2)-gram cosine retriever with Reciprocal Rank Fusion."""

    def __init__(self, chunks: List[DocumentChunk], rrf_k: int = 60) -> None:
        self.chunks = chunks
        self.rrf_k = rrf_k
        self._company_indices: Dict[str, List[int]] = {}
        for idx, chunk in enumerate(chunks):
            self._company_indices.setdefault(chunk.company, []).append(idx)

        # Boost title and breadcrumbs in BM25 representation
        bm25_docs = [
            tokenize(
                f"{c.title} {c.title} {c.section} {' '.join(c.breadcrumbs)} {c.product_area.replace('_', ' ')} {c.text}"
            )
            for c in chunks
        ]
        self._bm25 = _BM25Index(bm25_docs)

        # TF-IDF over word unigrams + bigrams for phrase matching
        tfidf_corpus = [
            f"{c.title}. {c.title}. {' '.join(c.breadcrumbs)}. {c.text}"
            for c in chunks
        ]
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            min_df=1,
            max_df=0.95,
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(tfidf_corpus)

    def build_query(self, issue: str, subject: str = "", extra_query: str = "") -> str:
        """Weight issue higher than subject since subject may be blank, partial, or noisy."""
        parts = [issue.strip(), issue.strip()]
        if extra_query.strip():
            parts.append(extra_query.strip())
            parts.append(extra_query.strip())
        if subject.strip():
            parts.append(subject.strip())
        return " ".join(p for p in parts if p)

    def retrieve(
        self,
        issue: str,
        subject: str = "",
        company: str = "None",
        extra_query: str = "",
        top_k: int = 6,
        max_chunks_per_doc: int = 2,
    ) -> List[RetrievedChunk]:
        """Retrieve top chunks scoped by company (with cross-domain fallback if company is None)."""
        query = self.build_query(issue=issue, subject=subject, extra_query=extra_query)
        if not query.strip():
            return []

        if company in self._company_indices:
            candidate_indices = self._company_indices[company]
        else:
            candidate_indices = list(range(len(self.chunks)))

        if not candidate_indices:
            return []

        q_tokens = tokenize(query)
        bm25_scores = self._bm25.score(q_tokens, candidate_indices)

        q_vec = self._vectorizer.transform([query])
        sub_matrix = self._tfidf_matrix[candidate_indices]
        tfidf_scores = (sub_matrix @ q_vec.T).toarray().ravel()

        # Deterministic ranking with chunk index tie-breaker
        bm25_order = sorted(
            range(len(candidate_indices)),
            key=lambda i: (-bm25_scores[i], candidate_indices[i]),
        )
        tfidf_order = sorted(
            range(len(candidate_indices)),
            key=lambda i: (-tfidf_scores[i], candidate_indices[i]),
        )

        bm25_rank = {pos: rank + 1 for rank, pos in enumerate(bm25_order)}
        tfidf_rank = {pos: rank + 1 for rank, pos in enumerate(tfidf_order)}

        query_lower = query.lower()
        wants_release_notes = "release note" in query_lower or "what's new" in query_lower

        fused: List[tuple[float, float, float, int]] = []
        for pos, chunk_idx in enumerate(candidate_indices):
            b_score = float(bm25_scores[pos])
            t_score = float(tfidf_scores[pos])
            if b_score <= 0.0 and t_score <= 0.0:
                continue
            rrf = (
                (1.0 / (self.rrf_k + bm25_rank[pos])) if b_score > 0.0 else 0.0
            ) + (
                (1.0 / (self.rrf_k + tfidf_rank[pos])) if t_score > 0.0 else 0.0
            )
            # Slight bonus for strong cosine similarity so exact title/phrase matches lead
            rrf += 0.015 * t_score
            # Down-weight release-notes changelogs unless the user explicitly asks for them
            chunk = self.chunks[chunk_idx]
            if not wants_release_notes and "release-notes" in chunk.rel_path.lower():
                rrf *= 0.72
            fused.append((rrf, b_score, t_score, chunk_idx))

        fused.sort(key=lambda item: (-item[0], item[3]))

        results: List[RetrievedChunk] = []
        doc_counts: Dict[str, int] = {}
        for rrf, b_score, t_score, chunk_idx in fused:
            chunk = self.chunks[chunk_idx]
            count = doc_counts.get(chunk.doc_id, 0)
            if count >= max_chunks_per_doc:
                continue
            doc_counts[chunk.doc_id] = count + 1
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    rrf_score=round(rrf, 6),
                    bm25_score=round(b_score, 4),
                    tfidf_score=round(t_score, 4),
                )
            )
            if len(results) >= top_k:
                break

        return results

    def all_product_areas(self, company: Optional[str] = None) -> List[str]:
        """Return sorted unique product_area values for prompt guidance."""
        areas = {
            c.product_area
            for c in self.chunks
            if company in (None, "", "None") or c.company == company
        }
        return sorted(areas)
