from collections import Counter, defaultdict
from collections.abc import Collection

import numpy as np

from mhragbench.data.base import Document, Question
from mhragbench.data.loader import BaseIndex
from mhragbench.retriever.tokenizer import Tokenizer


class BM25Retriever:
    def __init__(
        self,
        documents: BaseIndex[Document],
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Tokenizer | None = None,
        include_title: bool = True,
    ) -> None:
        if not documents:
            raise ValueError("cannot build a BM25 index from no documents")
        if k1 < 0:
            raise ValueError(f"k1 must be >= 0, got {k1}")
        if not 0 <= b <= 1:
            raise ValueError(f"b must be in [0, 1], got {b}")

        self.documents = documents
        self.k1 = k1
        self.b = b
        self.tokenizer = tokenizer or Tokenizer()
        self.include_title = include_title

        # Row i of every per-document structure below is the document self.doc_ids[i].
        self.doc_ids = list(documents.item_ids)
        self.indexed_ids = frozenset(self.doc_ids)
        self.n_docs = len(self.doc_ids)

        corpus = [self.tokenizer.tokenize(self.index_text(doc)) for doc in documents]
        self._build_index(corpus)

    def index_text(self, document: Document) -> str:
        return f"{document.title} {document.text}" if self.include_title else document.text

    def _build_index(self, corpus: list[list[str]]) -> None:
        n = len(corpus)
        self.doc_len = np.array([len(d) for d in corpus], dtype=np.float64)
        self.avgdl = self.doc_len.mean() or 1.0

        # Make 2 lists 1 for the index of document and 1 for occurrence count per token
        raw: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
        for i, row in enumerate(corpus):
            for term, tf in Counter(row).items():
                raw[term][0].append(i)
                raw[term][1].append(tf)
        # make the lists from previous part into numpy arrays
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {
            t: (np.array(idx, dtype=np.int64), np.array(tf, dtype=np.float64))
            for t, (idx, tf) in raw.items()
        }
        # calculate idf per token
        self.idf = {
            t: float(np.log(1 + (n - len(idx) + 0.5) / (len(idx) + 0.5)))
            for t, (idx, _) in self.postings.items()
        }
        # calculate the denominator of each
        self._norm = self.k1 * (1 - self.b + self.b * self.doc_len / self.avgdl)

    def score_tokens(self, query: list[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs)
        for token in query:
            posting = self.postings.get(token)
            if posting is None:
                continue
            idx, occurrence = posting
            scores[idx] += (
                self.idf[token]
                * (occurrence * (self.k1 + 1))
                / (occurrence + self.k1 * (1 - self.b + self.b * (self.doc_len[idx] / self.avgdl)))
            )
        return scores

    def scores(self, question: Question) -> np.ndarray:
        return self.score_tokens(self.tokenizer.tokenize(question.question))

    def search(
        self, question: Question, k: int, exclude: Collection[str] = ()
    ) -> list[tuple[str, float]]:
        scores = self.scores(question)
        mask = set(exclude) & self.indexed_ids
        candidates = [
            (doc_id, float(score))
            for doc_id, score in zip(self.doc_ids, scores, strict=True)
            if score > 0 and doc_id not in mask
        ]
        candidates.sort(key=lambda pair: (-pair[1], pair[0]))
        return candidates[:k]

    def retrieve(self, question: Question, k: int, exclude: Collection[str] = ()) -> list[Document]:
        return [self.documents[doc_id] for doc_id, _ in self.search(question, k, exclude)]
