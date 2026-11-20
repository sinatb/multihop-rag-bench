"""Text preprocessing shared by the lexical (BM25) retriever.

Documents and questions must go through the same `Tokenizer`, otherwise their terms won't match.
"""

import re
import unicodedata
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"\w+")

# A small, conventional English stop list. Opt in with `Tokenizer(stopwords=ENGLISH_STOP_WORDS)`.
ENGLISH_STOP_WORDS: frozenset[str] = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "she",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "were",
        "which",
        "who",
        "whom",
        "with",
    ]
)


@dataclass(frozen=True)
class Tokenizer:
    stopwords: frozenset[str] = frozenset()
    strip_accents: bool = True

    def tokenize(self, text: str) -> list[str]:
        if self.strip_accents:
            # This part is used for stripping accents. some characters in the corpus have other latin characters that are normalized
            # with this.
            text = "".join(
                ch
                for ch in unicodedata.normalize("NFKD", text)
                if not unicodedata.combining(ch) and unicodedata.category(ch) != "Lm"
            )
        tokens = _TOKEN_RE.findall(text.casefold())
        if self.stopwords:
            tokens = [t for t in tokens if t not in self.stopwords]
        return tokens
