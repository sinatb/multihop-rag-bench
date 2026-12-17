from mhragbench.kg.graph import KnowledgeGraph
from mhragbench.kg.normalize import normalize_entity
from mhragbench.retriever.tokenizer import ENGLISH_STOP_WORDS


class EntityLinker:
    def __init__(
        self,
        graph: KnowledgeGraph,
        max_ngram: int = 12,
        stopwords: frozenset[str] = ENGLISH_STOP_WORDS,
    ):
        self.max_ngram = max_ngram
        self.stopwords = stopwords
        self.kg = graph

    def link(self, text: str) -> list[str]:
        split_tokens = normalize_entity(text).split()
        matches = []
        i = 0
        while i < len(split_tokens):
            for n in range(min(self.max_ngram, len(split_tokens) - i), 0, -1):
                candidate = split_tokens[i : i + n]
                if all(w in self.stopwords for w in candidate):
                    continue
                key = " ".join(candidate)
                if key in self.kg.subjects:
                    if key not in matches:
                        matches.append(key)
                    i += n
                    break
            else:
                i += 1
        return matches
