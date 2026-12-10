import re

from mhragbench.retriever.tokenizer import Tokenizer

_TRAILING_PAREN = re.compile(r"\s*\([^()]*\)\s*$")
_TOKENIZER = Tokenizer()


def normalize_entity(entity: str) -> str:
    stripped = _TRAILING_PAREN.sub("", entity)
    return " ".join(_TOKENIZER.tokenize(stripped or entity))
