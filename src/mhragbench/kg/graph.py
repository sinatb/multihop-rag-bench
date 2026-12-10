from collections.abc import Iterable
from dataclasses import dataclass
from mhragbench.kg.normalize import normalize_entity
from mhragbench.kg.base import Triple, Fact
from mhragbench.data.loader import load_jsonl
from collections import defaultdict, deque


@dataclass(frozen=True)
class Edge:
    triple: Triple
    neighbor: str
    outgoing: bool


class KnowledgeGraph:
    def __init__(self, triples: Iterable[Triple]) -> None:
        self.triples: list[Triple] = []
        self.adj: dict[str, list[Edge]] = defaultdict(list[Edge])
        self.names: dict[str, str] = {}
        self.subjects: set[str] = set()
        seen: set[Triple] = set()

        for t in triples:
            if t in seen:      
                continue
            seen.add(t)
            self.triples.append(t)

            s = normalize_entity(t.subject)
            o = normalize_entity(t.object)
            self.names.setdefault(s, t.subject)
            self.names.setdefault(o, t.object)
            self.subjects.add(s)

            self.adj[s].append(Edge(triple=t, neighbor=o, outgoing=True))
            if o != s:             
                self.adj[o].append(Edge(triple=t, neighbor=s, outgoing=False))

    def edges(self, key: str) -> list[Edge]:
        return self.adj.get(key, [])

    def __len__(self):
        return len(self.triples)

    def __contains__(self, key):
        if key in self.names.keys():
            return True
        return False
    
    def bfs(
        self,
        seeds: Iterable[str],
        hops: int,
        max_neighbors: int | None = None,
        max_triples: int | None = None,
        exclude: frozenset[str] = (),
    ) -> list[Fact]:
        exclude = set(exclude)
        facts: list[Fact] = []
        used: set[Triple] = set()     
        visited: set[str] = set()     
        queue: deque[tuple[str, int]] = deque()

        for seed in seeds:
            if seed in self and seed not in visited:
                visited.add(seed)
                queue.append((seed, 0))

        while queue:
            node, depth = queue.popleft()
            if depth >= hops:
                continue
            added = 0
            for edge in self.edges(node):
                pass
    
    @classmethod
    def from_jsonl(cls, path: str) -> "KnowledgeGraph":
        return cls(load_jsonl(path=path, model=Triple))
