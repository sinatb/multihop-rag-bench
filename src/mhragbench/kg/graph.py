from collections import defaultdict, deque
from collections.abc import Collection, Iterable
from dataclasses import dataclass

from mhragbench.data.loader import load_jsonl
from mhragbench.kg.base import Fact, Triple
from mhragbench.kg.normalize import normalize_entity


@dataclass(frozen=True)
class Edge:
    triple: Triple
    neighbor: str  # normalized key of the node at the other end
    outgoing: bool  # True if this node is the triple's subject


class KnowledgeGraph:
    def __init__(self, triples: Iterable[Triple]) -> None:
        self.triples: list[Triple] = []
        self.names: dict[str, str] = {}
        self.subjects: set[str] = set()
        adj: defaultdict[str, list[Edge]] = defaultdict(list)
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

            adj[s].append(Edge(triple=t, neighbor=o, outgoing=True))
            if o != s:  
                adj[o].append(Edge(triple=t, neighbor=s, outgoing=False))

        self.adj: dict[str, list[Edge]] = dict(adj)

    @classmethod
    def from_jsonl(cls, path: str) -> "KnowledgeGraph":
        return cls(load_jsonl(path, Triple))

    def __len__(self) -> int:
        return len(self.triples)

    def __contains__(self, key: object) -> bool:
        return key in self.adj

    def edges(self, key: str) -> list[Edge]:
        return self.adj.get(key, [])

    def bfs(
        self,
        seeds: Iterable[str],
        hops: int,
        max_neighbors: int | None = None,
        max_triples: int | None = None,
        exclude: Collection[str] = (),
    ) -> list[Fact]:
        exclude = set(exclude)
        facts: list[Fact] = []
        used: set[Triple] = set()  # triples already returned
        visited: set[str] = set()  # nodes already queued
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
                if max_neighbors is not None and added >= max_neighbors:
                    break
                triple = edge.triple
                if triple.source_doc_id in exclude or triple in used:
                    continue

                used.add(triple)
                facts.append(Fact(triple=triple, hop_n=depth + 1))
                added += 1
                if max_triples is not None and len(facts) >= max_triples:
                    return facts

                if edge.neighbor in self.subjects and edge.neighbor not in visited:
                    visited.add(edge.neighbor)
                    queue.append((edge.neighbor, depth + 1))
        return facts
