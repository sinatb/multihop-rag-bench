"""Tests for `KnowledgeGraph` (mhragbench/kg/graph.py): building the graph and the k-hop BFS.

These tests are written before the code (TDD). They pin down this API:

    @dataclass(frozen=True)            # or a NamedTuple: tests build it with keywords
    class Edge:
        triple: Triple
        neighbor: str      # normalized key of the node at the other end
        outgoing: bool     # True if this node is the triple's subject

    class KnowledgeGraph:
        def __init__(self, triples: Iterable[Triple]) -> None
        @classmethod
        def from_jsonl(cls, path: str) -> "KnowledgeGraph"
        triples: list[Triple]            # unique triples, in input order
        names: dict[str, str]            # node key -> first spelling seen
        subjects: set[str]               # keys that appear as a subject at least once
        def __len__(self) -> int         # number of unique triples
        def __contains__(self, key) -> bool   # is `key` a node?
        def edges(self, key: str) -> list[Edge]   # [] for an unknown key
        def bfs(self, seeds, hops, max_neighbors=None, max_triples=None, exclude=()) -> list[Fact]

Graph rules:
- Node keys are `normalize_entity(name)`.
- Each triple is stored at both ends: an outgoing edge at its subject and an incoming edge at
  its object, in input order. A triple whose subject and object share a key is stored once.
- Exact duplicate rows are dropped. The same fact from a different passage is kept, because
  its provenance differs.

BFS rules:
- `hop_n` is the number of edges from the nearest seed: edges touching a seed are hop 1.
  `hops=k` returns facts up to hop k.
- Order is breadth-first: seeds in the given order, and each node's edges in `edges()` order.
- Each triple is returned once, even though it sits in the edge list of both its ends.
- Unknown and repeated seeds are ignored.
- Only subject nodes are expanded. A node that only appears as an object (a date, a country)
  is a value: expanding it would jump to unrelated entities that share the value.
- `exclude`: triples whose `source_doc_id` is excluded are skipped and not traversed
  (gold masking still works).
- `max_neighbors`: at most this many new facts per expanded node, the first in edge order.
- `max_triples`: stop once this many facts are collected.
"""

import json
from pathlib import Path

import pytest

from mhragbench.kg.base import Fact, Triple
from mhragbench.kg.graph import Edge, KnowledgeGraph

PACK = Path(__file__).resolve().parents[1] / "data" / "course_pack_v1"


def t(subject: str, relation: str, obj: str, doc: str) -> Triple:
    return Triple(subject=subject, relation=relation, object=obj, source_doc_id=doc)


# Two films, their directors and the directors' birth dates (the q0002 chain), plus noise:
# another Carpenter film, an unrelated person who shares Carpenter's birth date, and a
# subject whose only object is a value.
T1 = t("Escape from L.A.", "director", "John Carpenter", "p01066")
T2 = t("Escape from L.A.", "publication date", "1996", "p01066")
T3 = t("John Carpenter", "date of birth", "January 16, 1948", "p01750")
T4 = t("The Third Side of the River", "director", "Celina Murga", "p03489")
T5 = t("Celina Murga", "date of birth", "April 6, 1973", "p00620")
T6 = t("Halloween (1978 film)", "director", "John Carpenter", "p00500")
T7 = t("Someone Else", "date of birth", "January 16, 1948", "p00900")
T8 = t("1989 Segunda División de Chile", "country of origin", "Chile", "p00008")
TRIPLES = [T1, T2, T3, T4, T5, T6, T7, T8]

ESCAPE = "escape from l a"
CARPENTER = "john carpenter"
RIVER = "the third side of the river"
MURGA = "celina murga"


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def graph() -> KnowledgeGraph:
    return KnowledgeGraph(TRIPLES)


def facts(*pairs: tuple[Triple, int]) -> list[Fact]:
    return [Fact(triple=triple, hop_n=hop) for triple, hop in pairs]


# --------------------------------------------------------------------------- building


def test_len_counts_triples(graph: KnowledgeGraph) -> None:
    assert len(graph) == len(TRIPLES)
    assert graph.triples == TRIPLES


def test_nodes_are_normalized_keys(graph: KnowledgeGraph) -> None:
    assert ESCAPE in graph
    assert "halloween" in graph  # trailing "(1978 film)" dropped
    assert "1989 segunda division de chile" in graph  # accent stripped
    assert "chile" in graph  # object-only nodes are nodes too
    assert "Escape from L.A." not in graph  # raw spellings are not keys
    assert "nope" not in graph


def test_each_triple_is_stored_at_both_ends(graph: KnowledgeGraph) -> None:
    assert graph.edges(ESCAPE) == [
        Edge(triple=T1, neighbor=CARPENTER, outgoing=True),
        Edge(triple=T2, neighbor="1996", outgoing=True),
    ]
    # incoming and outgoing edges stay in input order
    assert graph.edges(CARPENTER) == [
        Edge(triple=T1, neighbor=ESCAPE, outgoing=False),
        Edge(triple=T3, neighbor="january 16 1948", outgoing=True),
        Edge(triple=T6, neighbor="halloween", outgoing=False),
    ]
    # a shared value links both people
    assert graph.edges("january 16 1948") == [
        Edge(triple=T3, neighbor=CARPENTER, outgoing=False),
        Edge(triple=T7, neighbor="someone else", outgoing=False),
    ]


def test_unknown_node_has_no_edges(graph: KnowledgeGraph) -> None:
    assert graph.edges("nope") == []


def test_subjects_are_only_keys_seen_as_subject(graph: KnowledgeGraph) -> None:
    assert graph.subjects == {
        ESCAPE,
        CARPENTER,
        RIVER,
        MURGA,
        "halloween",
        "someone else",
        "1989 segunda division de chile",
    }


def test_names_keep_the_first_spelling(graph: KnowledgeGraph) -> None:
    assert graph.names[ESCAPE] == "Escape from L.A."
    assert graph.names["halloween"] == "Halloween (1978 film)"
    assert graph.names["1989 segunda division de chile"] == "1989 Segunda División de Chile"

    other = KnowledgeGraph(
        [t("Alex P.", "spouse", "Mia", "p1"), t("Alex P", "date of birth", "1970", "p2")]
    )
    assert other.names["alex p"] == "Alex P."


def test_spelling_variants_become_one_node() -> None:
    # the object of one passage and the subject of another meet at one node
    graph = KnowledgeGraph(
        [
            t("Adam& Paul", "director", "Lenny Abrahamson", "p1"),
            t("X", "based on", "Adam & Paul", "p2"),
        ]
    )
    assert [e.triple.source_doc_id for e in graph.edges("adam paul")] == ["p1", "p2"]


def test_exact_duplicates_are_dropped() -> None:
    graph = KnowledgeGraph([T1, T2, T1])
    assert len(graph) == 2
    assert graph.triples == [T1, T2]
    assert len(graph.edges(CARPENTER)) == 1


def test_same_fact_from_another_passage_is_kept() -> None:
    again = t("Escape from L.A.", "director", "John Carpenter", "p09999")
    graph = KnowledgeGraph([T1, again])
    assert len(graph) == 2
    assert [e.triple.source_doc_id for e in graph.edges(ESCAPE)] == ["p01066", "p09999"]


def test_self_loop_is_stored_once() -> None:
    loop = t("Air", "follows", "Air (2015 film)", "p1")
    graph = KnowledgeGraph([loop])
    assert graph.edges("air") == [Edge(triple=loop, neighbor="air", outgoing=True)]


def test_empty_graph() -> None:
    graph = KnowledgeGraph([])
    assert len(graph) == 0
    assert graph.edges("anything") == []
    assert graph.bfs(["anything"], hops=2) == []


def test_from_jsonl_matches_constructor(tmp_path: Path) -> None:
    path = tmp_path / "kg.jsonl"
    rows = [triple.model_dump() for triple in [*TRIPLES, T1]]  # with one duplicate row
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), "utf-8")

    graph = KnowledgeGraph.from_jsonl(str(path))
    assert graph.triples == TRIPLES
    assert graph.edges(CARPENTER) == KnowledgeGraph(TRIPLES).edges(CARPENTER)


# --------------------------------------------------------------------------- bfs


def test_one_hop_returns_the_seed_edges(graph: KnowledgeGraph) -> None:
    assert graph.bfs([ESCAPE], hops=1) == facts((T1, 1), (T2, 1))


def test_two_hops_reach_the_bridge_entity(graph: KnowledgeGraph) -> None:
    # film -> director -> director's birth date: the q0002 chain
    assert graph.bfs([ESCAPE], hops=2) == facts((T1, 1), (T2, 1), (T3, 2), (T6, 2))


def test_zero_hops_returns_nothing(graph: KnowledgeGraph) -> None:
    assert graph.bfs([ESCAPE], hops=0) == []


def test_incoming_edges_are_traversed(graph: KnowledgeGraph) -> None:
    # from a person back to the film they directed
    assert graph.bfs([MURGA], hops=1) == facts((T4, 1), (T5, 1))


def test_value_nodes_are_not_expanded(graph: KnowledgeGraph) -> None:
    # Carpenter -> "January 16, 1948" must not jump on to Someone Else (T7)
    found = graph.bfs([CARPENTER], hops=3)
    assert T7 not in [fact.triple for fact in found]


def test_each_triple_is_returned_once(graph: KnowledgeGraph) -> None:
    found = [fact.triple for fact in graph.bfs([ESCAPE, CARPENTER], hops=3)]
    assert len(found) == len(set(found))


def test_hop_is_the_distance_from_the_nearest_seed(graph: KnowledgeGraph) -> None:
    # Carpenter is a seed too, so his edges are hop 1, not hop 2
    assert graph.bfs([ESCAPE, CARPENTER], hops=1) == facts((T1, 1), (T2, 1), (T3, 1), (T6, 1))


def test_seeds_are_visited_in_the_given_order(graph: KnowledgeGraph) -> None:
    assert graph.bfs([MURGA, ESCAPE], hops=1) == facts((T4, 1), (T5, 1), (T1, 1), (T2, 1))


def test_two_seeds_cover_both_sides_of_a_comparison(graph: KnowledgeGraph) -> None:
    found = graph.bfs([RIVER, ESCAPE], hops=2)
    assert {fact.triple.source_doc_id for fact in found} >= {"p03489", "p01066", "p00620", "p01750"}


def test_unknown_and_repeated_seeds_are_ignored(graph: KnowledgeGraph) -> None:
    assert graph.bfs(["nope"], hops=2) == []
    assert graph.bfs(["nope", ESCAPE, ESCAPE], hops=1) == facts((T1, 1), (T2, 1))


def test_cycles_terminate() -> None:
    a_b = t("Ann", "spouse", "Bob", "p1")
    b_a = t("Bob", "spouse", "Ann", "p2")
    graph = KnowledgeGraph([a_b, b_a])
    assert graph.bfs(["ann"], hops=10) == facts((a_b, 1), (b_a, 1))


def test_exclude_drops_masked_triples(graph: KnowledgeGraph) -> None:
    assert graph.bfs([ESCAPE], hops=2, exclude={"p01750"}) == facts((T1, 1), (T2, 1), (T6, 2))


def test_exclude_blocks_traversal_through_masked_triples(graph: KnowledgeGraph) -> None:
    # every edge of the film comes from p01066, so masking it hides the whole chain
    assert graph.bfs([ESCAPE], hops=2, exclude=["p01066"]) == []


def test_max_neighbors_caps_new_facts_per_node(graph: KnowledgeGraph) -> None:
    assert graph.bfs([ESCAPE], hops=2, max_neighbors=1) == facts((T1, 1), (T3, 2))


def test_max_neighbors_keeps_the_first_edges_in_order() -> None:
    star = [t("Hub", "performer", f"Actor {i}", f"p{i}") for i in range(5)]
    graph = KnowledgeGraph(star)
    assert graph.bfs(["hub"], hops=1, max_neighbors=2) == facts((star[0], 1), (star[1], 1))


def test_max_triples_stops_the_search(graph: KnowledgeGraph) -> None:
    assert graph.bfs([ESCAPE], hops=2, max_triples=3) == facts((T1, 1), (T2, 1), (T3, 2))


def test_bfs_is_deterministic(graph: KnowledgeGraph) -> None:
    assert graph.bfs([RIVER, ESCAPE], hops=2) == graph.bfs([RIVER, ESCAPE], hops=2)


# --------------------------------------------------------------------------- silver KG


@pytest.fixture(scope="module")
def silver() -> KnowledgeGraph:
    path = PACK / "silver_kg.jsonl"
    if not path.exists():
        pytest.skip("silver KG not downloaded")
    return KnowledgeGraph.from_jsonl(str(path))


@pytest.mark.pack
def test_silver_graph_size(silver: KnowledgeGraph) -> None:
    assert len(silver) == 19_671  # 19,940 rows, 269 exact duplicates
    assert all(silver.edges(key) for key in silver.subjects)


@pytest.mark.pack
def test_silver_two_hops_reach_all_q0002_gold_passages(silver: KnowledgeGraph) -> None:
    gold = {"p03489", "p01066", "p00620", "p01750"}
    seeds = [RIVER, ESCAPE]

    one_hop = {f.triple.source_doc_id for f in silver.bfs(seeds, hops=1, max_neighbors=20)}
    two_hops = {f.triple.source_doc_id for f in silver.bfs(seeds, hops=2, max_neighbors=20)}

    # the directors' passages are only reachable through the bridge entity
    assert gold & one_hop == {"p03489", "p01066"}
    assert gold <= two_hops
