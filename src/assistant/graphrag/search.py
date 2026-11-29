"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
from itertools import combinations, pairwise

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

MISSING = "В базе знаний не найдено."


def _answer(text: str, sources: set[str], facts: list[str]) -> Answer:
    if not text.strip() or MISSING.rstrip(".").casefold() in text.casefold():
        return Answer(MISSING, refused=True)
    documents = sorted({source.partition("#")[0] for source in sources})
    return Answer(text.strip(), sources=documents, facts=facts)


def _local_edges(graph: nx.DiGraph, anchors: list[str]) -> set[tuple[str, str]]:
    undirected = graph.to_undirected(as_view=True)
    edges = set()
    if len(anchors) == 1:
        nearby = nx.single_source_shortest_path_length(undirected, anchors[0], cutoff=2)
        edges.update(graph.subgraph(nearby).edges)
    else:
        for start, end in combinations(anchors, 2):
            for path in nx.all_simple_paths(undirected, start, end, cutoff=3):
                for left, right in pairwise(path):
                    if graph.has_edge(left, right):
                        edges.add((left, right))
                    if graph.has_edge(right, left):
                        edges.add((right, left))

    pending = {node for edge in edges for node in edge if graph.nodes[node]["type"] == "Part"}
    visited = set()
    while pending:
        node = pending.pop()
        visited.add(node)
        for target, data in graph[node].items():
            if data["type"] == "REPLACED_BY":
                edges.add((node, target))
                if target not in visited:
                    pending.add(target)
    return edges


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    graph = kb.graph
    anchors = [f"{code_type(code)}:{code}" for code in find_codes(question)]
    if any(node not in graph for node in anchors):
        return Answer(MISSING, refused=True)
    names = (f"{kind}:{name}" for kind, name in find_names(question, kb.vocabulary))
    anchors.extend(node for node in names if node in graph)
    if not anchors:
        return Answer(MISSING, refused=True)

    facts = []
    sources = set()
    size = 0
    for left, right in sorted(_local_edges(graph, anchors)):
        edge = graph.edges[left, right]
        fact = f"{graph.nodes[left]['name']} -{edge['type']}-> {graph.nodes[right]['name']}"
        line = f"{len(facts) + 1}. {fact}"
        if size + len(line) > 8000:
            break
        facts.append(line)
        size += len(line) + 1
        sources.update(edge["sources"])
    if not facts:
        return Answer(MISSING, refused=True)
    reply = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Отвечай по перечисленным фактам. Стрелка REPLACED_BY ведёт от старой детали к новой. "
                    "Назови последнюю деталь цепочки замен. Если данных недостаточно, ответь: в базе знаний не найдено."
                ),
            },
            {"role": "user", "content": question + "\n" + "\n".join(facts)},
        ]
    )
    return _answer(reply.content, sources, facts)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    partials = []
    sources = set()
    for community in kb.communities:
        reply = llm.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Ответь по сводке и оцени полезность ответа по шкале от 0 до 10. "
                        "Если в сводке нет сведений по вопросу, поставь 0."
                    ),
                },
                {"role": "user", "content": question + "\n" + community.summary},
            ],
            json_schema=MAP_SCHEMA,
        )
        try:
            row = json.loads(reply.content)
        except (ValueError, TypeError):
            continue
        if not isinstance(row, dict):
            continue
        score, text = row.get("score"), row.get("answer")
        if type(score) is not int or not 1 <= score <= 10 or not isinstance(text, str) or not text.strip():
            continue
        partials.append((score, text))
        for node in community.nodes:
            sources.update(kb.graph.nodes[node]["sources"])
        for _, _, edge in kb.graph.out_edges(community.nodes, data=True):
            sources.update(edge["sources"])

    if not partials:
        return Answer(MISSING, refused=True)
    evidence = "\n".join(text for _, text in sorted(partials, reverse=True))
    reply = llm.chat(
        [
            {
                "role": "system",
                "content": "Объедини частичные ответы. Используй только их факты и сохрани точные коды.",
            },
            {"role": "user", "content": question + "\n" + evidence},
        ]
    )
    return _answer(reply.content, sources, [])
