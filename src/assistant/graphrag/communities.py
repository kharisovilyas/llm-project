"""Сообщества графа и их сводки. Требование FR-3."""

import json
from collections import Counter, defaultdict

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает неориентированную проекцию с учётом веса обоих направлений."""
    projection = nx.Graph()
    projection.add_nodes_from(sorted(graph))
    for source, target in sorted(graph.edges):
        weight = graph.edges[source, target]["weight"]
        if projection.has_edge(source, target):
            weight += projection.edges[source, target]["weight"]
        projection.add_edge(source, target, weight=weight)

    groups = nx.community.louvain_communities(projection, weight="weight", seed=7)
    return [Community(index, nodes) for index, nodes in enumerate(sorted(sorted(group) for group in groups))]


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Считает отказы по моделям сообщества и передаёт модели готовые факты."""
    members = defaultdict(list)
    by_model = Counter()
    by_component = Counter()
    by_line = defaultdict(Counter)
    facts = []
    for node in sorted(community.nodes):
        attrs = graph.nodes[node]
        members[attrs["type"]].append(attrs["name"])
        outgoing = graph[node]
        lines = [graph.nodes[v]["name"] for v, edge in outgoing.items() if edge["type"] == "BELONGS_TO"]
        for target, edge in sorted(outgoing.items()):
            kind = edge["type"]
            name = graph.nodes[target]["name"]
            if kind == "FAILED":
                weight = edge["weight"]
                by_model[attrs["name"]] += weight
                by_component[name] += weight
                for line in lines:
                    by_line[line][name] += weight
            if kind in {"BELONGS_TO", "REPLACED_BY", "INDICATES", "FAILED"}:
                facts.append(f"{attrs['name']} -{kind}-> {name} (вес {edge['weight']})")

    data = {
        "участники": members,
        "число по типам": {kind: len(names) for kind, names in members.items()},
        "отказы по моделям": by_model,
        "отказы по узлам": by_component,
        "отказы по линейкам": {line: counts.total() for line, counts in by_line.items()},
        "отказы узлов внутри линеек": by_line,
        "связи": facts,
    }
    reply = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Напиши сводку сообщества сервисного графа до 130 слов по данным ниже. Сохрани готовые числа "
                    "и коды, назови частые отказы в каждой линейке, замены деталей и значения ошибок. "
                    "Вес связи FAILED показывает число фрагментов, в которых зафиксирован отказ."
                ),
            },
            {"role": "user", "content": json.dumps(data, ensure_ascii=False, sort_keys=True)},
        ]
    )
    return " ".join(reply.content.split()[:150])
