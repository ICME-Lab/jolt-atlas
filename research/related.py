"""Graph scores for the Akita research notes."""

import re
from collections.abc import Iterable
from pathlib import Path


def relevance(seeds: Iterable[str]) -> dict[str, dict[str, float]]:
    """Return scores for every node, including the seeds, without ranking them.

    For example, relevance(["I0150", "F0706"])["F0058"] has two fields.
    "direct" counts distinct seeds one link away in either direction.
    "relevance" is personalized PageRank with uniform restart on those seeds.
    """
    seeds = {seeds} if isinstance(seeds, str) else set(seeds)
    if not seeds:
        raise ValueError("Provide at least one seed ID")

    root = Path(__file__).resolve().parent
    header = re.compile(r"^id: ([IFO]\d+)\nfrom: \[([^\]\n]*)\]$", re.MULTILINE)
    parents = {}
    for pattern in ("intents/*.md", "observations/*.md", "Akita/**/*.lean"):
        for path in root.glob(pattern):
            for node, links in header.findall(path.read_text(encoding="utf-8")):
                parents[node] = re.findall(r"[IFO]\d+", links)

    missing = seeds.difference(parents)
    if missing:
        raise ValueError(f"Unknown seed IDs: {', '.join(missing)}")

    graph = {node: set() for node in parents}
    for node, links in parents.items():
        for parent in links:
            if parent in graph:
                graph[node].add(parent)
                graph[parent].add(node)

    scores = {node: float(node in seeds) / len(seeds) for node in graph}
    while True:
        updated = dict.fromkeys(graph, 0.0)
        restart = 0.15
        for node, neighbors in graph.items():
            mass = 0.85 * scores[node]
            if not neighbors:
                restart += mass
                continue
            share = mass / len(neighbors)
            for neighbor in neighbors:
                updated[neighbor] += share
        for seed in seeds:
            updated[seed] += restart / len(seeds)
        if sum(abs(updated[n] - scores[n]) for n in graph) < 1e-10:
            break
        scores = updated

    return {
        node: {"direct": len(neighbors & seeds), "relevance": updated[node]}
        for node, neighbors in graph.items()
    }
