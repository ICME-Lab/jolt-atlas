"""Graph scores and keyword matches for the Akita research notes."""

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Optional


def _metadata():
    root = Path(__file__).resolve().parent
    header = re.compile(
        r"^id: ([IFO]\d+)\nfrom: \[([^\]\n]*)\]$(?:\nkeywords: \[([^\]\n]*)\]$)?",
        re.MULTILINE,
    )
    parents, keywords = {}, {}
    for pattern in ("intents/*.md", "observations/*.md", "Akita/**/*.lean"):
        for path in root.glob(pattern):
            for node, links, words in header.findall(path.read_text(encoding="utf-8")):
                parents[node] = re.findall(r"[IFO]\d+", links)
                keywords[node] = words.casefold()
    return parents, keywords


def _ids(values):
    return {values} if isinstance(values, str) else set(values)


def relevance(seeds: Iterable[str]) -> dict[str, dict[str, float]]:
    """Return scores for every node, including the seeds, without ranking them.

    For example, relevance(["I0150", "F0706"])["F0058"] has two fields.
    "direct" counts distinct seeds one link away in either direction.
    "relevance" is personalized PageRank with uniform restart on those seeds.
    """
    parents, _ = _metadata()
    return _scores(_ids(seeds), parents)


def keyword_hits(
    terms: Iterable[str],
    seeds: Iterable[str],
    *,
    candidates: Optional[Iterable[str]] = None,
) -> dict[str, dict[str, float]]:
    """Order keyword hits by distinct whole-phrase matches, then graph relevance.

    list(keyword_hits(["cover", "shared table"], ["I0147"]))[:10] gives ten IDs
    at most. Literal phrases are case insensitive. Substring hits such as
    "cover" in "recovery" remain available but add nothing to "matches".

    By default, include keyword hits outside the seed set. Pass candidates
    to reorder exactly the supplied IDs, for example from an rg search.
    The graph always includes all nodes. No cutoff is applied.
    """
    phrases = {term.strip().casefold() for term in _ids(terms) if term.strip()}
    if not phrases:
        raise ValueError("Provide at least one search term")
    parents, keywords = _metadata()
    seeds = _ids(seeds)
    if candidates is None:
        hits = {
            node for node, words in keywords.items()
            if node not in seeds and any(term in words for term in phrases)
        }
    else:
        hits = _ids(candidates)
        missing = hits.difference(parents)
        if missing:
            raise ValueError(f"Unknown candidate IDs: {', '.join(missing)}")

    scores = _scores(seeds, parents)
    patterns = [re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)") for term in phrases]
    for node in hits:
        scores[node]["matches"] = sum(bool(p.search(keywords[node])) for p in patterns)

    def order(node):
        row = scores[node]
        return -row["matches"], -row["relevance"], node[0], int(node[1:])

    return {node: scores[node] for node in sorted(hits, key=order)}


def _scores(seeds, parents):
    if not seeds:
        raise ValueError("Provide at least one seed ID")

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
