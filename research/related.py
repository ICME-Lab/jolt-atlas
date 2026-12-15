"""Read and score the Akita research graph.

    graph = load_graph()
    scores = relevance(["I0154"], graph=graph)
    for child in graph["I0154"].children:
        print(child, graph[child].title, scores[child]["relevance"])
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class _Node:
    id: str
    path: Path
    line: int
    title: str
    keywords: tuple[str, ...]
    parents: tuple[str, ...]
    text: str
    children: list[str] = field(default_factory=list)


def _events():
    path = Path(__file__).resolve().parents[1] / "decision-log/LOG.md"
    pattern = re.compile(r"- (E[0-9]+) from: \[([^\]]*)\] (.+)")
    for line, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not text:
            continue
        match = pattern.fullmatch(text)
        if not match:
            raise ValueError(f"Malformed Event at {path}:{line}")
        node, links, body = match.groups()
        parents = tuple(links.split(", ")) if links else ()
        yield _Node(node, path, line, body.split(". ", 1)[0], (), parents, body)


def _entries():
    root = Path(__file__).resolve().parent
    header = re.compile(
        r"^id: ([IFO]\d+)\nfrom: \[([^\]\n]*)\]$(?:\nkeywords: \[([^\]\n]*)\]$)?",
        re.MULTILINE,
    )
    for pattern in ("intents/*.md", "observations/*.md", "Akita/**/*.lean"):
        for path in root.glob(pattern):
            source = path.read_text(encoding="utf-8")
            for match in header.finditer(source):
                yield match[1], tuple(re.findall(r"[IFOE]\d+", match[2])), path, match


def load_graph() -> dict[str, _Node]:
    """Read a fresh ID-to-node mapping. Parents and children are IDs from 'from'.

    Paths are absolute. Lines are one-based at the Markdown heading or Lean
    theorem or Event bullet. Event text excludes the ID and parent list. A Fact's title is its qualified name and its text contains the
    description and theorem statement. Markdown text follows the heading.
    """
    nodes = {}
    for event in _events():
        if event.id in nodes:
            raise ValueError(f"Duplicate ID {event.id} in {event.path}")
        nodes[event.id] = event
    heading = re.compile(r"^# (.+)$", re.MULTILINE)
    theorem = re.compile(r"^theorem (\S+).*?(?=^\S|\Z)", re.MULTILINE | re.DOTALL)
    for node, parents, path, header in _entries():
        if node in nodes:
            raise ValueError(f"Duplicate ID {node} in {path}")
        source = header.string
        keywords = tuple(word.strip() for word in (header[3] or "").split(",") if word.strip())
        if path.suffix == ".md":
            start = heading.search(source, header.end())
            if not start:
                raise ValueError(f"Missing heading for {node} in {path}")
            title = start[1].strip()
            text = source[start.end():].strip()
        else:
            end = source.index("-/", header.end())
            start = theorem.search(source, end + 2)
            if not start or source[end + 2:start.start()].strip():
                raise ValueError(f"Missing theorem for {node} in {path}")
            namespace = re.search(r"^namespace (\S+)", source[:header.start()], re.MULTILINE)
            title = f"{namespace[1]}.{start[1]}" if namespace else start[1]
            description = source[header.end():end].strip()
            # A statement can contain its own let bindings before the proof.
            statement, proof, _ = start[0].partition(" := by")
            if not proof:
                statement = statement.partition(" :=")[0]
            text = (description + "\n\n" + statement).strip()
        line = source.count("\n", 0, start.start()) + 1
        nodes[node] = _Node(node, path, line, title, keywords, parents, text)

    for child in sorted(nodes, key=lambda key: (key[0], int(key[1:]))):
        for parent in nodes[child].parents:
            if parent in nodes:
                nodes[parent].children.append(child)
    return nodes


def relevance(
    seeds: Iterable[str], *, graph: Optional[dict[str, _Node]] = None
) -> dict[str, dict[str, float]]:
    """Return scores for every node, including the seeds, without ranking them.

    For example, relevance(["I0150", "F0706"])["F0058"] has two fields.
    "direct" counts distinct seeds one link away in either direction.
    "relevance" is personalized PageRank with uniform restart on those seeds.
    The optional graph argument reuses a snapshot from load_graph().
    """
    seeds = {seeds} if isinstance(seeds, str) else set(seeds)
    if not seeds:
        raise ValueError("Provide at least one seed ID")

    if graph is None:
        parents = {event.id: event.parents for event in _events()}
        parents.update((node, links) for node, links, _, _ in _entries())
    else:
        parents = {node: entry.parents for node, entry in graph.items()}

    missing = seeds.difference(parents)
    if missing:
        raise ValueError(f"Unknown seed IDs: {', '.join(missing)}")

    adjacency = {node: set() for node in parents}
    for node, links in parents.items():
        for parent in links:
            if parent in adjacency:
                adjacency[node].add(parent)
                adjacency[parent].add(node)

    scores = {node: float(node in seeds) / len(seeds) for node in adjacency}
    while True:
        updated = dict.fromkeys(adjacency, 0.0)
        restart = 0.15
        for node, neighbors in adjacency.items():
            mass = 0.85 * scores[node]
            if not neighbors:
                restart += mass
                continue
            share = mass / len(neighbors)
            for neighbor in neighbors:
                updated[neighbor] += share
        for seed in seeds:
            updated[seed] += restart / len(seeds)
        if sum(abs(updated[n] - scores[n]) for n in adjacency) < 1e-10:
            break
        scores = updated

    return {
        node: {"direct": len(neighbors & seeds), "relevance": updated[node]}
        for node, neighbors in adjacency.items()
    }
