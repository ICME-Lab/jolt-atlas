"""Analyze the Lean export from the pre-investigation snapshot. No model inputs."""

import sys
from collections import defaultdict
from itertools import combinations
from math import log
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from related import load_graph

output = Path(sys.argv[2])
output.mkdir(exist_ok=True, parents=True)
g = load_graph()
F = sorted(
    (k for k in g if k.startswith("F") and int(k[1:]) <= 4506), key=lambda k: int(k[1:])
)
M = {k: g[k].path.stem for k in F}
key = {(M[k], g[k].title.split(".")[-1]): k for k in F}
assert len(key) == len(F) == 4506
mods, proof, types, lib, tree, fact = {}, {}, {}, {}, {}, {}
for line in Path(sys.argv[1]).read_text().splitlines():
    mod, name, thm, p, t, ext, shape = line.split("\t")
    mods[name] = mod.removeprefix("Akita.")
    proof[name], types[name] = set(p.split()), set(t.split())
    lib[name], tree[name] = set(ext.split()), shape
    k = key.get((mods[name], name.split(".")[-1]))
    if thm == "true" and k and name.startswith("Akita."):
        # The first-namespace heuristic misses this nested block. An exact
        # name also disambiguates the BinCheckpoint projection channels.
        expected = g[k].title
        if 1065 <= int(k[1:]) <= 1069:
            expected = expected.replace("ChunkedResidues.", "ChunkedResidues.Layout.")
        if name == expected:
            fact[name] = k
N = {v: k for k, v in fact.items()}
assert len(N) == len(fact) == len(F), (len(N), len(fact), set(F) - set(N))


def refs(k, body, helpers=False):
    work = list(body[N[k]])
    seen = set()
    while work:
        n = work.pop()
        if n in seen:
            continue
        seen.add(n)
        if helpers and n not in fact:
            work.extend(proof[n])
    return {fact[n] for n in seen if n in fact and fact[n] != k}


def reverse(rows):
    users = {k: set() for k in F}
    for caller, use in rows.items():
        for k in use:
            users[k].add(caller)
    return users


def outside(k, users):
    return {u for u in users[k] if M[u] != M[k]}


def report(name, rows):
    users = reverse(rows)
    zero = [k for k in F if not outside(k, users)]
    print(
        name,
        "edges",
        sum(map(len, rows.values())),
        "outside",
        sum(len(outside(k, users)) for k in F),
        "no-outside",
        len(zero),
        "local-only",
        sum(bool(users[k]) for k in zero),
        "no-use",
        sum(not users[k] for k in F),
    )
    return users


P = {k: refs(k, proof) for k in F}
C = {k: refs(k, proof, helpers=True) for k in F}
T = {k: refs(k, types) for k in F}
A = {k: {p for p in g[k].parents if p in M} for k in F}
U = reverse(P)
Z = [k for k in F if not outside(k, U)]


def public(k):
    return [
        x
        for x in g[k].children
        if x[0] in "IO" and int(x[1:]) <= (657 if x[0] == "I" else 357)
    ]


def links(k, users):
    seen = {k}
    stack = [k]
    while stack:
        u = stack.pop()
        for j in users[u] - seen:
            stack.append(j)
            seen.add(j)
    return {j for j in seen if M[j] != M[k]}


R = {k: links(k, U) for k in Z}
UC = reverse(C)
RC = {k: links(k, UC) for k in Z}
RA = reverse(A)
Hid = [k for k in Z if not RC[k]]
Non = [k for k in Hid if not outside(k, RA) and not public(k)]


# Rare shared library constants in otherwise unconnected proofs
def clean(k):
    return {
        x
        for x in lib[N[k]]
        if not any(
            w in x.lower()
            for w in (
                "lean.",
                "inst",
                "decid",
                "normnum",
                "mathlib.tactic",
                "classical",
                "cast",
                "_match",
                "propext",
                "ringnf",
                "ofnat",
            )
        )
    }


steps = {k: clean(k) for k in F}
uses = defaultdict(set)
for k in F:
    for x in steps[k]:
        uses[x].add(k)
common = defaultdict(list)
for x, ks in sorted(uses.items()):
    if 2 <= len(ks) <= 40:
        for i, j in combinations(sorted(set(Non) & ks), 2):
            if M[i] != M[j] and not A[i] & A[j]:
                common[i, j].append(x)


def pairscore(p):
    a, b = p
    return (
        sum(log(41 / len(uses[x])) for x in common[p])
        / (len(steps[a]) * len(steps[b])) ** 0.25
    )


ranked = sorted(
    (p for p in common if len(common[p]) >= 2), key=lambda p: (-pairscore(p), p)
)


def pack(xs):
    return " ".join(sorted(xs))


def count(xs, subset):
    return sum(bool(xs[k]) for k in subset)


def cross(users, k):
    return {M[j] for j in outside(k, users)}


print("facts", len(F), "files", len(set(M.values())))
report("proof", P)
report("type", T)
report("with auxiliaries", C)
report("from", A)
print(
    "missing from",
    sum(len(P[k] - A[k]) for k in F),
    "additional from",
    sum(len(A[k] - P[k]) for k in F),
)
print(
    "F0058 users / outside / outside files",
    len(U["F0058"]),
    len(outside("F0058", U)),
    len(cross(U, "F0058")),
)
print(
    "reaching outside through Facts / also through helper bodies",
    count(R, Z),
    count(RC, Z),
)
for ks in [Z, Hid, Non]:
    print(
        "set size / outside from / Intent or Observation",
        len(ks),
        sum(bool(outside(k, RA)) for k in ks),
        sum(bool(public(k)) for k in ks),
    )
cs = [k for k in F if "Finset.sum_mul_sq_le_sq_mul_sq" in lib[N[k]]]
print(
    "Cauchy Facts / files / least linked",
    len(cs),
    len({M[k] for k in cs}),
    pack(set(cs) & set(Non)),
)
print("pairs", len(ranked))
shape_files = defaultdict(set)
for k in F:
    shape_files[tree[N[k]]].add(M[k])


def field(f, *a):
    print(*a, sep="\t", file=f)


with (output / "facts.tsv").open("w") as f:
    field(
        f,
        "fact",
        "name",
        "proof_parents",
        "local_users",
        "outside_users",
        "outside_files_via_facts",
        "outside_files_via_helpers_and_facts",
        "outside_fact_provenance",
        "intent_observation",
        "shape_files",
        "least_linked",
    )
    for k in F:
        field(
            f,
            k,
            N[k],
            pack(P[k]),
            pack(U[k] - outside(k, U)),
            pack(outside(k, U)),
            len({M[j] for j in links(k, U)}),
            len({M[j] for j in links(k, UC)}),
            pack(outside(k, RA)),
            pack(public(k)),
            len(shape_files[tree[N[k]]]),
            int(k in Non),
        )
with (output / "pairs.tsv").open("w") as f:
    field(f, "rank", "left", "right", "score", "same_outline", "shared_steps")
    for rank, (a, b) in enumerate(ranked, 1):
        field(
            f,
            rank,
            a,
            b,
            f"{pairscore((a, b)):.6f}",
            int(tree[N[a]] == tree[N[b]]),
            pack(common[a, b]),
        )
