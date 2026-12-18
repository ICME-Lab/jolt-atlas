"""O0372. Revisit the frozen pool after 556 more Facts, without changing it."""
from collections import defaultdict
from csv import DictReader
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))
from related import load_graph

root = Path(__file__).parent
g = load_graph()
with (root/"facts.tsv").open() as src:
    old = {row["fact"]: row for row in DictReader(src, delimiter="\t")}
Z = {k for k in old if not old[k]["outside_users"]}
H = {k for k in Z if old[k]["outside_files_via_helpers_and_facts"] == "0"}
L = {k for k in H if old[k]["least_linked"] == "1"}
assert (len(old), len(Z), len(H), len(L)) == (4506, 3794, 3544, 1388)

name = {k: row["name"] for k, row in old.items()}
new = {f"F{i:04d}" for i in range(4507, 5063)}
name.update({k: g[k].title for k in new})
fid = {n: k for k, n in name.items()}
proof, module = {}, {}
for line in Path(sys.argv[1]).read_text().splitlines():
    mod, n, thm, refs, tp, ext, shape = line.split("\t")
    proof[n] = refs.split()
    if n in fid:
        assert thm == "true"
        module[fid[n]] = mod
assert len(module) == len(name) == len(fid) == 5062, set(name)-set(module)


def parents(k, helper):
    todo = list(proof[name[k]])
    seen, out = set(), set()
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        if n in fid:
            out.add(fid[n])
        elif helper:
            todo.extend(proof[n])
    return out-{k}


def inverse(graph):
    uses = defaultdict(set)
    for child, par in graph.items():
        for p in par:
            uses[p].add(child)
    return uses


P = {k: parents(k, False) for k in name}
assert all(set(old[k]["proof_parents"].split()) == P[k] for k in old)
T = {k: parents(k, True) for k in name}
U, V = inverse(P), inverse(T)
A = inverse({k: g[k].parents for k in new})


def beyond(k, callers):
    seen = {k}
    work = [k]
    while work:
        i = work.pop()
        for j in callers[i]-seen:
            seen.add(j)
            work.append(j)
    return seen & new


def fresh(k):
    return U[k] & new


def pack(ks):
    return " ".join(sorted(ks))


print("new facts / files", len(new), len({module[k] for k in new}))
print("direct dependencies of new Facts", sum(len(P[k]) for k in new))
print("new to old / to original pool", sum(len(P[k]-new) for k in new),
      sum(len(P[k] & Z) for k in new))
reach = {k: beyond(k, V) for k in Z}
for pool in (Z, H, L):
    print("pool / direct / reachable / cited / cited only", len(pool),
          sum(bool(fresh(k)) for k in pool), sum(bool(reach[k]) for k in pool),
          sum(bool(A[k]) for k in pool), sum(bool(A[k]) and not reach[k] for k in pool))
print("formerly unused direct hits", sum(bool(fresh(k)) and not old[k]["local_users"] for k in Z))
print("most external callers of new facts")
def users(k):
    return {p for p in U[k] if module[p] != module[k]}
for k in sorted(new, key=lambda k: (-len(users(k)), k))[:10]:
    print(k, name[k], len(users(k)), len({module[i] for i in users(k)}))

with Path(sys.argv[2]).open("w") as out:
    print("fact", "name", "direct_new", "new_modules_reached", "new_provenance", "least_linked",
          sep="\t", file=out)
    for k in sorted(Z):
        if fresh(k) or reach[k] or A[k]:
            print(k, name[k], pack(fresh(k)), len({module[i] for i in reach[k]}), pack(A[k]),
                  int(k in L), sep="\t", file=out)
