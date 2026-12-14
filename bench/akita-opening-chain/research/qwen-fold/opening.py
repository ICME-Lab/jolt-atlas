"""Read Akita's inclusive close spans in order for two single and one joint opening."""
import csv
import re
import sys
from pathlib import Path

# Keep children next to their parents. Their durations must not be added.
relation = "RingRelationProver::prepare"
grind = relation + ":ring_relation_fold_grind"
build = grind + ":cpu_recursive_witness_build"
spans = {
    relation: "relation",
    relation + ":ring_relation_opening_rows": "rows",
    grind: "grind",
    grind + ":fold_grind_sample": "sample",
    build: "witness",
    build + ":compute_multi_group_relation_quotient": "quotient",
    "commit_w_level": "commit",
    "ring_switch_finalize": "switch",
    "stage1_sumcheck": "stage1",
    "stage2_opening_preparation": "prepare2",
    "stage2_sumcheck": "stage2",
    "stage2_sumcheck:RelationRangeImageProver::new:CompactQuotientPrefix::new": "prefix",
}
units = {"ns": 0.000001, "µs": 0.001, "ms": 1, "s": 1000}
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["input", "level", "opening_ms"] + [k+"_ms" for k in spans.values()])
for file, names in [(sys.argv[1], ["jp", "en"]), (sys.argv[2], ["duo"])]:
    items = {k: [] for k in spans.values()}
    seen = 0
    level = -1
    # Ignore other threads and optional events outside the batched proof.
    pattern = re.compile(r"INFO AkitaCommitmentScheme::batched_prove(.*?): close time.busy=([\d.]+)(\S+)")
    for line in Path(file).read_text().splitlines():
        m = pattern.search(line)
        if not m:
            continue
        ident = re.sub(r"\{.*?\}", "", m[1]).lstrip(":")
        ms = round(float(m[2]) * units[m[3]], 7)
        if not ident:
            assert level >= 0 and all(len(items[k]) == level + 1 for k in ("relation", "stage1", "stage2", "commit"))
            for i in range(level + 1):
                writer.writerow([names[seen], i, ms if i == 0 else ""] + [dict(q).get(i,"") for q in items.values()])
            seen += 1
            items = {k: [] for k in spans.values()}
            level = -1
        elif ident in spans:
            name = spans[ident]
            if name == "relation":
                level += 1
            i = level + int(ident.startswith(relation + ":"))
            assert 0 <= i <= level + 1 and i not in dict(items[name]), (name, i)
            items[name].append((i, ms))
    assert seen == len(names)
