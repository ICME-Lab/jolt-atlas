"""Observe the two coefficient pairs of each borrowed matrix, using the stock field."""
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

rev = "9e2bdd8ff5bf9c62f18263d7dac189b0400b260c"
repo, out = (Path(p).resolve() for p in sys.argv[1:])
trace = Path(__file__).with_name("trace-doors.sh").read_text()
readers = trace.split("sources.h <<'CPP'\n")[1].split("\nCPP\n")[0]
# source_of is part of the later experimental branch. At the published
# revision compare the oracle to the forward map of the original layout.
readers = readers.replace("const auto key = frame_.source_of(oracle);", "")
readers = readers.replace("if (!a || key.first != term.born || key.second != a->message ||",
                          "if (!a) abort(); const auto key = std::make_pair(term.born,a->message); if (")
# The owner and borrower both see the packed, logical rectangle, before
# layout. Only observe the vectors already checked by rowWeights.
inspect = r"""
        if (t.array == "M6" || t.array == "M7") {
          using V = std::vector<blk::E>;
          static std::map<std::pair<size_t, std::string>, std::pair<V,V>> saved;
          auto key = std::make_pair(t.born, t.array);
          V a;
          for (auto &x : r.coef) a.push_back(toBlkE(x));
          const auto &b = *t.on_columns.values;
          if (currentSegment->link == t.born) {
            if (!saved.emplace(key, std::make_pair(a,b)).second) abort();
          } else {
            auto minor = [](const V &x, const V &y) {
              if (x.size() != y.size()) abort();
              size_t i = 0;
              while (i < x.size() && x[i] == blk::E::zero()) ++i;
              if (i == x.size()) abort();
              for (size_t j = 0; j < x.size(); ++j) {
                auto d = x[i]*y[j] - x[j]*y[i];
                if (!(d == blk::E::zero())) {
                  fprintf(stderr, ",%zu,%zu", i,j);
                  for (auto z : d.c) fprintf(stderr, ",%llu", (unsigned long long)z.v);
                  return;
                }
              }
              fprintf(stderr, ",-1,-1,0,0,0");
            };
            const auto &p = saved.at(key);
            fprintf(stderr, "minor,%zu,%zu,%s,%zu,%zu", size_t(t.born),size_t(currentSegment->link),
                    t.array.c_str(),a.size(),b.size());
            minor(p.first,a);
            minor(p.second,b);
            fprintf(stderr,"\n");
          }
        }
"""


def edit(path, pairs):
    text = path.read_text()
    for k, v in pairs:
        assert text.count(k) == 1, k
        text = text.replace(k, v)
    path.write_text(text)


with TemporaryDirectory() as d:
    p = Path(d)
    with (p / "ref.tar").open("wb") as f:
        subprocess.run(["git", "-C", repo, "archive", rev, "blocks", "prover", "verifier",
                        "examples/accepted-proof"], stdout=f, check=True)
    subprocess.run(["tar", "-xf", "ref.tar"], cwd=p, check=True)
    src = p / "verifier/src"
    member = "blk::ReqRows<blk::VerifierContext> rows_;"
    edit(src / "vf_request_chain.h", [
        ("V_.st.add_row(frame_.group(), rows_.row(equation));", readers),
        ("rows_(V, frame_, fixed.layout) {}", "rows_(V, frame_, fixed.layout), layout_(V.ch.get(fixed.layout)) {}"),
        (member, member + "\n  const blk::ReqLayout &layout_;")])
    marker = "t.on_rows = rowWeights(F, X, r);"
    edit(src / "vf_subproof_segment.h", [(marker, marker + inspect)])
    label = hashlib.sha256(b"".join(q.read_bytes() for q in sorted(src.iterdir()) if q.is_file())).hexdigest()
    subprocess.run(["clang++", "-std=c++17", "-O1", "-pthread", "-Iverifier/src", "-Iblocks",
                    "-Iprover", "-DBLK_FIELD=2", "-DBLK_COUNT_HASH_CALLS=1", "-DDIGEST_WORDS=8",
                    f'-DVF_SOURCE_DIGEST="{label}"', "verifier/src/cp_verify.cpp", "-o", "verify"], cwd=p, check=True)
    x = p / "examples/accepted-proof"
    run = subprocess.run([p/"verify", x/"config", x/"ivk", x/"example.req", x/"example.y", x/"example.proof",
                          "-id", (x/"ID.txt").read_text().strip()], text=True, capture_output=True, cwd=p)
    lines = (run.stderr + "\n" + run.stdout).splitlines()
    print("\n".join(lines))
    assert run.returncode == 0 and "YES" in lines
    events = [s for s in lines if s.startswith(("source ", "resolved "))]
    log = Path(__file__).resolve().parents[1]/"results/native-sources.log"
    assert events == [s for s in log.read_text().splitlines() if s.startswith(("source ", "resolved "))]
    determinants = [s.split(",")[1:] for s in lines if s.startswith("minor,")]
    assert [a[:3] for a in determinants] == [["0","1","M6"],["0","2","M7"],["2","3","M6"],["2","4","M7"]]
    with (out / "readers.csv").open("w") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow("owner reader matrix rows cols i j row0 row1 row2 k l col0 col1 col2".split())
        table.writerows(determinants)
    (out / "reference.log").write_text(f"release {rev}\n" + "\n".join(events + ["YES"]) + "\n")
