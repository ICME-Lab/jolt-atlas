"""Compare the scope of prior measurements. No cross-run time sums."""
import csv
import json
import statistics as st
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "results"
out = root / "program-review"
out.mkdir(exist_ok=True)


def rows(relative):
    with (root / relative).open() as f:
        return list(csv.DictReader(f))


def save(name, header, data):
    with (out / (name + ".csv")).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(data)


def measure():
    subjects = []

    def report(scope, statistic, n, total, stage, time):
        s = time / total
        assert 0 < s < 1
        subjects.append([scope, statistic, n, stage, *(f"{v:.7f}" for v in
                         (total, time, s, s / 2, 1 / (1 - s)))])

    q, = [r for r in rows("direct-bins/compare.csv") if r["case"] == "w1g1-direct-120"]
    assert (q["R"], q["packet_B"]) == ("1001", "305381")
    for part in ["trace", "application", "qa_commit", "qa_ranges", "qa_fractions", "qa_reads"]:
        report("q10-p1001", "single", 1, int(q["online_ns"]) / 1e9,
               part, int(q[part + "_ns"]) / 1e9)

    def h100(name):
        return json.loads((root / "causal-maverick/all/h100" / (name + ".json")).read_text())

    m = h100("completed")["online_s"]
    for fam, names in [
        ("trace", ["load"]), ("opening", ["elapsed"]),
        ("sealed", ["transform", "commit", "gate_occurrence", "norm_occurrence",
                    "attention", "equation", "local", "wait"]),
        ("blocks", ["low"]), ("attention", ["occurrence", "key"])
    ]:
        data = h100(fam)
        data = [data] if isinstance(data, dict) else data
        assert len(data) == (1 if fam in ("trace", "opening") else 48)
        for col in names:
            report("maverick-24-last", "single", 1, m, fam + "." + col,
                   sum(d[col + "_s"] for d in data))

    for mode in ("virtual", "activation"):
        data = [r for r in rows("constant-suffix/time.csv") if r["mode"] == mode]
        assert len(data) == 64 and sum(int(r["inputs"]) for r in data) == 22956
        for col in ["tree", "project", "hist", "prepare", "commit", "table", "opening"]:
            report("v16-ffn-" + mode, "mean", len(data),
                   st.mean(float(r["short_warm"]) for r in data), col,
                   st.mean(float(r["short_" + col]) for r in data))

    strips = rows("strip-proof/prove.csv")
    for t, lay in sorted({(int(r["t"]), r["layout"]) for r in strips}):
        data = [r for r in strips if int(r["t"]) == t and r["layout"] == lay]
        for col in ["tree", "projection", "histogram", "prepare", "commit", "table", "opening"]:
            report(f"g26-attn-{t}-{lay}", "median", len(data),
                   st.median(float(r["warm"]) for r in data), col,
                   st.median(float(r[col]) for r in data))
    save("scope", "subject statistic n stage total_s stage_s share half_stage_saved_fraction zero_stage_speed_limit", subjects)


def sizes():
    data = []
    for t in (128, 345, 383, 512, 1024, 2048, 2052, 4096, 8192, 16384):
        all_pairs = t * (t + 1) // 2
        kept = sum(4 * min(512, i // 4) + i % 4 for i in range(1, t + 1))
        assert (kept == all_pairs) == (t < 2052)
        for model, ffn, heads, recur in [
            ("Qwen3-0.6B", 28 * 3072, 28 * 16, 0),
            ("Qwen3.5-9B", 32 * 12288, 8 * 16, 24 * 32),
            ("Qwen4-35B-A3B", 40 * 9 * 512, 10 * 16, 30 * 32),
        ]:
            att = heads * (kept if model.startswith("Qwen4") else all_pairs)
            data.append([model, t, ffn * t, heads * all_pairs, att,
                         recur * 128**2 * t, 2 * recur * 128 * t])
    save("sites", "model T active_ffn dense_causal_scores selected_score_bound full_state_cells two_read_cells", data)


measure()
sizes()
