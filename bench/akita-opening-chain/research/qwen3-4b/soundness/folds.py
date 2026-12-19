"""Exact arithmetic for the single-source folded suffix in I0809."""
import csv
import json
import math
import re
from fractions import Fraction
from pathlib import Path

base = Path(__file__).resolve().parents[5]
files = base / "bench/akita-opening-chain/results/qwen3-4b/soundness"
catalog = json.loads((base / "qwen3-proof/native/joint.catalog").read_text())
only, = catalog["rows"]
schedule = only["schedule"]
with (files / "joint.csv").open() as handle:
    rows = list(csv.DictReader(handle))
levels = [schedule["root"], *schedule["recursive_folds"]]
terminal = schedule["terminal"]
q = (2**64 - 59)**2
small = math.comb(64, 31)*math.comb(33, 10)*2**41
large = math.comb(128, 31)*2**31
assert min(small, large) >= 2**128
table = []
tree = 1
index = 0
guards = 0
count = 0
ordinary = Fraction()
for h in range(8):
    tail = h == 7
    if tail:
        blocks = [terminal["blocks"]["live_blocks"]]
        configs = [terminal["fold_challenge_config"]]
        modes = ["EvaluationTrace"]
    else:
        level = levels[h]
        params = level["params"]
        entries = params["groups"]["entries"]
        assert all(g["setup_natural_len"] is None for g in entries)
        assert all(g["profile"]["group"]["num_polynomials"] == 1 for g in entries)
        blocks = [g["profile"]["blocks"]["live_blocks"] for g in entries]
        modes = [g["opening"]["opening_method"] for g in entries]
        configs = [g["opening"]["fold_challenge_config"] for g in entries]
        assert params["payload_mode"] == ("Compressed" if h < 6 else "Raw")
        assert params["witness_chunk"] == {"num_chunks": 1, "num_activated_levels": 0}
        assert params["ring_relation_mode"] == ("QuotientLift" if h < 4 else "ReducedEvaluation")
        for g in entries:
            route = g["profile"]["inner"]["matrix"]["security_route"]
            if h < 5:
                assert "Linf" in route
            else:
                assert "Direct" in route["L2"]["norm_proof_shape"]
    dimensions = []
    for mode, config in zip(modes, configs):
        if h < 4:
            d = mode["SubringCoefficientPacking"]["challenge_subring_dimension"]
        else:
            assert mode == "EvaluationTrace"
            d = 128
        assert d in (64,128)
        assert config == {"count_pm1":31,"count_pm2":10 if d == 64 else 0}
        dimensions.append(d)
    w = sum(blocks)
    index += w
    tree *= (1+w)*(1 if tail else 2)
    mu = (level["output_witness_len"]-1).bit_length() if not tail else 0
    tensor = 0 if h < 4 else (levels[h-1]["output_witness_len"]-1).bit_length()-1
    visits = [r for r in rows if int(re.search(r"level: (\d+)", r["site"])[1]) == h]
    group = [int(r["multiplicity"]) for r in visits if r["kind"] == "FoldChallengeGroup"]
    assert group == [x+1 for x in blocks]
    sites = []
    cost = Fraction()
    for r in visits:
        key = r["site"].split()[0]
        if r["kind"] != "ProofOfWork" or key == "EvaluationBatch":
            continue
        if key == "SumcheckRound":
            key = re.search(r"protocol: (\w+)", r["site"])[1]
        if key == "PhysicalL2":
            assert h in (5,6)
            key = "Stage1"
        sites.append(key)
        price = {"RingSwitchAlpha":[4095,511,255,255,255,255,255,0][h],
                 "Tau0Point":mu,"Tau1Point":[6,4,4,4,4,4,3,0][h],
                 "Stage1":5,"Stage2":3,
                 "CompressionBinary":1,"L2NormMerge":1,"L2VirtualBatch":1,
                 "Stage2Batch":1,"ExtensionOpeningPoint":1, "ExtensionOpeningReduction":2}[key]
        bits = int(r["bits"])
        assert price <= 2**bits
        cost += Fraction(price, 2**bits)
        guards += int(bits >= 2)
    if not tail:
        assert all(sites.count(k) == 1 for k in ("RingSwitchAlpha", "Tau0Point", "Tau1Point", "Stage2Batch"))
    assert sites.count("CompressionBinary") == int(h < 6)
    assert sites.count("ExtensionOpeningPoint") == int(h >= 4)
    assert sites.count("L2NormMerge") == sites.count("L2VirtualBatch") == int(h in (5,6))
    assert sites.count("Stage1") == sites.count("Stage2") == mu
    assert sites.count("ExtensionOpeningReduction") == tensor
    ordinary += cost
    count += len(sites)
    table.append(dict(level=h, blocks=blocks, dimension=dimensions, mu=mu, tensor=tensor,
                      ordinary_sites=len(sites), ordinary_units=str(cost)))
assert (index,count,guards)==(1595,412,391)
cap = 7361+index+count
cutoff = math.ceil(Fraction(cap,231))
untouched = guards+1-cutoff
assert 4**untouched > q
print(json.dumps(dict(levels=table, q=q, unfiltered_64=small, unfiltered_128=large,
                      ordinary_units=str(ordinary), ordinary_sites=count, fold_coordinates=index,
                      cheap_gates=guards, tree0=tree, two_cut_tree=4*tree,
                      suffix_units_upper=index+count, revised_units_upper=cap,
                      cutoff=cutoff, untouched=untouched,
                      short_exponent=2*untouched, linear_units=232,
                      linear_exponent=math.log2(q/232), residual_at_64=math.log2(q/232)-64,
                      extra_linear_units_for_120=(q-1)//(2**120)-232,
                      extra_linear_units_for_100=(q-1)//(2**100)-232),indent=2))
