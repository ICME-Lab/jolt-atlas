"""Retain observed process watermarks on either side of each large tree family."""
from pathlib import Path
import csv,sys
area,out=map(Path,sys.argv[1:])
data=[]
for r in csv.DictReader((out/'rotations.csv').open()):
    folder=area/'-'.join(r[k] for k in ['block','order','mode'])
    stamps=[]
    for line in (folder/'p1001/infer.log').read_text().splitlines():
        if line.startswith('footprint,'):
            _,name,k,used,peak=line.split(',')
            stamps.append((name,int(k),int(used),int(peak)))
    # These are cumulative peaks as observed at a checkpoint. The maximum
    # may occur before the checkpoint and outlive the associated arrays.
    def last(name):return next(t for t in reversed(stamps) if t[0]==name)
    cut=last('range_cut')
    fraction=last('fraction_cut')
    ranges=last('qa_ranges')
    residual=last('state_tree')
    ended=last('write')
    peak=int(r['peak_B'])
    assert len([s for s in stamps if s[0]=='paired_restore'])==16
    assert cut[3]<=ranges[3]<=fraction[3]<=last('qa_open')[3]<=residual[3]<=ended[3]<=peak
    new=next(s for s in stamps if s[3]==ended[3])
    data.append(dict(block=r['block'],order=r['order'],mode=r['mode'],range_cut_live_B=cut[2],
        through_ranges_B=ranges[3],fraction_cut_live_B=fraction[2],through_fraction_cut_B=fraction[3],
        through_fractions_B=last('qa_fractions')[3],through_attention_B=last('qa_open')[3],
        through_residual_B=residual[3],through_write_B=ended[3],observed_B=peak,
        first_final_marker=new[0],index=new[1]))
assert len(data)==9
with (out/'watermarks.csv').open('w') as f:
    w=csv.DictWriter(f,data[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
