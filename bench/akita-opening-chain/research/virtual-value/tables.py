"""I0481. Verify both columns of every mass table including the sentinel."""
import csv, hashlib, math
from pathlib import Path
import numpy as np

tau=64*math.sqrt(128)*(26/16)**2
out=Path(__file__).resolve().parents[2]/"results/virtual-value"
with (out/"tables.csv").open("w") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow(["bits","positive","first_zero","last_rise","max_step","slack_1024","sha256"])
    for b in (12,14,16,17,18,20):
        R=1<<b
        e=np.floor(np.exp(-np.arange(131072)/tau)*R+.5).astype("<i8")
        p=np.r_[R+1,e[:-1]]
        assert e[0]==R and e[-1]==0 and (p>=e).all()
        assert (1911*(p-e-1)<=e).all()
        w.writerow([b,(e!=0).sum(),np.argmin(e),np.nonzero(p>e)[0][-1],max(p-e),1024+R//1911,
                    hashlib.sha256(e.astype("<i4")).hexdigest()])
