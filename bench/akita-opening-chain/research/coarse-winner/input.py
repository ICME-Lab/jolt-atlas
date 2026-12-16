"""Compare the split public input with the complete original Q10 trace."""
from pathlib import Path
import hashlib, runpy, struct, sys
import numpy as np
base=Path(__file__).resolve().parents[2]
source,split=map(Path,sys.argv[1:3])
original=source/"p1001"
control=runpy.run_path(str(base/"research/qwen-fold/head-cover.py"))
request=(original/"request").read_bytes()
assert request==(split/"public/request").read_bytes()
p,r,*ids=struct.unpack("<II1025I",request)
x,win=control["rows"](original,np.array(ids),p,r)
state=np.fromfile(split/"public/state",dtype="<i4",count=1024**2).reshape(1024,1024)
np.testing.assert_array_equal(state[p-1:],x)
print(hashlib.sha256(request).hexdigest(),hashlib.sha256(x.astype("<i4").tobytes()).hexdigest())
print(hashlib.sha256(control["weights"]).hexdigest(),int(min(win)),int(max(win)))
