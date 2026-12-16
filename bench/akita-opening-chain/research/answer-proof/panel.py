"""E03089. Select before inspecting any ground truth, model output or length."""
from pathlib import Path
from hashlib import sha256
import csv,sys
import pyarrow.parquet as pq
source,dest=map(Path,sys.argv[1:])
def sha(b):return sha256(b).hexdigest()
assert sha(source.read_bytes())=='ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59'
keys=sorted(sha(r['question'].encode()) for r in pq.read_table(source,columns=['question']).to_pylist())
assert len(keys)==len(set(keys))==1319
panel=sorted((sha(('akita-attention-v1/'+d).encode()),i,d) for i,d in enumerate(keys) if i>=256)[:64]
with (dest/'panel.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['index','rank_sha256','item','question_sha256'])
    for i,x in enumerate(panel):w.writerow([i,*x])
print(len(panel),sha((dest/'panel.csv').read_bytes()))
