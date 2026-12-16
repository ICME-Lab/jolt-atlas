"""Serial warm producer + one transfer + warm reader, no measured network."""
from pathlib import Path
import csv,sys
root=Path(sys.argv[1])
def data(name):
    with (root/(name+'.csv')).open() as f:
        return {(int(x['trial']),x['mask'],x['variant']):x for x in csv.DictReader(f)}
p,v=data('prove'),data('verify')
assert p.keys()==v.keys() and len(p)==16
rows=[]
for mask in ('r20','r20sink'):
    for t in range(4):
        a,b=(t,mask,'disclose'),(t,mask,'compact')
        saved=int(p[a]['wire'])-int(p[b]['wire'])
        delta=lambda x:float(x[b]['warm'])-float(x[a]['warm'])
        add=delta(p)+delta(v)
        assert saved>0
        rows.append(dict(mask=mask,trial=t,bytes_saved=saved,producer_delta=delta(p),
            reader_delta=delta(v),combined_delta=add,break_even_mbyte_s=saved/(1e6*add) if add>0 else '',
            delta_at_125=add-saved/125e6,delta_at_1250=add-saved/1250e6))
with (root/'serial.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
