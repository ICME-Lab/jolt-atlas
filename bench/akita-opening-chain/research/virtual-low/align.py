"""Price aligned splitting, and check the hypotheses in F1611 through F1615."""
from pathlib import Path
import csv,sys
if not __debug__:raise RuntimeError("checks require assertions")
root=Path(sys.argv[1])
sites=list(csv.DictReader((root/'sites.csv').open()))
qk=0
plain=0
bounds=[]
cases=0
for row in sites:
    op=row['site']
    k,n,l=map(int,[row['shift'],row['cells'],row['layer']])
    rotary=op in ('Q','K')
    m=28 if rotary else 17
    t,h=1<<(m-k),1<<(k-1)
    if rotary:qk+=n
    else:plain+=n
    z=5120*2047*4096
    y=1<<15
    if rotary:z*=8192
    if op in ('G','GR'):y=256*(1<<14)+128
    if op=='R':y=8*(1<<15)+7
    if op in ('O','D'):y=2*(1<<39)
    if op=='D':z=16384*4095*32768*4096
    assert t*z<=1<<60 and 0<t*h<=1<<27
    assert (y+1)<<m<=1<<58
    bounds.append((op,l,k,m,t,t*z,t*h,(y+1)<<m))
    for b in (range(17,29) if rotary else [17]):
        B,w=1<<b,1<<(m-b)
        assert t*2*h==B*w
        for u in [-y,-32768,-1,0,1,32639,y]:
            for d in [-h-1,-h,-h+1,-1,0,h-1,h,h+1]:
                x=u*2*h+d
                if abs(x)>z:continue
                q=(x+h)//(2*h)
                g,low=divmod(t*(x+h),B)
                wide,H=divmod(g,w)
                assert wide==q and t*(x+h)==low+B*(w*q+H)
                assert (-32768*w<=g<32640*w)==(-32768<=q<=32639)
                assert min(2047,max(-2047,q))==min(2047,max(-2047,g//w))
                cases+=1
def save(name,header,rows):
    with (root/name).open('w',newline='') as f:
        c=csv.writer(f,lineterminator='\n')
        c.writerow(header.split())
        c.writerows(rows)
save('bounds.csv','site layer shift target lift abs_scaled_product scaled_half abs_scaled_key',bounds)
print('sites',len(bounds),'plain',plain,'rotary family',qk,'signed controls',cases)
for i,name in enumerate(['scaled product','scaled half','scaled key'],5):
    r=max(bounds,key=lambda r:r[i])
    print('maximum',name,r[i],'first',r[0],r[1], 'ceil bit exponent',(r[i]-1).bit_length())
rows=[]
for b in range(17,29):
    H=28-b
    low=(1<<b)+(0 if b==17 else 1<<17)
    for joint in [0,1]:
        high=(65408<<H) if joint else (65408+((1<<H) if H else 0))
        occ=plain+qk*(2 if joint else 2+int(H>0))
        rows.append([b,joint,H,qk*(16+H)//8,low,high,low+high,occ,(low+high)*4*24*24])
save('aligned.csv','qk_low joint high_bits packed_qk_B low_rows other_rows total_rows occurrences replicated_count_B',rows)
for joint in [0,1]:
    best=min((row for row in rows if row[1]==joint),key=lambda r:r[6])
    print('minimum rows, joint',joint,'bits',best[0],'total rows',best[6],'occurrences',best[7])
# Materialize the full joint table for the best b. The last 128 quotient rows are invalid.
import numpy as np
b=22
W=1<<(28-b)
G=np.arange(-32768*W,32640*W,dtype=np.int64)
Q=G//W
clipped=np.clip(Q,-2047,2047)
assert min(G[0],G[-1])==-(1<<21)
assert np.array_equal(Q,np.repeat(np.arange(-32768,32640,dtype=np.int64),W))
assert np.array_equal(clipped,np.repeat(np.clip(np.arange(-32768,32640),-2047,2047),W))
print("checked packed clamp rows",G.size,"first",int(G[0]),"last",int(G[-1]))
