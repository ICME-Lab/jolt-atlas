"""Count physical words and causal visits. Check mass profiles independently of timings."""
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

reg, saved = map(Path,sys.argv[1:])
data=reg.read_bytes()
assert hashlib.sha256(data).hexdigest()=='7d186eb754fc37d88da405c70c0f9340747ab92f0e16c21c861bc5348563b153'
result=saved/'length'
result.mkdir(exist_ok=True)
registration=json.loads((saved/'registration.json').read_bytes())
assert hashlib.sha256(data[48:-256]).hexdigest()==registration['constants']
assert data[16:48].hex()==registration['weights']
o_cap=max(b['o_cap'] for b in registration['bounds'])
v_cap=max(b['v_cap'] for b in registration['bounds'])
assert o_cap%64==0

def write(name,records):
    with (result/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
        w.writeheader()
        w.writerows(records)

widths=[1024,2048,4096,4097,8192,16384,32768,65534,65535,65536]
tau=64*math.sqrt(128)*(26/16)**2
mass,flat=[],[]
for m in [4096,8192,16384,32768,65536,262144]:
    e=[math.floor(m*math.exp(-g/tau)+0.5) for g in range(131072)]
    if m==4096:
        assert struct.unpack_from('<131072h',data,287472)==tuple(e)
    prior=[m+1]+e[:-1]
    steps=[p-v for p,v in zip(prior,e)]
    assert min(steps)==0 and e[32768]==0
    c=min(v//(a-1) for a,v in zip(steps,e) if a>1)
    assert c>0 and all(c*(a-1)<=v for v,a in zip(e,steps))
    change=next(i for i in range(len(e)) if steps[i]>1 and e[i]//(steps[i]-1)==c)
    if m==4096:
        witness=[change,next(i for i in range(len(e)) if e[i]==m-e[change] and steps[i]==1)]
        zero=e.index(0)
        for n in [65534,65535]:
            assert sum(e[i] for i in witness)==m
            assert sum(prior[i] for i in witness)+(n-2)*prior[zero]==m+n+2
        write('tight',[dict(gap=i,e=e[i],previous=prior[i]) for i in [*witness,zero]])
    k=(1<<18)//m
    mass.append(dict(mass=m,output_factor=k,first_zero=e.index(0),changes=sum(a>0 for a in steps),
        max_step=max(steps),step_price=c,attained_gap=change,slack_bonus=m//c-1,
        guaranteed_length=65536-m//c,largest_label=m+1,av_cap=v_cap*m,
        o_cap=o_cap//k,exact_unscaled=o_cap//k<1<<53))
    for n in [2,3,17,18,*widths]:
        g=next(i for i,w in enumerate(e) if w*n<=m)
        assert prior[g]*n>m
        fill=m-n*e[g]
        # Against uniform normalized weights on a constant logit vector.
        p,r=divmod(fill,steps[g])
        assert p<n and n*e[g]+p*steps[g]+r==m
        err=(p*abs(n*prior[g]-m)+abs(n*(e[g]+r)-m)+(n-p-1)*abs(n*e[g]-m))
        if n*c>m:
            assert steps[g]==1 and r==0 and err==2*p*(n-p)
        flat.append(dict(n=n,mass=m,gap=g,entry=e[g],fill=fill,self_mass=e[g]+fill,
            tv_numer=(n-1)*fill,tv_denom=n*m,tv=(n-1)*fill/(n*m),
            jump=steps[g],pivot=p,residual=r,pivot_tv=err/(2*n*m)))
write("mass",mass)
write("flat",flat)

shapes=[]
for n in widths:
    chunks=(n+1023)//1024
    heads=1152
    query=heads*n
    pairs=query*(n+1)//2
    gates=36*9728*n
    # Full-width scaling of the present trace, excluding other arena clients.
    gap=4*query*n
    trace_linear=n*(4096*512*2+1027*512+365*512+73*256+1152*12+36*9728*8+32+20*16+4)
    trace=trace_linear+gap+16*(1<<19)+4
    shapes.append(dict(t=n,prompt_if_r1001=n-1000,causal_pairs=pairs,gate_sites=gates,
        all_sites=pairs+gates,live_cache_bytes=24*(pairs+gates),
        dense_gap_bytes=gap,packed_triangle_bytes=(17*pairs+7)//8,
        layer_fp64_scores_bytes=8*32*n*n,trace_bytes=trace,trace_nogap_bytes=trace-gap,
        model_plus_trace_bytes=trace+(1<<33),body_macs=n*36*2560*(6144+4096+3*9728),
        dense_qk_av_macs=2*128*query*n,causal_qk_av_macs=2*128*pairs,
        current_head_macs=2*152064*2560*n,logical_head_macs_r1001=151936*2560*1001,
        ordinary_word_sites=3069*512*n,wide_word_sites=1027*512*n,
        causal_chunk_pairs=chunks*(chunks+1)//2,
        separate_gap_hist_bytes=chunks*(chunks+1)//2*(1<<17)*8*2,
        padded_gap_hist_bytes=(1<<17)*8*2*(1<<((chunks*(chunks+1)//2-1).bit_length())),
        repeated_dictionary_bytes=chunks*(chunks+1)//2*(1<<23)*8*2))
write('shapes',shapes)
