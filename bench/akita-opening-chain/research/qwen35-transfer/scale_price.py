"""I0637. Check all price rows, contrast aligned and fixed widths and price the auxiliary table."""
import csv,lzma,itertools
import numpy as np
from decoder_data import read,save,out
if not __debug__:raise RuntimeError("enable assertions")
comparisons=[];price=[];quality=[];total=0
# At full 1024 padded height every new trace plane costs two application fields.
def table(v,h):
    r={16:5,17:7,18:7,19:8,20:9}[h]
    bits={16:0,17:24,18:24,19:28,20:30}[h]
    columns=1<<r
    assert 32+bits*(1<<(h-16))<=columns
    words=((v+1023)//1024)*1024*1024
    slots=words>>bits if bits else 0
    extra=(columns-32)//16
    rounds=16*(2*(columns-32)+3*16*(r-5))
    D=65536*(2**32-1)+(2**h*(2**bits-1)+(slots<<bits) if bits else 0)
    assert D>=words and D**2*2**151<(2**64-59)**4
    return dict(columns=columns,digits=bits,slots=slots,extra_planes=extra,
                upper_B=4*slots,per_lane_B=rounds+32*extra)
for tag in ['4','08']:
    data={};groups={}
    for b in (10,11,12):
        stem='wide'+tag+'-q'+str(b)
        summary=read(stem)
        model=summary[0]['model']
        ref=next(r for r in read('cover-summary') if r['model']==model and int(r['bits'])==b)
        baseline={int(r['k']):r for r in read('direction-price') if r['model']==model and int(r['b'])==b}
        v=int(ref['rows']);names=sorted({r['subset'] for r in summary if r['subset']!='all'})
        assert len(names)==8
        metrics=('j','e','m','L','high','outsiders','bytes')
        def key(k,h,mode):return (b,k,h,mode)
        lookup={(r['subset'],key(int(r['k']),int(r['h']),r['arm'])):r for r in summary}
        assert len(summary)==len(lookup)==9*26
        bins={k:np.zeros((8,1023,len(metrics)),dtype=np.int64) for (s,k) in lookup if s=='all'}
        with lzma.open(out/(stem+'.csv.xz'),'rt') as f:
            for row in csv.DictReader(f):
                z=key(int(row['k']),int(row['h']),row['arm'])
                block=bins[z]
                idx=names.index(row['history'])
                t=int(row['t'])
                assert 0<=t<1023 and block[idx,t,0]==0
                block[idx,t]=tuple(map(int,(row[m] for m in metrics)))
                total+=1
        for z,block in bins.items():
            _,k,h,mode=z
            info=lookup['all',z]
            j,e,m,L,H,N,Y=block.transpose(2,0,1)
            assert np.all((1<=j)&(j<=256)) and e.min()>=0 and e.max()<=int(ref['E'])
            assert m.max()==int(info['max_m'])<=int(info['limit'])
            assert (8192*j*m+int(ref['A'])).max()<2**32
            assert H.min()>=0 and N.min()>=0 and (H+N+k).max()<=v
            assert np.array_equal(Y,5*(H+k)+13*N)
            history=Y.sum(1)+4092
            edges=N.sum(1)+k*1023
            for i,name in enumerate(names+['all']):
                a=lookup[name,z]
                part=block if name=='all' else block[i]
                for col,field in [(4,'high'),(5,'outsiders'),(6,'list_B')]:
                    assert part[...,col].sum()==int(a[field])
                assert int(a['total_B'])==int(a['list_B'])+4*int(a['n'])
                assert int(a['edges'])==int(a['outsiders'])+k*int(a['n'])
            assert history.sum()==int(info['total_B'])
            if h==16:assert history.sum()==int(baseline[k]['original_B'])
            if mode=='same' and h>16:assert np.array_equal(block[:,:,:3],bins[key(k,16,'same')][:,:,:3])
            wire=table(v,h)
            fees=[8*(wire['upper_B']+l*wire['per_lane_B']) for l in [1,2]]
            data[z]=block
            counts={f:int(info[f]) for f in ['limit','max_m','high','outsiders','edges','zero','list_B','ceiling_B','total_B']}
            row=dict(model=model,b=b,k=k,h=h,offset=h-b,arm=mode,changed=baseline[k]['changed'],KL=baseline[k]['KL'],
                fit=np.count_nonzero(edges<=2**18),max_edges=edges.max(),**counts,**wire,
                single_B=history.sum()+fees[0],pair_B=history.sum()+fees[1])
            price.append(row)
            if mode in ('extended','same') and (mode=='extended' or h==16):
                groups[b,k,h]=row
        print(model,b,total,flush=True)
    for k in (1,20):
        for b in (10,11,12):
            rows=[p for p in price if p['model']==model and p['k']==k and p['b']==b and p['fit']==8]
            for charge in ('total_B','single_B','pair_B'):
                if not rows:continue
                v=min(rows,key=lambda p:p[charge])
                quality.append(dict(model=model,k=k,b=b,changed=v['changed'],KL=v['KL'],charge=charge,
                                 h=v['h'],arm=v['arm'],cost=v[charge],max_edges=v['max_edges']))
        for a,b in itertools.combinations([10,11,12],2):
            for kind in ('offset','fixed'):
                for h in range(16,21):
                    u=h+b-a if kind=='offset' else h
                    if u>20:continue
                    def values(b,h):return data[b,k,h,'same' if h==16 else 'extended']
                    x=values(a,h);y=values(b,u)
                    d=y[:,:,6]-x[:,:,6]
                    left=int(groups[a,k,h]['total_B']);right=int(groups[b,k,u]['total_B'])
                    assert d.sum()==right-left
                    histories=np.abs(d.sum(1))/(x[:,:,6].sum(1)+4092)
                    same=x==y
                    comparisons.append(dict(model=model,k=k,b0=a,b1=b,alignment=kind,h0=h,h1=u,n=d.size,
                        cost0=left,cost1=right,delta_B=d.sum(),abs_B=np.abs(d).sum(),
                        abs_ratio=np.abs(d).sum()/left,worst_history_ratio=histories.max(),
                        same_step=same[:,:,0].sum(),same_e=same[:,:,1].sum(),same_high=same[:,:,4].sum(),
                        same_out=same[:,:,5].sum(),same_counts=np.all(same[:,:,4:6],axis=2).sum(),
                        same_cost=(d==0).sum(),p95=np.quantile(abs(d),.95),max_shift=abs(d).max()))
assert total==1276704 and len(price)==156
save('scale-price',price)
save('scale-quality',quality)
save('scale-pairs',comparisons)
print(total,len(price),len(quality),len(comparisons))
