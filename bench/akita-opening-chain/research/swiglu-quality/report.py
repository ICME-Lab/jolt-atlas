from pathlib import Path
import csv,sys
import numpy as np

def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def report(rows,out,cases):
    by={a:[r for r in rows if r['mode']==a] for a in cases}
    inv=[r['item'] for r in by['base']]
    assert all([r['item'] for r in group]==inv for group in by.values())
    n=np.array([r['n'] for r in by['base']])
    ix=np.random.default_rng(3111).integers(0,len(n),(30000,len(n)))
    totals=[]
    measures={}
    for label,group in by.items():
        def field(k):return np.array([r[k] for r in group])
        row=dict(mode=label,requests=len(group),positions=int(n.sum()))
        for k in ['correct','changed','strong','strong_changed']:row[k]=int(field(k).sum())
        for k in ['kl','nll','changed','correct','strong_changed']:
            vec=field(k)*n if k in ('kl','nll') else field(k)*100
            measures[label,k]=vec
            row[k if k in ('kl','nll') else k+'_pp']=vec.sum()/n.sum()
        row['kl_peak']=field('kl_peak').max()
        row['gap_peak']=field('gap').max() if label!='base' else ''
        row['gap_overflow']=int((field('gap')>=131072).sum()) if label!='base' else ''
        for k in ['h_peak','x_peak','up_peak','product_peak','a_peak','y_peak','g_peak','unique','dense_bits',
                  *[f'exc{b}' for b in range(17,24)]]:
            row[k]=int(field(k).max()) if group[0][k]!='' else ''
        for k in ['clipped','cells']:row[k]=int(field(k).sum()) if group[0][k]!='' else ''
        row['no_fit']=int((field('dense_bits')==0).sum()) if group[0]['dense_bits']!='' else ''
        totals.append(row)
    comparisons=[]
    weights=n[ix].sum(1)
    for label in cases[1:]:
        for ref in ['base','g26']+(['s'+label[1:]] if label in ['v16','v17'] else []):
            if label==ref:continue
            row=dict(mode=label,reference=ref)
            for k in ['kl','nll','correct','changed','strong_changed']:
                values=measures[label,k]-measures[ref,k]
                lo,hi=np.quantile(values[ix].sum(1)/weights,[.025,.975])
                row[k]=values.sum()/n.sum()
                row[k+'_lo'],row[k+'_hi']=lo,hi
            comparisons.append(row)
    save(out/'items.csv',rows)
    save(out/'summary.csv',totals)
    save(out/'paired.csv',comparisons)
    print('panel',len(n),'KL',[(r['mode'],round(r['kl'],6)) for r in totals],flush=True)
