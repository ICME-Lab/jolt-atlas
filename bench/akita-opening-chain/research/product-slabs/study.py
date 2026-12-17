"""I0571 and I0573. Compare one change at a time and both at once."""
from pathlib import Path
import sys
code=Path(__file__).resolve().parents[1]/'tied-terminal/panel.py'
work,output=map(Path,sys.argv[1:])
out=output.parent/'tied-terminal'
if not (work/'public').exists():(work/'public').mkdir()
# Only the reader, catalog, local model pin and independent policy checks are shared.
script=code.read_text().split('assert len(src)')[0]
script=script.replace('work,out=map(Path,sys.argv[1:])','').replace('build/target/release/vocabulary-proof','build/slabs')
script=script.replace("str(mode),item,arm]","str(mode),item,arm,str(cap)]")
script=script.replace('    return r\n','''    local,remaining,r['local_s']=re.search(r'(?m)^local,(.*)$',proc.stderr)[1].split(',')
    assert int(local)+int(remaining)==int(r['original'])
    r['local']=local
    return r
''')
script=script.replace("    assert a['slots']==g['padded_'+arm] and a['centers']==g['match' if arm=='stars' else 'edges']",'''    info=known[item,names[mode]]
    for key,reference in [('slots','after'),('centers','stars'),('local','local')]:
        assert a[key]==b[key]==(info[reference] if arm=='local' else dict(slots=info['before'],centers=info['original'],local='0')[key])''')
exec(script)
known={(x['item'],names[int(x['scale']=='524288')]):x for x in load('tied-terminal/known')}
def profile(words,cap):
    sizes=[]
    while words:
        s=min(words,1<<21);words-=s
        b=s.bit_length()-1
        assert 1<<b==s
        while sizes and sizes[-1]==b and b<cap:
            sizes.pop();b+=1
        sizes.append(b)
    return dict(slabs=len(sizes),peak_bits=max(sizes),draws=sum(b*(b+3)//2 for b in sizes),
        tree_bytes=16*sum(b*(b+2) for b in sizes),device_rounds=sum((b-12)*(b-9)//2 for b in sizes))
todo=[]
for row in sorted(src,key=lambda x:x['item'] not in ('1245','525','996','1007')):
    for mode in [0,1]:
        if row['item'] in ('1245','525','996','1007'):
            todo.extend((row,mode,c,arm) for c,arm in [(21,'local'),(24,'stars')])
        if row['item']=='1245' and mode==0:
            todo.extend((row,mode,c,'stars') for c in (22,23,25,26))
        todo.append((row,mode,24,'local'))
todo.extend((row,mode,21,'stars') for row in src if row['item'] in ('525','1245') for mode in [0,1])
dest=output/'panel.csv'
records=load('product-slabs/panel') if dest.exists() else []
done={(r['item'],r['mode'],int(r['cap']),r['arm']) for r in records}
for row,mode,cap,arm in todo:
    item=row['item']
    if (item,names[mode],cap,arm) in done:continue
    base_row=next(r for r in load('tied-terminal/panel') if r['item']==item and r['mode']==names[mode] and r['arm']=='stars')
    shutil.copyfile(work.parent/'tied-terminal/public'/item,work/'public'/item)
    entry=prove(row,mode,arm)
    for k in ['evidence_sha256','padded','live','original']:assert entry[k]==base_row[k]
    original=profile(int(entry['padded']),21)
    current=profile(int(entry['padded']),cap)
    savings=original['tree_bytes']-current['tree_bytes']+32*(int(base_row['slots']).bit_length()-int(entry['slots']).bit_length())
    assert int(base_row['reduction_bytes'])-entry['reduction_bytes']==savings
    entry.update(cap=cap,**current,**{'old_'+k:v for k,v in original.items()})
    records.append(entry)
    with dest.open('a') as f:
        writer=csv.DictWriter(f,entry,lineterminator='\n')
        if len(records)==1:writer.writeheader()
        writer.writerow(entry)
    print(len(records),item,mode,cap,arm,entry['draws'],entry['wire'],flush=True)
assert len(records)==len(todo)==152
