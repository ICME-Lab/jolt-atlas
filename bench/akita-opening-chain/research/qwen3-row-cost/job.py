"""I0613. Prepare all sources, cache identities and tapes before leasing one H100."""
from pathlib import Path
import csv,hashlib,io,json,shutil,subprocess as sp,sys,tarfile
if not __debug__:raise RuntimeError('enable checks')
app,stage,inputs,dest=map(lambda p:Path(p).resolve(),sys.argv[1:5])
here=Path(__file__).resolve().parent
bench=here.parent/'qwen3-device'
refs=here.parents[1]/'results/qwen3-soundness/paired/verified.csv'
dest.mkdir(parents=True)
terminal=sys.argv[5:]==['contracted']
mixed=terminal or sys.argv[5:]==['joined']
striding=mixed or sys.argv[5:]==['stride']
widening=striding or sys.argv[5:]==['wide']
comparison=sys.argv[5:]==['tree']
counting=widening or comparison or sys.argv[5:]==['counts']
pricing=counting or sys.argv[5:]==['gaps']
slack=pricing or sys.argv[5:]==['slack']
hidden=slack or sys.argv[5:]==['hidden']
cover=hidden or sys.argv[5:]==['columns']
extended=cover or sys.argv[5:]==['final']
arms=['factored','final'] if extended else ['control','center','interval','factored']
if cover:arms=['four','hidden'] if hidden else ['final','box','four','eight']
if slack:arms=['slack','price','gaps'] if pricing else ['hidden','slack']
if counting:arms=['gaps','counts']
if comparison:arms=['counts','cover','tree']
if widening:arms=['cover','wide']
if striding:arms=['wide','stride']
if mixed:arms=['stride','packed','joined']
if terminal:arms=['joined','weighted','contracted']
cases=[]
def case(arm,name,method,reqs,shape=(1024,1001,1),**control):
    cases.append(dict(label=arm+'-'+name,arm=arm,method=method,requests=reqs,shape=shape,**control))
for j,order in enumerate([arms,arms[::-1]]):
    for arm in order:
        case(arm,'vector'+str(j),'vectors-split',['vfresh']*9)
for arm in arms:
    case(arm,'original','split',['basefresh']*7)
for arm in arms[::-1]:
    case(arm,'pair','pair-split',['fresh']*5)
for arm in (arms if pricing else arms[1:]):
    case(arm,'tiny','pair-single',['demo']*2,[1,1,1])
    case(arm,'small','pair-single',['mini','other','badid','badtarget','badseed',
         'badlimit','badsplit','badpolicy','other','mini'],[13,3,1])
    case(arm,'sample','pair-single',['sample']*2,[244,151,20])
last=arms[-1]
case(last,'forms','pair-single',['mini','other'],[13,3,1],direct_forms=True,half_hist=True)
case(last,'short','pair-split',['shape257']*2,[257,8,1])
case(last,'cross','pair-split',['shape513']*2,[513,17,20])
case(last,'changed','pair-split',['fresh','badlast','fresh'])
if cover:
    case(last,'dupe','pair-single',['mini','other'],[13,3,1],duplicate=True,global_hist=True)
    case(last,'edge','pair-split',['shape1024']*2,[1024,1024,20])
    case(arms[0] if slack else 'four','edge','pair-split',['shape1024']*2,[1024,1024,20])
if comparison:case('cover','edge','pair-split',['shape1024']*2,[1024,1024,20])
if pricing:
    for arm in arms[:-1]:
        case(arm,'short','pair-split',['shape257']*2,[257,8,1])
        case(arm,'cross','pair-split',['shape513']*2,[513,17,20])
    if not counting:case('price','edge','pair-split',['shape1024']*2,[1024,1024,20])
    for arm in arms:
        case(arm,'more','pair-split',['p1001','constant','last'])
        for t,r,k in [(16,3,20),(17,1,1),(33,33,20),(65,13,1),(129,7,20)]:
            case(arm,'pad'+str(t),'pair-single',['shape'+str(t)],[t,r,k])
if hidden:
    case(last,'dense','pair-single',['mini','other'],[13,3,1],dense=True,canonical=True)
    case(last,'ragged','pair-split',['shape513'],[513,17,20],direct_forms=True)
for fault in range(1,12 if hidden else 6 if cover else 4 if extended else 7):
    if slack and fault in (8,9):
        case(last,'fault'+str(fault),'vectors-split',['vfresh'],fault=fault)
    else:case(last,'fault'+str(fault),'pair-single',['demo'],[1,1,1],fault=fault)
if counting:
    for fault in range(12,21 if comparison else 17):
        case(last,'fault'+str(fault),'pair-single',['demo'],[1,1,1],fault=fault)
if widening:
    case(last,'retained','pair-single',['shape129'],[129,7,20],retain=True,half_hist=True)
    case(last,'separate','pair-single',['shape129'],[129,7,20],separate=True,global_hist=True)
    for fault in range(17,24):
        case(last,'fault'+str(fault),'pair-single',['shape129'],[129,7,20],fault=fault)
if striding:
    for fault in range(24,31):
        case(last,'fault'+str(fault),'pair-single',['shape129'],[129,7,20],fault=fault)
if mixed:
    cases[:]=[c for c in cases if 'fault' not in c]
    case(arms[1],'edge','pair-split',['shape1024']*2,[1024,1024,20])
    case(last,'fault31','vectors-split',['vfresh'],fault=31)
    for fault in range(32,38):
        case(last,'fault'+str(fault),'pair-single',['shape129'],[129,7,20],fault=fault)
if terminal:
    cases[:]=[c for c in cases if 'fault' not in c]
    for fault in range(38,52):
        case(last,'fault'+str(fault),'pair-single',['shape129'],[129,7,20],fault=fault)
assert len({x['label'] for x in cases})==len(cases)
meta=dest/'source'
meta.mkdir()
(meta/'plan').symlink_to(inputs/'plan',target_is_directory=True)
(meta/'bench.json').write_text(json.dumps(cases,indent=2)+'\n')
for f in ['pin','device.reg']+[q+'.ids' for q in sorted({q for c in cases for q in c['requests']})]:
    shutil.copyfile(inputs/f,meta/f)
sp.run([sys.executable,'-B',bench/'pack.py',app,meta/'plan',dest,*map(str,range(23,31)),
        '--author','--cache'],check=True)
with tarfile.open(dest/'bundle.tar','r:xz') as f:
    files={p.name:f.extractfile(p).read() for p in f if p.name!='inputs.sha256'}
for arm in arms:
    if arm=='control':continue
    for name in [k for k in files if k.startswith('app/')]:
        files[arm+'/'+name[4:]]=(stage/arm/'device'/name[4:]).read_bytes()
def edit(path,start,end,body):
    old=files[path].decode()
    a=old.index(start)
    b=old.index(end,a)
    files[path]=(old[:a]+body+old[b:]).encode()
if counting:
    # The measured binaries are the exact implementations from each kit.
    # Only the extra executable accepts deliberate disagreement controls.
    for name in list(files):
        if name.startswith(last+'/'):files['fault/'+name.split('/',1)[1]]=files[name]
    last='fault'
# All fault graphs are explicit benchmark controls, never a device verifier switch.
edit(last+'/advice.cuh','inline void advice(','inline void advice(',r'''
G void inconsistent(Shape h,Trace x,int fault){
    if(gid())return;
    int digit[]={0,1,2,5,6,9,0,0,3,12,4};
    int stage=fault==7?ST-1:0,t=0,offset=672;
    if(fault==8||fault==9){
        int k=0;
        while(k<ST*h.t&&!x.dirs[k].nj)k++;
        if(k==ST*h.t)return;
        stage=k/h.t;t=k%h.t;offset+=64;
    }
    if(fault==11)offset=0;
    x.word[(BIN_WORD+digit[fault-1])*h.m+t*K+offset+stage]^=1;
}
''' if slack else r'''
G void inconsistent(Shape h,Trace x,int fault){
    if(gid())return;
    // Before the stack input, once per requested test.
    int base[]={0,3,6,8,9,10,11,12,14,13};
    int slot=fault==11?454:BIN_WORD+base[fault-1];
    int pos=fault==10?672:0;
    x.word[slot*h.m+pos]^=1;
}
''' if hidden else r'''
G void inconsistent(Shape h,Trace x,int fault){
    if(gid())return;
    int first=x.origin[0];
    int low=(228+2*(first/K))*h.m+first%K;
    if(fault==1)x.coarse[(h.t-h.r)*K]^=1;
    if(fault==2)x.word[CARRY_WORD*h.m]^=1;
    if(fault==3&&first>=0)x.word[low]^=1;
    if(fault==4)x.word[COARSE_WORD*h.m]^=1;
    if(fault==5)x.word[(CARRY_WORD+EXTRA-1)*h.m+K-1]^=1;
}
''' if cover else r'''
G void inconsistent(Shape h,Trace x,int fault){
    if(gid())return;
    if(fault==1)x.coarse[(h.t-h.r)*K]^=1;
    if(fault==2)x.normq[0]^=1;
    if(fault==3)x.error2[0]^=1;
}
''' if extended else r'''
G void inconsistent(Shape h,Trace x,int fault){
    if(gid())return;
    int base[]={ROW_WORD,ROW_WORD+1,ROW_WORD+1,BIN_WORD,BIN_WORD+2,454};
    int i=base[fault-1]*h.m+(fault==3?A:0);
    x.word[i]^=1;
}
''')
edit(last+'/advice.cuh','    source_words<<<','    source_words<<<',r'''    if(const char* fault=std::getenv("Q3_FAULT")){
        int f=std::atoi(fault);
        need(f>=1&&f<=6,"negative control");
        inconsistent<<<1,32,0,s>>>(h,x,f);
    }
''')
if hidden:
    files[last+'/advice.cuh']=files[last+'/advice.cuh'].replace(b'f<=6,"negative control"',b'f<=11,"negative control"')
elif cover:
    # Change the auxiliary range entry only after the root input has been written.
    marker=last+'/advice.cuh'
    files[marker]=files[marker].replace(b'f<=6,"negative control"',b'f<=5,"negative control"').replace(
        b'inconsistent<<<1,32,0,s>>>(h,x,f);',b'if(f!=4&&f!=5)inconsistent<<<1,32,0,s>>>(h,x,f);')
    edit(marker,'    trace.commit(s);','    trace.commit(s);',r'''    if(const char* fault=std::getenv("Q3_FAULT"))
        if(std::atoi(fault)>=4)inconsistent<<<1,32,0,s>>>(h,x,std::atoi(fault));
''')
elif extended:
    files['final/advice.cuh']=files['final/advice.cuh'].replace(b'f<=6,"negative control"',b'f<=3,"negative control"')
if counting:
    def inject(name,old,new):
        path='fault/'+name
        assert files[path].count(old)==1,(name,old)
        files[path]=files[path].replace(old,new)
    where=b'    B* top2;' if widening else b'    unsigned* counts;'
    inject('core.cuh',where,where+b'\n    int test{};')
    inject('main.cu',b'    Blas blas(',b'    if(const char* env=std::getenv("Q3_FAULT"))p.x.test=std::atoi(env);\n    Blas blas(')
    inject('advice.cuh',b'f<=11,"negative control"',b'f<=16,"negative control"')
    inject('advice.cuh',b'inconsistent<<<1,32,0,s>>>(h,x,f);',b'if(f<=11)inconsistent<<<1,32,0,s>>>(h,x,f);')
    # The first fault preserves a signed digit sum exactly.
    inject('core.cuh',b'return int((counts[i&65535]',b'return (test==12?(i==0?2:i==65536?-1:0):0)+int((counts[i&65535]')
    inject('advice.cuh',b'PLANES*h.m+i,x.digit(i));',b'PLANES*h.m+i,x.digit(i)^(x.test==13&&i==1234));')
    inject('sumcheck.cuh',b'int bit=x.digit(i&(n-1));',b'int bit=x.digit(i&(n-1))^(x.test==14&&(i&(n-1))==n-1);')
    inject('linear.cuh',b'auto cl=p.eq(f.r.count,10)',b'if(p.x.test==15)f.r.tag=f.r.z;\n        auto cl=p.eq(f.r.count,10)')
    # Keep the weighted product invariant while falsifying the root vector.
    inject('sumcheck.cuh',b'inline E* count_layer(',b'G void alter_roots(E* roots){if(!gid()){roots[0]=times(roots[0],4);roots[1]=times(roots[1],HALF_WORD);}}\ninline E* count_layer(')
    inject('sumcheck.cuh',b'    auto point=p.draw(r);',b'    if(p.x.test==16)alter_roots<<<1,32,0,p.s>>>(p.fields+p.nf-(1<<r));\n    auto point=p.draw(r);')
if comparison:
    inject('advice.cuh',b'f<=16,"negative control"',b'f<=20,"negative control"')
    # Leave all reduction routines and the binding of the altered sites intact.
    inject('lookup.cuh',b'        sites[2*i]=key;\n        sites[2*i+1]=weight;',b'''        if(x.test==17&&i==0)key=key+ONE;
        if(x.test==18&&i==0)weight=weight+ONE;
        if(x.test==20&&i==n-1)key=key+ONE;
        sites[2*i]=key;
        sites[2*i+1]=weight;''')
    # This coefficient multiplies zero. The original total remains correct.
    inject('lookup.cuh',b'v[2*i]=d.hist[i];v[2*i+1]=b;',b'v[2*i]=d.hist[i];v[2*i+1]=(x.test==19&&i==CELLS-1)?b+ONE:b;')
if widening:
    inject('advice.cuh',b'f<=16,"negative control"',b'f<=23,"negative control"')
    # H=2 on shape129. Keep the keys sorted and preserve the total high mass.
    inject('advice.cuh',b'        out[j]=keys[i];\n    }',b'        out[j]=keys[i];\n    }\n    if(x.test==17)out[1]=1;')
    # Recount the changed occurrence, so the two table products still agree.
    inject('advice.cuh',b'if(h.marked()&&!gid())x.counts[65536]+=EMB*h.m-V*h.r;',b'''if(h.marked()&&!gid()){
        x.counts[65536]+=EMB*h.m-V*h.r;
        if(x.test==18||x.test==19){
            int i=x.test==18?0:h.r*K;
            int k=x.word[OUT*h.m+i]+(int(x.top2[i])<<16);
            x.counts[65536+k]--;x.counts[65536+(k^65536)]++;
            x.top2[i]^=1;
        }
        if(x.test==23){x.step[0]=256*GRID;x.normq[0]=1803*1803;}
    }''')
    inject('advice.cuh',b'x.test==13&&i==1234',b'(x.test==13&&i==1234)||(x.test==20&&i==((33<<16)+7))')
    inject('core.cuh',b'return int((counts[65536+',b'return (test==21?(j==65543?2:j==327687?-1:0):0)+int((counts[65536+')
    inject('inference.cuh',b'edit[i]=int8_t(d); x.word[OUT',b'if(x.test==22&&!i)d=d<0?(d==-1?-2:-1):(d==1?2:1);\n        edit[i]=int8_t(d); x.word[OUT')
if striding:
    inject('advice.cuh',b'f<=23,"negative control"',b'f<=30,"negative control"')
    inject('advice.cuh',b'    int digit[]={0,1,2,5',b'''    if(fault>=24&&fault<=26){
        int k=0;
        for(;k<ST*h.t;k++){
            int b=x.dirs[k].band;
            W* row=x.word+(BIN_WORD+10)*h.m+(k%h.t)*K+672+k/h.t;
            if(fault==24&&b>=0){row[h.m]^=1;break;}
            if(fault==25&&b>=0&&row[0]){row[0]--;row[h.m]++;break;}
            if(fault==26&&b<0){row[0]=1;break;}
        }
        return;
    }
    int digit[]={0,1,2,5''')
    inject('advice.cuh',b'if(f<=11)inconsistent',b'if(f<=11||(f>=24&&f<=26))inconsistent')
    inject('linear.cuh',b'inline void stride_product(',b'''G void alter_stride(E* field){if(!gid())*field=*field+ONE;}
inline void stride_product(''')
    inject('linear.cuh',b'        point=batch<2>(p,v,1,h.b+6).point;',b'''        if(p.x.test==27)alter_stride<<<1,32,0,p.s>>>(p.fields+p.nf-1);
        point=batch<2>(p,v,1,h.b+6).point;
        if(p.x.test==28)alter_stride<<<1,32,0,p.s>>>(p.fields+p.nf-1);''')
    inject('advice.cuh',b'u[k*(K/8)+j]=B(bits);',b'u[k*(K/8)+j]=B(bits^(x.test==29&&!k&&!j));')
    inject('linear.cuh',b'E g=state*a+tail*b;',b'E g=state*a+tail*b+(x.test==30?ONE:E{});')
if mixed:
    inject('advice.cuh',b'f<=30,"negative control"',b'f<=37,"negative control"')
    inject('sumcheck.cuh',b'inline Ranges ranges(',b'''G void alter_zero(W* word){if(!gid())word[0]=1;}
inline Ranges ranges(''')
    inject('sumcheck.cuh',b'    auto z=p.draw(4);',b'''    if(p.x.test==31)alter_zero<<<1,32,0,p.s>>>(p.x.word+960*h.m);
    auto z=p.draw(4);''')
    inject('lookup.cuh',b'        sites[2*i]=key;',b'''        if(!i&&x.test==32+int(piece.kind))key=key+ONE;
        sites[2*i]=key;''')
    inject('lookup.cuh',b'inline void fraction(',b'''G void alter_weight(E* w){if(!gid())w[0]=ONE;}
inline void fraction(''')
    inject('lookup.cuh',b'    fractions<<<blocks(n)',b'''    if(end<n&&p.x.test==35)alter_weight<<<1,32,0,p.s>>>(sites+2*end+1);
    fractions<<<blocks(n)''')
    inject('moments.cuh',b'        int d=bits(t.n/t.step);',b'''        if((p.x.test==36&&t.kind==Triangle)||(p.x.test==37&&t.kind==Diagonal))t.offset+=t.step;
        int d=bits(t.n/t.step);''')
if terminal:
    inject('advice.cuh',b'f<=37,"negative control"',b'f<=51,"negative control"')
    inject('sumcheck.cuh',b'inline void first(',b'''G void nudge(E* a){if(!gid())*a=*a+ONE;}
inline void first(''')
    def change(name,match,num,pointer,before=False):
        line=f'if(p.x.test=={num})nudge<<<1,32,0,p.s>>>({pointer});'.encode()
        inject(name,match,line+b'\n    '+match if before else match+b'\n    '+line)
    change('sumcheck.cuh',b'p.total<1>(p.emit(),part,grid);',38,'p.fields+p.nf-1')
    change('sumcheck.cuh',b'p.emit(2),part,grid,g);',39,'p.fields+p.nf-2')
    inject('sumcheck.cuh',b'p.emit(2),part,grid,g);',b'p.emit(2),part,grid,p.x.test==40?nullptr:g);')
    change('sumcheck.cuh',b'copy(p,p.emit(2),v,2);\n    p.draw();\n    auto next=p.grab(depth);',41,'v',True)
    inject('sumcheck.cuh',b'    if(!child)return r;',b'''    if(!child&&p.x.test==42)nudge<<<1,32,0,p.s>>>(p.fields+p.nf-1);
    if(!child)return r;''')
    inject('sumcheck.cuh',b'if(p.x.test==16)alter_roots',b'if(p.x.test==16||p.x.test==43)alter_roots')
    change('linear.cuh',b'copy(p,d,active+1,1);',44,'d')
    change('linear.cuh',b'(mask,term.point,8,256);',45,'mask+255')
    change('linear.cuh',b'active_terms<<<1,256,0,s>>>(active,table);',46,'active+511')
    change('linear.cuh',b'(q.tags,table,mask,d,lambda);',47,'q.tags+2*(GATES+1)+1')
    change('linear.cuh',b'terminal_tags<<<blocks(READS),256,0,s>>>(q,table,gamma);',48,'q.tags+2*VALUE')
    change('linear.cuh',b'if(p.x.test==48)nudge<<<1,32,0,p.s>>>(q.tags+2*VALUE);',49,'q.mix')
    change('linear.cuh',b'matrix_eval<<<M,256,0,s>>>(y,w,col);',50,'y+726')
    change('linear.cuh',b'(p.model,a,coords,w,q,table);',51,'table+2')
files['baseline.json']=json.dumps({r['case']:r['digest'] for r in csv.DictReader(refs.open())},
                                    sort_keys=True).encode()
edit('h100.py','        def author(name,archive):','        save(\'machine.json\',info)',r'''        from concurrent.futures import ThreadPoolExecutor
        def compile_arm(name):
            folder='app' if name=='control' else name
            exe='author-'+name
            assert run('compile-'+name,[nvcc,'-arch=sm_90','-std=c++17','-O3','--expt-relaxed-constexpr',
                       '-I.',folder+'/main.cu',lib,'-lcublas','-l:libcrypto.so.3','-o',exe])
            return name,digest(Path(exe))
        with ThreadPoolExecutor(max_workers=max(1,min(3,threads//3))) as pool:
            info['authors']=dict(pool.map(compile_arm,sorted(set(c['arm'] for c in cases))))
''')
edit('h100.py',"        exe='./grouped'",'        args=[exe',r'''        arm=case['arm']
        exe='./author-'+arm
        os.environ.pop('Q3_FAULT',None)
        if 'fault' in case:os.environ['Q3_FAULT']=str(case['fault'])
''')
edit('h100.py','            if req in fingerprints:', '        if not ok and not fingerprints:',r'''            key=arm+'-'+req if 'fault' not in case else label
            if arm=='control':
                assert sha==json.loads((root/'baseline.json').read_bytes())[req]
                f.unlink()
            if key in fingerprints:
                assert fingerprints[key]==sha
                f.unlink(missing_ok=True)
            else:fingerprints[key]=sha
''')
if counting:
    files['h100.py']=files['h100.py'].replace(b"set(c['arm'] for c in cases)",b"set(c['arm'] for c in cases)|{'fault'}").replace(b"exe='./author-'+arm",b"exe='./author-'+('fault' if 'fault' in case else arm)")
compile(files['h100.py'],'h100.py','exec')
def add(tar,name,data):
    item=tarfile.TarInfo(name)
    item.size=len(data)
    item.mode=0o600
    tar.addfile(item,io.BytesIO(data))
with tarfile.open(dest/'bundle.tar','w:xz',preset=0) as tar:
    checks=''
    for name,payload in sorted(files.items()):
        checks+=hashlib.sha256(payload).hexdigest()+'  '+name+'\n'
        add(tar,name,payload)
    add(tar,'inputs.sha256',checks.encode())
    (dest/'inputs.sha256').write_text(checks)
print(len(cases),sum(len(c['requests']) for c in cases),(dest/'bundle.tar').stat().st_size)
