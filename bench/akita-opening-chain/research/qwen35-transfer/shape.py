"""I0608 and I0609. Only pinned text shapes and reference implementation hashes."""
from pathlib import Path
import csv,hashlib,json,sys,urllib.request
cache=Path(sys.argv[1])
cache.mkdir(parents=True,exist_ok=True)
out=Path(__file__).resolve().parents[2]/'results/qwen35-transfer'
out.mkdir(parents=True,exist_ok=True)
models={'Qwen3-0.6B':'c1899de289a04d12100db370d81485cdf75e47ca',
        'Qwen3-4B-Instruct-2507':'cdbee75f17c01a7cc42f958dc650907174af0554',
        'Qwen3.5-0.8B':'2fc06364715b967f1860aea9cf38778875588b17',
        'Qwen4-35B-A3B':'c93e56b88723044caa5fb44d752795e41f7a0cc8'}
refs={'qwen3':'bdc94eee07d5198917c6f1a6fbe7d9dfa49c272b',
      'qwen3_5':'6829bfa6a398c5c0cfab26a4f652586c2a2641c2',
      'qwen4_moe':'6829bfa6a398c5c0cfab26a4f652586c2a2641c2'}
sources=[]
def pinned(name,url):
    f=cache/name
    if not f.exists():
        with urllib.request.urlopen(url,timeout=20) as response:
            f.write_bytes(response.read(2**20))
    b=f.read_bytes()
    assert len(b)<2**20
    sources.append(dict(name=name,sha256=hashlib.sha256(b).hexdigest(),url=url))
    return b
def save(stem,rows):
    with (out/(stem+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
for name,rev in refs.items():
    pinned(name+'.py',f'https://raw.githubusercontent.com/huggingface/transformers/{rev}/src/transformers/models/{name}/modeling_{name}.py')
shapes=[]
tiles=[]
for name,rev in models.items():
    raw=json.loads(pinned(name+'.json',f'https://huggingface.co/Qwen/{name}/raw/{rev}/config.json'))
    t=raw.get('text_config',raw)
    n=t['hidden_size']
    l=t['num_hidden_layers']
    v=t['vocab_size']
    a=t['num_attention_heads']
    b=t['num_key_value_heads']
    d=t['head_dim']
    h=t.get('intermediate_size',0)
    r=t.get('layer_types',[]).count('linear_attention')
    if r:assert t['layer_types']==(['linear_attention']*3+['full_attention'])*(l//4)
    k=t.get('linear_num_key_heads',0)
    y=t.get('linear_num_value_heads',0)
    if r:assert t['linear_key_head_dim']==t['linear_value_head_dim']==128 and y%k==0
    shapes.append(dict(model=name,H=n,MLP=h or '',layers=l,full=l-r,queries=a,keys=b,head=d,
        delta=r,delta_keys=k,delta_values=y,states=r*y,state_scalars=r*y*128**2,
        vocab=v,tied=int(raw.get('tie_word_embeddings',t.get('tie_word_embeddings',False))),
        eps=t['rms_norm_eps'],Q10_escape=(n*1024**2-1)//(32768*32767)))
    if not h:continue
    for side in (512,1024):
        def units(x):return (x+side-1)//side
        H,M=units(n),units(h)
        full=H*((2+int(bool(r)))*units(a*d)+2*units(b*d))*(l-r)
        delta=H*(2*units(k*128)+3*units(y*128))*r
        lex=H*units(v)
        one=full+delta+lex+3*H*M*l
        both=one+2*H*M*l
        root=2**30//side**2
        if side==512 and n==2560:assert (one,both)==(15345,22185)
        if side==1024 and n==1024 and not r:assert both==737
        def fit(count):return min(M*l,max(0,(root*count-one)//(2*H))) if count*root>=one else ''
        tiles.append(dict(model=name,side=side,full=full,delta=delta,tied=lex,one=one,both=both,
            one_slots=one*side**2,both_slots=both*side**2,per_root=root,panels=M*l,cost=2*H,
            four=fit(4),five=fit(5)))
save('sources',sources)
save('shape',shapes)
save('tiles',tiles)
rows=[]
for n,d,a,front in ((1024,2**22,2**22-63,[137436856320]),
                       (2048,2**22,2**22-63,[137436856320]*2),
                       (2560,65537,65536,[65537*v for v in [32768,32768,18998]])):
    E=n*4295*2**36
    A=n*1024**2
    h=[(z+d//2)//d for z in front]
    def score(u):return 2*u*sum(z*i for z,i in zip(front,h))-u*u*(sum(i*i for i in h)+A)+E
    cap=(A-1)//(32768*32767)
    assert score(a)>0>=score(d) and sum(i>=32768 or i< -32768 for i in h)==cap
    rows.append(dict(width=n,k=1024,E=E,A=A,d=d,a=a,prefix=' '.join(map(str,front)),
        code=' '.join(map(str,h)),upper=score(d),lower=score(a),escapes=cap))
save('sharp',rows)
