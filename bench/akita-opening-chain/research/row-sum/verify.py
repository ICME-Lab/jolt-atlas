"""Audit a seven-row prefix and check isolated clients with the original CPU verifier."""
import sys,types
from package import baseline,protocol,swap

# Load only tracked local source. No worker or result directory is on sys.path.
j=types.ModuleType('joint')
j.__file__=str(baseline/'joint.py')
sys.modules['joint']=j
exec(compile(protocol((baseline/'joint.py').read_text()),'row-protocol','exec'),vars(j))

prefix="""
    previous=pub.parents[1]/'shift-opening/h100'
    a,b=manifest(previous),manifest(pub)
    assert set(b)-set(a)=={'projections.py'}
    assert {k for k in a if a[k]!=b[k]}=={'h100.py','dense.py','sweep.py','joint.py','model.ptx'}
    old=load(previous,'prefix')
    new=get('prefix')
    assert old['inputs']==new['inputs'] and old['rounds'][:7]==new['rounds']
    assert 'inference' not in get('traffic')
    assert get('shift-trace')['direct']==82
    print('matched 72 starting fields and all first seven rounds with the two-pass run')
"""
terminal="""
    assert len(point)==7 and tr['rows']==864
    assert tr['retained_B']==9059696640 and tr['projected_B']==20937965568
    assert j.multiplier0(origin,point)==tuple(tr['alpha'])
    w=j.multiplier1(origin,tuple(point))
    assert j.H(j.r.little(w)).hex()==tr['weight_hash']
    assert len(w)==1024
    # A rank-one bitwise time vector must pass this adjacent minor.
    assert j.mul(w[0],w[3])!=j.mul(w[1],w[2])
    print('checked 1024 public coefficients and found a nonseparable time vector')
"""
v=(baseline/'verify.py').read_text()
v=v[:v.index('    a,b=manifest(')]+prefix+v[v.index("    assert b['reuse.json']"):]
v=v[:v.index('    assert [j.multiplier0')]+terminal+v[v.index("    print('matched',tr['sites']"):]
v=swap(v,("[('shift-','shift'),('','inference')]","[('shift-','shift')]"))
v=swap(v,('route digest in both passes','route digest in one inference'))
exec(compile(v,'row-client','exec'))
