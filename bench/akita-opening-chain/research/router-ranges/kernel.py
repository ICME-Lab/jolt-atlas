"""Specialize the verified 215-polynomial worker, preserving its physical order."""
from pathlib import Path
import subprocess,sys
here=Path(__file__).resolve().parent
dest=Path(sys.argv[1])
subprocess.run([sys.executable,'-B',str(here.parent/'last-decision/kernel.py'),str(dest)],check=True)
code=dest.read_text()
def edit(a,b):
    global code
    assert code.count(a)==1,a
    code=code.replace(a,b)
def include(n):
    edit('#include "../'+n+'"',(here.parent/n).read_text())
include('early-inputs/early.cu')
include('reunite/reunite.cu')
# keyU relies on N, defined in the low subtree, independent of trace declarations.
extra=(here/'router.cu').read_text()
key,tail=extra.split('DEV E formulaU')
edit('GPU void makeKeys(', key+'GPU void makeKeys(')
edit('const I *si,int *keys){','const I *si,int *keys,const short *w,const int *labels){')
edit('keys[U(s)*leaves+x]=i<q.h?', '''keys[U(s)*leaves+x]=q.c<=-2?keyU(-2-q.c,i,t,w+U(s)*143*N,labels+3072*s):i<q.h?''')
edit('const E *inv,const E *w,\n                  const E *partial',
     'const E *inv,const E *w, const short *words,const int *labels,\n                  const E *partial')
edit('E v=corrected(w[2112],inv[r],y,q.k,q.e,k<q.h);',
     '''E v=q.c<=-2?(w[2112]-E{U(keyU(-2-q.c,k,t,words+U(s)*143*N,labels+3072*s)),0})*inv[r]:
                corrected(w[2112],inv[r],y,q.k,q.e,k<q.h);''')
edit('fields=41','fields=42')
edit('controls=111,pubs=21','controls=139,pubs=22')
edit('    data[0]=h;', '''    E norm={};
    if(routed)for(int c=0;c<5;c++){
        h=h+scale(a[119+c],src[(124+c)*N]);
        norm=norm+scale(a[124+c],src[(101+c)*N]);
    }
    data[41*N]=norm;
    data[0]=h;''')
edit('points+=s*4096+i','points+=s*5120+i')
edit('tab[20*1024]=wordT(1<<(i>>7));',
     'tab[20*1024]=wordT(1<<(i>>7));tab[21*1024]=points[4096];')
edit('            E direct=pairT(x,2,n,k),',
     '''            if(routed)h=h+sampleT(v,time,0,i,t,k)*sampleT(v,time,21,i,t,k)*pairT(x,41,n,k);
            E direct=pairT(x,2,n,k),''')
edit('    else if(!i)x=v[122*1024+128+h-tn];','''    else if(h<150){if(!i)x=v[122*1024+128+h-tn];}
    else if(i<128){
        int b=h-150;
        x=v[(122+int(b==1))*1024+(b<2?0:b*128)+i]*f[1024+i];
    }''')
edit('out[s*150+h]', 'out[s*155+h]')
edit('    if(at==122&&i>=128', '''    if((at==122||at==123)&&i<128)w=w+lambda[150+at-122]*f[1024+i];
    if(at==122&&i>=256&&i<640)w=w+lambda[150+(i>>7)]*f[1024+(i&127)];
    if(at==122&&i>=128''')
dest.write_text(code+'\nDEV E formulaU'+tail)
