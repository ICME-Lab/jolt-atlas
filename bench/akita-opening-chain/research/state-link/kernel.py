"""Produce the wider catalog, two residual projections and the embedding kernels."""
from pathlib import Path
import sys,subprocess
here=Path(__file__).resolve().parent
dest=Path(sys.argv[1])
subprocess.run([sys.executable,'-B',str(here.parent/'router-ranges/kernel.py'),str(dest)],check=True)
src=dest.read_text()
def edit(old,new,n=1):
    global src
    assert src.count(old)==n,(old,src.count(old))
    src=src.replace(old,new)
edit('tm=215','tm=237')
edit('tn=143','tn=158')
edit('U(s)*143*N','U(s)*158*N',2)
edit('fields=42','fields=44')
edit('controls=139,pubs=22','controls=149,pubs=26')
edit('points+=s*5120+i','points+=s*9216+i')
edit('tab[21*1024]=points[4096];','''tab[21*1024]=points[4096];
    for(int k=0;k<4;k++)tab[(22+k)*1024]=points[(5+k)*1024];''')
edit('||j>=17;', '||(j>=17&&j<22)||j==23||j==25;')
edit('    data[41*N]=norm;', '''    E left={},right={};
    for(int k=0;k<5;k++){
        I x=decodeT(src+(143+3*k)*N,7,N);
        I y=x+decodeT(src+(13+3*k)*N,7,N)+decodeT(src+(76+3*k)*N,44,N);
        left=left+scale(a[139+k],x);
        right=right+scale(a[144+k],y);
    }
    data[42*N]=left;data[43*N]=right;
    data[41*N]=norm;''')
edit('            sum=sum+low*read', '''            for(int k0=0;k0<2;k0++)
                sum=sum+sampleT(v,time,22+2*k0,i,t,k)*sampleT(v,time,23+2*k0,i,t,k)*pairT(x,42+k0,n,k);
            sum=sum+low*read''')
edit('h<150','h<165')
edit('h-150','h-165')
edit('s*155+h','s*170+h')
edit('lambda[150+','lambda[165+',2)
dest.write_text(src+'\n'+(here/'state.cu').read_text())
