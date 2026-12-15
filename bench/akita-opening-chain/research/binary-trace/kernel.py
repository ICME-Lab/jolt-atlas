"""Extend the unchanged signed trace kernels with four bit planes and the product descent."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
p=here.parent/'live-trace/trace.cu'
code=p.read_text()
def change(old,new,n=1):
    global code
    assert code.count(old)==n,(old,code.count(old))
    code=code.replace(old,new)
change('tm=194','tm=200')
change('tn=129','tn=133')
change('fields=37','fields=41')
change('controls=98,pubs=14','controls=111,pubs=21')
change('out[s*136+h]','out[s*140+h]')
change('    data[0]=h;', '''    for(int j=0;j<4;j++)data[(37+j)*N]=wordT(src[(129+j)*N]);
    data[0]=h;''')
change('const E *end,int routed,E *tab','const E *end,int routed,const E *points,E *tab')
change('    tab[13*1024]=routed?w:E{};', '''    tab[13*1024]=routed?w:E{};
    points+=s*4096+i;
    tab[14*1024]=points[0];
    tab[15*1024]=scale(points[0],i);
    tab[16*1024]=points[2048];
    tab[17*1024]=points[1024];
    tab[18*1024]=scale(points[1024],i&127);
    tab[19*1024]=points[3072];
    tab[20*1024]=wordT(1<<(i>>7));''')
change('GPU void pubT','DEV bool timeC(int j){return (j>=3&&j<14)||j>=17;}\nGPU void pubT')
change('for(int j=0;j<13;j++){','for(int j=0;j<pubs;j++){\n        if(j==13)continue;')
change('(j>=3)==bool(time)','timeC(j)==bool(time)',2)
change('j>=3?t:i','timeC(j)?t:i')
change('            sum=sum+(h*sampleT', '''            E fx=sampleT(v,time,14,i,t,k),fy=sampleT(v,time,17,i,t,k);
            E low=(a[98]*fx-sampleT(v,time,15,i,t,k))*fy-scale(fx*sampleT(v,time,18,i,t,k),1024);
            E bit=sampleT(v,time,16,i,t,k)*sampleT(v,time,19,i,t,k);
            E mass=sampleT(v,time,20,i,t,k);
            E read={},totalC={},test={};
            for(int z0=0;z0<4;z0++){
                E b=pairT(x,37+z0,n,k);
                read=read+a[99+z0]*b;
                totalC=totalC+a[103+z0]*b;
                test=test+a[107+z0]*b*(b-tOne);
            }
            sum=sum+low*read+mass*totalC+bit*test;
            sum=sum+(h*sampleT''')
Path(sys.argv[1]).write_text(code+'\n'+(here/'counts.cu').read_text())
