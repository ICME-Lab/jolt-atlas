"""I0264. Generate the four-domain trace and mirrored causal scans."""
import re,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
dest=Path(sys.argv[1])
subprocess.run([sys.executable,'-B',str(here.parent/'norm-sums/kernel.py'),str(dest)],check=True)
src=dest.read_text()
def edit(a,b,n=1):
    global src
    assert src.count(a)==n,(a,src.count(a))
    src=src.replace(a,b)
for i,j in [(342,423),(228,282),(235,289),(240,294)]:
    src,n=re.subn(r'\b'+str(i)+r'\b',str(j),src)
    assert n
edit('tb=4,tp=4096','tb=2,tp=8192')
edit('fields=109','fields=120')
edit('controls=372,pubs=43','controls=465,pubs=60')
edit('32 tiles of 128 positions instead of 256','32 tiles of 256 positions')
i=src.index('GPU void tilesT(')
j=src.index('GPU void imageT(')
a=src[i:j].replace('/128)*4','/128)*2').replace('b<4','b<2').replace('[4]','[2]').replace('j<128','j<256').replace('128*tile','256*tile')
src=src[:i]+a+src[j:]
edit('((j>>7)*4096)','((j>>7)*8192)')
edit('b<4;b++)for(int i=0;i<8;i++)z=z+v','b<8;b++)for(int i=0;i<8;i++)z=z+v')
edit('    data[108*N]=result;', '''    data[108*N]=result;
    for(int k=0;k<4;k++)data[(109+k)*N]=wordT(src[(278+k)*N]);
    E keysA={},qA={},oA={},eA={};
    for(int k=0;k<50;k++)keysA=keysA+scale(a[372+k],src[(228+k)*N]);
    for(int k=0;k<5;k++){
        qA=qA+scale(a[435+k],src[(179+k)*N]);
        oA=oA+scale(a[440+k],src[(96+k)*N]);
    }
    for(int k=0;k<20;k++)eA=eA+scale(a[445+k],src[(248+k)*N]);
    data[113*N]=keysA;data[114*N]=qA;data[115*N]=oA;
    data[116*N]=wordT(src[184*N]);data[117*N]=wordT(src[185*N]);
    data[118*N]=wordT(src[193*N]);data[119*N]=eA;''')
edit('points+=s*26624+i','points+=s*44032+i')
edit('k<21;k++)tab[(22+k)','k<38;k++)tab[(22+k)')
edit('||j>=40;', '||(j>=40&&j<=42)||j==44||j==46||j==48||(j>=49&&j<=51);')
edit('GPU void mixT(const E *publicG,','GPU void mixT(const E *publicA,const E *publicG,')
edit('sampleT(v,time,40,i,t,k)*quotient;', '''sampleT(v,time,40,i,t,k)*quotient;
            E typedA=sampleT(v,time,43,i,t,k)*sampleT(v,time,44,i,t,k);
            E countsA=sampleT(v,time,45,i,t,k)*sampleT(v,time,46,i,t,k);
            E bitsA=sampleT(v,time,47,i,t,k)*sampleT(v,time,48,i,t,k);
            E factorA=countsA*(a[422]-lineT(publicA[2*j],publicA[2*j+1],k));
            E readA={},massA={},testA0={},ordinaryA={},selectedA0={};
            for(int b0=0;b0<4;b0++){
                E d=pairT(x,109+b0,n,k);
                readA=readA+a[423+b0]*d;
                massA=massA+a[427+b0]*d;
                testA0=testA0+a[431+b0]*d*(d-tOne);
                ordinaryA=ordinaryA+sampleT(v,time,52+b0,i,t,k)*pairT(x,114+b0,n,k);
                if(b0<3)selectedA0=selectedA0+sampleT(v,time,56+b0,i,t,k)*pairT(x,116+b0,n,k);
            }
            sum=sum+typedA*pairT(x,113,n,k)+factorA*readA+mass*massA+bitsA*testA0+
                sampleT(v,time,49,i,t,k)*ordinaryA+sampleT(v,time,50,i,t,k)*selectedA0+
                sampleT(v,time,51,i,t,k)*sampleT(v,time,59,i,t,k)*pairT(x,119,n,k);''')
src+='\n'+(here/'attention.cu').read_text()+'\n'+(here.parent/'low-bit-operators/profiles.cu').read_text()+'\n'
dest.write_text(src)
