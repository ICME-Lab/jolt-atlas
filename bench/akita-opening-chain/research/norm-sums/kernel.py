"""I0263. A third typed domain and two row constraints with one signed trace."""
import re,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
dest=Path(sys.argv[1])
subprocess.run([sys.executable,'-B',str(here.parent/'clamp-starts/kernel.py'),str(dest)],check=True)
src=dest.read_text()
def edit(a,b,n=1):
    global src
    assert src.count(a)==n,(a,src.count(a))
    src=src.replace(a,b)
for i,j in [(291,342),(194,228),(201,235),(206,240)]:
    src,n=re.subn(r'\b'+str(i)+r'\b',str(j),src)
    assert n
edit('data+=s*fields*n;','data+=U(s)*fields*n;')
edit('fields=81','fields=109')
edit('controls=270,pubs=32','controls=372,pubs=43')
edit('    if(k>=14)keys[48*N]=-1;', '''    if(k==14)keys[48*N]=startK(w[100*N]);
    if(k==15)keys[48*N]=-1;''')
edit('        else x=decodeT(src+hfirst(c)*N,c,N);','''        else if(c<12)x=readN(src+(13+3*(c-7))*N,N)-readN(src+(143+3*(c-7))*N,N);
        else x=decodeT(src+hfirst(c)*N,c,N);''')
edit('I x=decodeT(src+(143+3*k)*N,7,N);','I x=readN(src+(143+3*k)*N,N);')
edit('I y=x+decodeT(src+(13+3*k)*N,7,N)+','I y=readN(src+(13+3*k)*N,N)+')
edit('inputW(w+i,k)+(right?changeW(w+i,k):0)',
     '(right?readN(w+i+(13+3*k)*N,N)+decodeT(w+i+(76+3*k)*N,44,N):readN(w+i+(143+3*k)*N,N))')
edit('    data[80*N]=typed;', '''    data[80*N]=typed+scale(a[270],src[100*N]);
    E result={},r0={},r1={},den={};
    for(int k=0;k<10;k++){
        const E *co=a+271+7*k;
        const short *v=src+atN(k)*N,*q=src+(194+3*k)*N;
        result=result+scale(co[0],v[0])+scale(co[1],v[N])+scale(co[2],v[2*N])+
            scale(co[3],q[0])+scale(co[4],src[clipN(k)*N])+scale(co[5],q[N])+scale(co[6],q[2*N]);
        data[(81+2*k)*N]=wordT(v[0]);
        data[(82+2*k)*N]=wordT(highN(v,N));
        if(k<5)r0=r0+scale(a[362+k],readN(v,N));
        else r1=r1+scale(a[362+k],readN(v,N));
        den=den+scale(a[362+k],I(q[0])*4294967296LL+q[N]+I(q[2*N])*65536+32768);
    }
    data[101*N]=r0;data[102*N]=r1;data[103*N]=den;
    for(int k=0;k<4;k++){
        result=result+scale(a[341+k],src[(96+k)*N]);
        data[(104+k)*N]=wordT(src[(224+k)*N]);
    }
    data[108*N]=result;''')
edit('points+=s*15360+i','points+=s*26624+i')
edit('k<10;k++)tab[(22+k)','k<21;k++)tab[(22+k)')
edit('(j>=22&&(j&1))','(j>=22&&j<38&&(j&1))||j==38||j>=40')
edit('GPU void mixT(const E *publicG,','GPU void mixT(const E *publicG,const E *publicN,')
edit('            sum=sum+keys*pairT(x,80,n,k)+factorG*readG+mass*massG+binary*testG;', '''            sum=sum+keys*pairT(x,80,n,k)+factorG*readG+mass*massG+binary*testG;
            E typedN=sampleT(v,time,32,i,t,k)*sampleT(v,time,33,i,t,k);
            E countsN=sampleT(v,time,34,i,t,k)*sampleT(v,time,35,i,t,k);
            E bitsN=sampleT(v,time,36,i,t,k)*sampleT(v,time,37,i,t,k);
            E factorN=countsN*(a[345]-lineT(publicN[2*j],publicN[2*j+1],k));
            E readN0={},massN={},testN0={},energy={};
            for(int g0=0;g0<4;g0++){
                E d=pairT(x,104+g0,n,k);
                readN0=readN0+a[346+g0]*d;
                massN=massN+a[350+g0]*d;
                testN0=testN0+a[354+g0]*d*(d-tOne);
            }
            sum=sum+typedN*pairT(x,108,n,k)+factorN*readN0+mass*massN+bitsN*testN0;
            for(int d0=0;d0<2;d0++){
                E y2={},res={};
                for(int c=0;c<5;c++){
                    int slot=81+10*d0+2*c;
                    E lo=pairT(x,slot,n,k),hi=pairT(x,slot+1,n,k);
                    y2=y2+hi*hi;
                    res=res+lo*(lo+scale(hi,32768));
                }
                energy=energy+a[358+2*d0]*y2+a[359+2*d0]*res;
            }
            E quotient=sampleT(v,time,41,i,t,k)*pairT(x,101,n,k)+
                sampleT(v,time,42,i,t,k)*pairT(x,102,n,k)-pairT(x,103,n,k);
            sum=sum+sampleT(v,time,38,i,t,k)*energy+
                sampleT(v,time,39,i,t,k)*sampleT(v,time,40,i,t,k)*quotient;''')
edit('// Prime limbs use', '#endif\n'+(here/'norm.cu').read_text()+'\n#ifdef __CUDA__\n// Prime limbs use')
dest.write_text(src)
