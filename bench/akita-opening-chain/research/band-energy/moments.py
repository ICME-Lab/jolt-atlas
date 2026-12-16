"""Change the clock table only, keeping I0431's paired moments fixed."""
import csv
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

root = Path(__file__).resolve().parents[2]
data = root / 'results'
out = data / 'band-energy'
old = (root / 'research/feedback-gram/gram.cpp').read_text().split('int main()')[0]
cpp = old + r"""
int main() {
    verify();
    static Stamp tab[4][13][65536];
    for(int w=5;w<=12;++w) {
        int h=1<<(17-w), q=1<<w;
        int upper=h*(2*q-1)/(q+1), lower=(2*h*(q+1)+2*q-2)/(2*q-1);
        for(int m=0;m<4;++m) {
            int l=m==3?lower:h;
            int r=m==2?upper:2*h-(m==1);
            for(int j=0;j<65536;++j) {
                double x=l*exp2((j+.5)/65536);
                bool up=m!=0 && 2*x>=r+2*l;
                tab[m][w][j]={int(up),up?l:min(r,int(x+.5))};
                int y=tab[m][w][j].s;
                assert(h<=y&&y<=2*h);
                if(m>=2)assert(r*(q+1)<=l*(2*q-1));
            }
        }
    }
    unsigned long long inc;
    int W,N;
    double rate;
    while(scanf("%d %llu %lf %d",&W,&inc,&rate,&N)==4) {
        double d=exp2(-rate);
        for(int m=0;m<4;++m) {
            Stamp p=tab[m][W][0];
            array<Gram,3> a{};
            int changed=0, shifted=0;
            for(int i=1;i<=N;++i) {
                U t=inc*i;
                auto f=tab[m][W][(t>>16)&65535];
                Stamp q={int(t>>32)+f.n,f.s};
                assert(p.n<=q.n && clock_ratio(p,q)<=1.);
                changed+=(q.s<<f.n)!=tab[0][W][(t>>16)&65535].s;
                shifted+=f.n;
                a[0].step(p,q,W,d,1);
                a[1].step(p,q,W,d,16);
                a[2].step(p,q,W,d,128);
                p=q;
            }
            printf("%d %d %d %d",p.n,p.s,changed,shifted);
            for(const auto &z:a)printf(" %.17g %.17g %.17g",z.g.ee,z.g.ey,z.g.yy);
            printf("\n");
        }
    }
}
"""


def load(name):
    with (data / (name+'/heads.csv')).open() as f:
        return [r for r in csv.DictReader(f) if r['N']=='4096']


def save(name, rows):
    with (out / (name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


jobs=load('retention-energy')
base=load('feedback-gram')
assert len(base)==3*len(jobs)==1728*8*3
spec=''.join(' '.join(r[k] for k in ['W','inc','true','N'])+'\n' for r in jobs)
with TemporaryDirectory() as tmp:
    path=Path(tmp)/'clock'
    subprocess.run(['clang++','-O3','-std=c++17','-Wall','-Wextra','-Werror','-x','c++','-','-o',str(path)],
                   check=True,text=True,input=cpp)
    lines=subprocess.run([str(path)],input=spec,text=True,capture_output=True,check=True).stdout.splitlines()
assert len(lines)==len(jobs)*4
modes=['original','canonical','lower_max','higher_min']
summary=[]
for model in sorted(set(r['model'] for r in jobs)):
    for w in range(5,13):
        h=1<<(17-w)
        q=1<<w
        idx=[i for i,r in enumerate(jobs) if r['model']==model and int(r['W'])==w]
        for m,mode in enumerate(modes):
            l=h if m<3 else (2*h*(q+1)+2*q-2)//(2*q-1)
            r=[2*h,2*h-1,h*(2*q-1)//(q+1),2*h][m]
            rows=[lines[4*i+m].split() for i in idx]
            if m==0:
                assert all(u[:2]==[jobs[i]['end'],jobs[i]['s']] for i,u in zip(idx,rows))
            if m<=1:
                assert all(int(u[2])==0 for u in rows)
            for j,k in enumerate([1,16,128]):
                ref=[base[3*i+j] for i in idx]
                assert all(a['model']==model and int(a['W'])==w and int(a['K'])==k for a in ref)
                oldval=np.array([[float(a[c]) for c in ['error2','cross','ref2']] for a in ref])
                val=np.array([list(map(float,u[4+3*j:7+3*j])) for u in rows])
                if m==0:assert np.array_equal(val,oldval)
                ee,ey,yy=val.T
                assert np.all(np.isfinite(val)) and np.array_equal(yy,oldval[:,2])
                assert (ee>=0).all() and (ey**2<=ee*yy+1e-12).all()
                e=np.sqrt(ee/yy)
                f=np.sqrt(oldval[:,0]/yy)
                summary.append(dict(model=model,W=w,K=k,mode=mode,lo=l,hi=r,
                    safe=int(r*(q+1)<=l*(2*q-1)),heads=len(e),
                    renormalized=sum(int(u[3]) for u in rows),mean=e.mean(),
                    pooled=math.sqrt(ee.sum()/yy.sum()),q95=np.percentile(e,95),peak=e.max(),
                    better=int((e<f).sum()),equal=int((e==f).sum()),worse=int((e>f).sum()),
                    worst_increase=(e-f).max(),mean_change=(e-f).mean()))
save('moments',summary)
