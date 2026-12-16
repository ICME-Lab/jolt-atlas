"""Design-only unconditional test for the secondary input cap study."""
from math import isqrt
from itertools import product
from pathlib import Path
import csv,sys

def binomial(n,p):
    v=[(200-p)**n]
    for j in range(n):
        a,r=divmod(v[-1]*(n-j)*p,(j+1)*(200-p))
        assert not r
        v.append(a)
    assert sum(v)==200**n
    return v

def cut(n,e,c,k):
    # Smallest X with 100(2X-k)+e*n >= c*sqrt(max(ceil(n/10),k)).
    a=isqrt(c*c*max((n+9)//10,k)-1)+1
    return (100*k-e*n+a+199)//200

def mass(n,e,c,j):
    # j draws always disagree. The other n-j permit only ties and losses.
    win=binomial(j,100-e)
    for x in range(j-1,-1,-1):win[x]+=win[x+1]
    loss=binomial(n-j,2*e)
    z=0
    for y,b in enumerate(loss):
        x=cut(n,e,c,j+y)
        if x>j:break
        z+=b*win[max(x,0)]
    return z

def small():
    # Compare to direct enumeration of all coin sequences.
    for n in range(1,9):
        for e in (1,3,5):
            for c in (110,260,290):
                for j in range(n+1):
                    z=0
                    for bits in product((0,1),repeat=n):
                        w=sum(bits[:j])
                        y=sum(bits[j:])
                        k=j+y
                        a=100*(2*w-k)+e*n
                        if a>0 and a*a>=c*c*max((n+9)//10,k):
                            z+=(100-e)**w*(100+e)**(j-w)*(2*e)**y*(200-2*e)**(n-j-y)
                    assert mass(n,e,c,j)==z

def save(dest,name,rows):
    with (dest/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def design(dest):
    n=1063
    D=200**n
    def ceil15(x):return (x*10**15+D-1)//D
    table=[]
    cert=[]
    for e in (1,3,5):
        c=260
        # Raise the common threshold only in response to an exact counterexample.
        masses={}
        for j in reversed(range(n+1)):
            m=mass(n,e,c,j)
            while 360*m>D:
                fail=j
                witness=m
                c+=1
                masses.clear()
                m=mass(n,e,c,j)
            masses[j]=m
        for j in range(n+1):
            if j not in masses:masses[j]=mass(n,e,c,j)
            assert 360*masses[j]<=D
            table.append(dict(n=n,margin_pp=e,c=c,K=j,upper_1e15=ceil15(masses[j])))
        worst=max(masses,key=masses.get)
        assert mass(n,e,c-1,fail)==witness and 360*witness>D
        row=dict(n=n,margin_pp=e,c=c,K=worst,upper_1e15=ceil15(masses[worst]),
                 previous_c=c-1,previous_K=fail,previous_lower_1e15=(witness*10**15)//D)
        print(row,flush=True)
        cert.append(row)
    save(dest,'coefficients',table)
    save(dest,'critical',cert)

if __name__=='__main__':
    small()
    design(Path(sys.argv[1]))
