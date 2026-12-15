"""Conditional local prices for the I0207 fallback calls, at the p1001 shape."""

def classify(p,s,j,n):
    # Return (reason, primary, additional). Keys use actual messages in order.
    if p=='reduction':
        if s==4:
            if j==0: return 'channel selector',10,0
            if j==1: return 'input tags',1,0
            # Also reserve one for a later fixed multilinear row projection.
            return 'embedding round',2,1
        if s==0 and j in (2,3):
            return 'shared time reserve' if j==2 else 'digit point reserve',32,0
        if s==0 and j==4: return 'model tags',1,0
        if s==1: return 'model round' if j<24 else 'gate round',9,0
        if s==3 and j in (1,5): return 'weight transfer' if j==1 else 'lane transfer',1,0
    if p=='qa-products':
        if s==8380: return 'energy split',1,0
        if s==12520: return 'bin transfer',1,0
        if s==12521: return 'bin round',2,0
        if s==9201: return 'scatter round',3,0
        if s==9200 and j==2: return 'address selector',19,0
        if s==9200 and j==3: return 'address identities',1,0
        if s==9202: return 'address round',12,0
        if s==9200 and j==5: return 'address reads',1,0
        if s==8100: return 'attention source' if j==0 else 'attention outputs',1,0
        if s==9000: return 'attention round',2+int(j>=7),0
        if s==9002: return 'plane round',2,0
    if p=='products':
        if s==3030: return 'counter tags',17,0
        if s==3000:
            if j==0: return 'state stamp',1,0
            if j==58: return 'row mix',1,0
            return 'stage mix',1,0
        if s==3020 and n==1024: return 'time tags',1,0
        if s==3020 and n==6: return 'address parity',2,0
        if s==3001: return 'residual round',3,0
        if s==12101: return 'slot tags',1,0
        if s==12102: return 'slot round',2,0
    raise ValueError((p,s,j,n))
