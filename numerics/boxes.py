"""Global numerical screen of two-pilot lattice pairs, including unequal and zero pilots."""
import math,time,json
import numpy as np
from scipy.special import kve
from two import ROOT,MS,gl,penalty,exact,Q

def search(M):
    t0=time.monotonic()
    reference=json.loads((ROOT/f'two_{M}.json').read_text())
    best=reference['S']
    x=np.arange(2,M+1,dtype=float)
    d=1/x-1/M
    v=1-1/x
    a=np.empty(M+1)
    a[1]=math.sqrt(1-1/M)
    z=d[:-1]/(4*v[:-1])
    a[2:M]=d[:-1]*(kve(0,z)+kve(1,z))/np.sqrt(8*np.pi*v[:-1])
    a[M]=np.sqrt(2/np.pi*(1-1/M))
    assert np.max(np.diff(a[1:]))<=1e-14
    def info(i,j):
        return 2*M*(a[i]*a[j]-2/math.pi)-2
    zero=info(1,M)
    assert zero>best
    # For a box [l,L]x[r,R], take EA at L,R (more information)
    # but expected clipping losses at l,r (less information and lower floors).
    rules=[gl(36),gl(68)]
    stack=[(2,M//2,2,M-2)]
    counts=[0]*5
    candidates=[]
    discrepancy=0.
    while stack:
        l,L,r,R=stack.pop()
        L=min(L,R,M-r)
        R=min(R,M-l)
        r=max(l,r)
        if L<l or R<r:
            continue
        low=info(L,R)
        if low>best+1e-7:
            counts[0]+=1
            continue
        def clip(rule):
            return penalty(M,l,r,*rule)+penalty(M,r,l,*rule)
        b=low+clip(rules[0])
        if b>best+0.01:
            counts[1]+=1
            continue
        if b>=best-0.01 or (l==L and r==R):
            new=low+clip(rules[1])
            discrepancy=max(discrepancy,abs(new-b))
            b=new
        if b>best+5e-8:
            counts[2]+=1
            continue
        if l==L and r==R:
            counts[3]+=1
            candidates.append([b,int(l),int(r)])
        else:
            counts[4]+=1
            if L-l>=R-r:
                m=(l+L)//2
                stack.extend([(l,m,r,R),(m+1,L,r,R)])
            else:
                m=(r+R)//2
                stack.extend([(l,L,r,m),(l,L,m+1,R)])
    for c in candidates:
        c.append(exact(M,c[1],c[2],gl(88)))
    assert abs(min(c[-1] for c in candidates)-best)<1e-7
    result=dict(M=M,zero_lower=zero,counts=counts,two_order_change=discrepancy,
                survivors=candidates,seconds=time.monotonic()-t0)
    (ROOT/f'boxes_{M}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(M,counts,len(candidates),discrepancy,result['seconds'],flush=True)

if __name__=='__main__':
    for M in MS:
        search(M)
