"""Independently price selected three-batch commitments by tensor quadrature."""
import math,json,time
import numpy as np
from scipy.special import erf
from two import ROOT,MS,Q,gl
from bellman import solve

def measure(M,l,x,y,q,r,n,wrong=False):
    # Integrate over signed innovations; split at each zero; cluster points there.
    def rule(x,q):
        if l==q:
            return np.array([x]),np.array([1.])
        t,v=gl(n)
        s=math.sqrt(1/l-1/q)
        c=max(-9.,-x/s)
        z=np.r_[c+(-9-c)*t**2,c+(9-c)*t**2]
        w=np.r_[(9+c)*2*t*v,(9-c)*2*t*v]*np.exp(-z**2/2)/math.sqrt(2*math.pi)
        return x+s*z,w
    a,v=rule(x,q)
    b,w=rule(y,r)
    A=np.sqrt(a[:,None]**2+1/q-1/M)
    B=np.sqrt(b[None,:]**2+1/r-1/M)
    p=M*(A if wrong else B)/(A+B)
    p=np.clip(p,q,M-r)
    loss=np.sum((A**2/(M-p)+B**2/p)*v[:,None]*w[None,:])
    s=math.sqrt(1/l-1/M)
    def fold(t):
        return t*erf(t/(math.sqrt(2)*s))+s*math.sqrt(2/math.pi)*math.exp(-.5*(t/s)**2)
    return M*M*loss-M*(x*x+y*y+2*s*s+2*fold(x)*fold(y))-Q

def check(M):
    start=time.monotonic()
    l=json.loads((ROOT/f'pilot_{M}.json').read_text())['l']
    rows=[]
    for x,y in [(0.,1.25),(1/math.sqrt(l),.65),(.4,1.4),(.17,.08)]:
        q,r,plan=solve(M,x,y,l,l,*gl(48))
        val=measure(M,l,x,y,q,r,256)
        wrong=measure(M,l,x,y,q,r,256,True)
        assert abs(val-plan)<.015*(1+abs(val))
        assert wrong>val+.1
        rows.append(dict(x=x,y=y,q=q,r=r,plan=plan,tensor=val,swap=wrong))
    print(M,max(abs(a['plan']-a['tensor'])/(1+abs(a['tensor'])) for a in rows),
          min(a['swap']-a['tensor'] for a in rows))
    (ROOT/f'checkplan_{M}.json').write_text(json.dumps(dict(rows=rows,seconds=time.monotonic()-start),indent=2)+'\n')

if __name__=='__main__':
    for M in MS:
        check(M)
