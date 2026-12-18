"""Two batches. Search both pilot coordinates; separately integrate the exact integer envelope."""
import math as m
import time, json, sys
from pathlib import Path
import numpy as np
from scipy.special import kve, roots_legendre
from scipy.optimize import minimize
from numba import njit

ROOT = Path(__file__).resolve().parent/'raw'
ROOT.mkdir(exist_ok=True)
MS = (100,1000,10000,100000,1000000)
Q = 2+4/m.pi
C2 = 2*4**(1/3)/m.pi

def gl(n):
    t,w=roots_legendre(n)
    return (1+t)/2,w/2

def EA(M,l):
    v=1-1/l
    d=1/l-1/M
    if not v:
        return m.sqrt(d)
    z=d/(4*v)
    return d*(kve(0,z)+kve(1,z))/m.sqrt(8*m.pi*v)

@njit
def penalty(M,l,r,u,w):
    """M² times (5.1), outer integral over a half normal, inner over its clipping cone."""
    v,s=1-1/l,1-1/r
    d,e=1/l-1/M,1/r-1/M
    t=l/(M-l)
    x0=m.sqrt(max(0.,(e/t**2-d)/v))
    if x0>=10:
        return 0.
    ans=0.
    for i in range(len(u)):
        x=x0+(10-x0)*u[i]**2
        b=t*m.sqrt(d+v*x*x)
        y1=min(10.,m.sqrt(max(0.,(b*b-e)/s)))
        sub=0.
        for j in range(len(u)):
            y=y1*u[j]**2
            sub+=w[j]*m.exp(-.5*y*y)*(b-m.sqrt(s*y*y+e))**2*(2*u[j])
        ans+=w[i]*sub*y1*m.exp(-.5*x*x)*2*(10-x0)*u[i]
    return ans*2/m.pi*M/t

def cont(M,l,r,rule):
    return (2*M*(EA(M,l)*EA(M,r)-2/m.pi)-2+
            penalty(M,l,r,*rule)+penalty(M,r,l,*rule))

@njit
def pos(a,b,c,u,w):
    # E[(a X^2 - b Y^2 + c)_+].  For c<=0 integrate out radius exactly.
    add=0.
    if c>0:
        add=a-b+c
        a,b,c=b,a,-c
    if a==0:
        return add
    th=m.atan2(m.sqrt(a),m.sqrt(b))
    z=0.
    for i in range(len(u)):
        h=a-(a+b)*m.sin(th*(1-u[i]**4))**2
        if h>0:
            z+=w[i]*4*u[i]**3*h*m.exp(c/(2*h))
    return add+4*th*z/m.pi

@njit
def gain(M,l,r,u,w):
    total=err=0.
    for p in range(l+1,M//2+1):
        h=M-p
        a=M*M/(h*(h+1))
        b=M*M/(p*(p-1))
        c=a*(1/l-1/M)-b*(1/r-1/M)
        v=pos(a*(1-1/l),b*(1-1/r),c,u,w)-err
        t=total+v
        err=(t-total)-v
        total=t
    return total

def exact(M,l,r,rule):
    """Integers, including zero pilots and unequal pilots with a floor above M/2."""
    if l>r:
        l,r=r,l
    assert 1<=l<=r and l+r<=M and M%2==0
    if r>M//2:
        # Enforced move to M-r: start there; subsequent moves need positive gain.
        p=M-r
        base=M*(M*(1-1/M)*(1/p+1/r)-Q)
        return base-(gain(M,l,r,*rule)-gain(M,max(l,p),r,*rule))
    g=gain(M,l,r,*rule)
    return M*(4-Q)-4-g-(g if l==r else gain(M,r,l,*rule))

def run(M):
    start=time.monotonic()
    d=M**(2/3)*(m.log(M)/4)**(1/3)
    rule=gl(52)
    def loss(loglr):
        l,r=np.exp(loglr)
        if min(l,r)<1.5 or l+r>M:
            return 1e8
        return cont(M,l,r,rule)
    opts=[]
    for a,b in [(1,1),(.25,1.8),(.8,.35),(1.5,1.4)]:
        fit=minimize(loss,np.log([a*d,b*d]),method='Nelder-Mead',
                     options={'xatol':1e-8,'fatol':1e-9})
        opts.append([*np.exp(fit.x),fit.fun])
    center=round(min(opts,key=lambda o:o[-1])[0])
    # Compare continuous scores on the nearby lattice. The integer envelope is
    # never below the continuous one. Check all local contenders and neighbors.
    grid=range(max(2,center-10),min(M//2,center+10)+1)
    local=sorted((cont(M,l,r,rule),l,r) for l in grid for r in grid if l<=r)
    e=gl(48)
    candidates=[]
    if M==100:
        pairs=[(l,r) for l in range(1,M//2+1) for r in range(l,M-l+1)]
        full=sorted((exact(M,l,r,e),l,r) for l,r in pairs)
        candidates=full[:10]
    else:
        best=float('inf')
        for lower,l,r in local:
            if lower>best+1e-7 and len(candidates)>=3:
                break
            val=exact(M,l,r,e)
            best=min(best,val)
            candidates.append((val,l,r))
        candidates.sort()
    v,l,r=candidates[0]
    high=exact(M,l,r,gl(88))
    real=cont(M,l,r,gl(100))
    rounding=high-real
    # Negative control: omit -1/M in both A_i² for the one-batch case.
    one=M*(4-Q)-4
    assert abs(exact(M,1,1,e)-one)<1e-7 and abs(M*(4-Q)-one)>3.99
    assert abs(high-v)<2e-7 and -1e-7<rounding<.02
    data=dict(M=M,l=l,r=r,L1=l-1,L2=r-1,S=high,R=(Q+high/M)/M,percent=100*high/(Q*M),
              S_cont=real,rho_scaled=rounding,angular_diff=high-v,
              cont_diff=cont(M,l,r,rule)-real,pred=C2*M**(1/3)*m.log(M)**(2/3),
              pilot_pred=d,starts=opts,candidates=candidates,one_score=one,
              wrong_one_score=M*(4-Q),seconds=time.monotonic()-start)
    (ROOT/f'two_{M}.json').write_text(json.dumps(data,indent=2)+'\n')
    print(M,l,r,high,rounding,high-v,data['pred'],data['seconds'],flush=True)

if __name__=='__main__':
    for M in list(map(int,sys.argv[1:])) or MS:
        run(M)
