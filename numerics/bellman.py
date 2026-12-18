"""Three-batch numerical continuation: optimize BOTH integer raises as functions of pilot means.

The planning objective integrates (5.2) with a real-valued clipped final action.
Execution always uses an integer final action. Evaluation uses independent nets.
"""
import math as m
import json,sys,time
import numpy as np
from numba import njit
from concurrent.futures import ThreadPoolExecutor
from designs import update,final,score,fold,Q
from two import ROOT,MS,gl

@njit
def density(M,x,l,q,u,w,a,v):
    # A = sqrt(X'^2 + d), X'|pilot ~ N(x,s²); integrate the folded law.
    d=(M-q)/(q*M)
    if q==l:
        a[0],v[0]=m.sqrt(x*x+d),1.
        return 1,a[0]
    s=m.sqrt((q-l)/(l*q))
    k=x/s
    count=0
    correction=0.
    for j in range(4):
        # Split the support at the mode and at 3 SD. Quadratic mesh near zero.
        lo=max(0.,k+(-8.5 if j==0 else 3*(j-2)))
        hi=max(0.,k+(8.5 if j==3 else 3*(j-1)))
        if hi<=lo:
            continue
        for i in range(len(u)):
            t=u[i]
            z=lo+(hi-lo)*(t*t if lo==0 else t)
            wt=w[i]*(hi-lo)*(2*t if lo==0 else 1)
            wt*= (m.exp(-.5*(z-k)**2)+m.exp(-.5*(z+k)**2))/m.sqrt(2*m.pi)
            a[count]=m.sqrt((s*z)**2+d)
            v[count]=wt
            correction+=wt*d/(a[count]+s*z)
            count+=1
    return count,x+fold(x,s)+correction

@njit
def cone(q,M,n,a,v,h,b,w):
    t=q/(M-q)
    if t*a[n-1]<=b[0]:
        return 0.
    j=0
    weight=first=second=ans=0.
    for i in range(n):
        z=t*a[i]
        while j<h and b[j]<z:
            weight+=w[j]
            first+=w[j]*b[j]
            second+=w[j]*b[j]**2
            j+=1
        ans+=v[i]*(z*(z*weight-2*first)+second)
    return ans/t

@njit
def value(M,q,r,n,A,a,v,h,B,b,w):
    return 2*A*B+cone(q,M,n,a,v,h,b,w)+cone(r,M,h,b,w,n,a,v)

@njit
def one_side(M,x,l,r,u,w,a,v,h,B,b,vb):
    bot=l
    top=M-r
    best=1e100
    arg=l
    # Discrete golden section, with explicit check of the pilot endpoint.
    i,j=0,0
    f,g=0.,0.
    while top-bot>6:
        if i<=bot or i>=top or j<=bot or j>=top or j<=i:
            i=bot+round((top-bot)*.38196601125)
            j=top-(i-bot)
            n,A=density(M,x,l,i,u,w,a,v)
            f=value(M,i,r,n,A,a,v,h,B,b,vb)
            n,A=density(M,x,l,j,u,w,a,v)
            g=value(M,j,r,n,A,a,v,h,B,b,vb)
        if f<g:
            top=j
            j,g=i,f
            i=top-j+bot
            n,A=density(M,x,l,i,u,w,a,v)
            f=value(M,i,r,n,A,a,v,h,B,b,vb)
        else:
            bot=i
            i,f=j,g
            j=top-i+bot
            n,A=density(M,x,l,j,u,w,a,v)
            g=value(M,j,r,n,A,a,v,h,B,b,vb)
    for q in range(bot-1,top+1):
        if q<bot:
            q=l
        n,A=density(M,x,l,q,u,w,a,v)
        test=value(M,q,r,n,A,a,v,h,B,b,vb)
        if test<best:
            best,arg=test,q
    return arg,best

@njit
def solve(M,x,y,l,k,u,w):
    a=np.empty(4*len(u))
    va=np.empty_like(a)
    b=np.empty_like(a)
    vb=np.empty_like(a)
    q,r=l,k
    for it in range(6):
        q0,r0=q,r
        h,B=density(M,y,k,r,u,w,b,vb)
        q,F=one_side(M,x,l,r,u,w,a,va,h,B,b,vb)
        n,A=density(M,x,l,q,u,w,a,va)
        r,F=one_side(M,y,k,q,u,w,b,vb,n,A,a,va)
        if q==q0 and r==r0:
            break
    V=(x+fold(x,m.sqrt(1/l-1/M)))*(y+fold(y,m.sqrt(1/k-1/M)))
    return q,r,M*(F-2*V)-Q

@njit
def brute(M,x,y,l,k,u,w):
    # Independent of coordinate search: enumerate all feasible raises, not final actions.
    ab=np.empty((2,M,4*len(u)))
    vv=np.empty_like(ab)
    size=np.empty((2,M),np.int64)
    means=np.empty((2,M))
    for j in range(2):
        p=l if j==0 else k
        for q in range(p,M-(k if j==0 else l)+1):
            size[j,q],means[j,q]=density(M,x if j==0 else y,p,q,u,w,ab[j,q],vv[j,q])
    best=1e100
    for q in range(l,M-k+1):
        for r in range(k,M-q+1):
            z=value(M,q,r,size[0,q],means[0,q],ab[0,q],vv[0,q],
                    size[1,r],means[1,r],ab[1,r],vv[1,r])
            if z<best:
                bq,br,best=q,r,z
    V=(x+fold(x,m.sqrt(1/l-1/M)))*(y+fold(y,m.sqrt(1/k-1/M)))
    return bq,br,M*(best-2*V)-Q

@njit(nogil=True)
def pilot(M,l,k,Z,W,u,w,exhaust=False):
    total=0.
    for i in range(len(Z)):
        for j in range(i+1 if l==k else len(Z)):
            x,y=Z[i]*m.sqrt(1-1/l),Z[j]*m.sqrt(1-1/k)
            if exhaust:
                s=brute(M,x,y,l,k,u,w)[2]
            else:
                s=solve(M,x,y,l,k,u,w)[2]
            total+=s*W[i]*W[j]*(2 if l==k and j<i else 1)
    return total

def outer(n):
    z,w=gl(n)
    t=7*z**2
    return t,14*z*w*np.sqrt(2/np.pi)*np.exp(-.5*t*t)

def pilots(M,ex):
    start=time.monotonic()
    def compare(pairs,n,d,br=False):
        Z,W=outer(n)
        u,w=gl(d)
        fs=[(l,k,ex.submit(pilot,M,l,k,Z,W,u,w,br)) for l,k in pairs]
        return sorted((f.result(),int(l),int(k)) for l,k,f in fs)
    if M==100:
        pairs=[(l,k) for l in range(1,22) for k in range(l,22)]
    else:
        pairs=[(l,l) for l in sorted(set(round(x*m.sqrt(M)) for x in np.arange(.6,2.31,.1)))]
    c=compare(pairs,24,10)
    l,k=c[0][1:]
    if M==100:
        fine=compare([(i,j) for i in range(max(2,l-2),l+3) for j in range(max(i,k-2),k+3)],42,18)
        br=compare([(i,j) for _,i,j in fine[:4]],32,15,True)
    else:
        radius=max(2,round(.12*m.sqrt(M)))
        ii=sorted(set(round(t) for t in np.linspace(l-radius,l+radius,13)))
        fine=compare([(i,i) for i in ii],40,16)
        br=[]
    j=fine[0][1]
    high=compare([(j,j)],62,24)
    result=dict(M=M,coarse=c,fine=fine,brute=br,high=high,l=j,seconds=time.monotonic()-start)
    (ROOT/f'pilot_{M}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(M,c[:2],fine[:2],br[:2],high,result['seconds'],flush=True)
    return j

@njit(nogil=True)
def buildrow(M,l,nodes,i,u,w):
    a=np.empty((len(nodes)-i,2))
    for j in range(i,len(nodes)):
        q,r,_=solve(M,nodes[i],nodes[j],l,l,u,w)
        if i==j:
            a[j-i,:]=(q+r)/2
        else:
            a[j-i,0],a[j-i,1]=q,r
    return a

def build(M,l,ex,n=None,d=16):
    start=time.monotonic()
    n=n or {100:161,1000:161,10000:193,100000:241,1000000:321}[M]
    scale=1/m.sqrt(l)
    nodes=scale*np.sinh(np.linspace(0,m.asinh(8/scale),n))
    u,w=gl(d)
    fs=[ex.submit(buildrow,M,l,nodes,i,u,w) for i in range(n)]
    out=np.empty((n,n,2))
    for i,f in enumerate(fs):
        out[i,i:]=f.result()
        out[i:,i]=out[i,i:,::-1]
    assert out.min()>=l and out.sum(2).max()<=M
    secs=time.monotonic()-start
    np.savez_compressed(ROOT/f'table_{M}.npz',nodes=nodes,actions=out,l=l,order=d,seconds=secs)
    print('table',M,l,n,d,secs,flush=True)

@njit
def lookup(M,x,y,nodes,actions):
    x,y=min(x,nodes[-1]),min(y,nodes[-1])
    i=max(np.searchsorted(nodes,x)-1,0)
    j=max(np.searchsorted(nodes,y)-1,0)
    u=(x-nodes[i])/(nodes[i+1]-nodes[i])
    v=(y-nodes[j])/(nodes[j+1]-nodes[j])
    q=r=0
    for a in range(2):
        t0=actions[i,j,a]*(1-u)+actions[i+1,j,a]*u
        t1=actions[i,j+1,a]*(1-u)+actions[i+1,j+1,a]*u
        p=round(t0*(1-v)+t1*v)
        if a==0:
            q=p
        else:
            r=min(p,M-q)
    return q,r

@njit(nogil=True)
def run_table(M,l,nodes,actions,Z):
    vals=np.empty(len(Z))
    for i in range(len(Z)):
        x,y=abs(Z[i,0])*m.sqrt(1-1/l),abs(Z[i,1])*m.sqrt(1-1/l)
        q,r=lookup(M,x,y,nodes,actions)
        assert q>=l and r>=l and q+r<=M
        x,y=update(x,l,q,Z[i,2]),update(y,l,r,Z[i,3])
        p=final(M,q,r,x,y,True)
        vals[i]=score(M,q,r,x,y,p)
    return vals

if __name__=='__main__':
    with ThreadPoolExecutor(6) as pool:
        for M in list(map(int,sys.argv[1:])) or MS:
            l=pilots(M,pool)
            build(M,l,pool)
