"""Tail check for the single-observation rule. Simulate actual sums instead of posterior innovations.
At large M ordinary sampling may see very few nearly zero means. Tilt the prior and undo the tilt.
"""
import json,sys,math,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
from designs import score,normals
from two import ROOT,MS

@njit(nogil=True)
def simulate(M,l,b,Z,theta,seed):
    np.random.seed(seed)
    a=np.arange(1,M+1,dtype=np.float64)
    factor=np.sqrt(1+1/a)
    bias=b*np.sqrt(a*(M-a)/M)
    v=np.empty(len(Z))
    for i in range(len(Z)):
        q=r=l
        t,u=theta[i,0],theta[i,1]
        x=(l-1)*t+math.sqrt(l-1)*Z[i,2]
        y=(l-1)*u+math.sqrt(l-1)*Z[i,3]
        for j in range(M-2*l-1):
            eps=Z[i,j+4] if j<2 else np.random.standard_normal()
            if abs(x)*factor[q-1]-bias[q-1]<=abs(y)*factor[r-1]-bias[r-1]:
                x+=t+eps
                q+=1
            else:
                y+=u+eps
                r+=1
        # Compare posterior risk for each of the two possible remaining draws.
        xx,yy=abs(x)/q,abs(y)/r
        p=q+1 if yy**2/(q*(q+1))>=xx**2/(r*(r+1)) else q
        v[i]=score(M,q,r,xx,yy,p)
    return v

def replicate(M,i):
    start=time.monotonic()
    seed=160000000+M+i
    power=14-MS.index(M)
    l=round(M**.29)
    z=1.1*math.sqrt(math.log(M))
    Z=normals(power,seed)
    widths=np.array([1.,1/math.sqrt(l),M**(-.25),2/math.sqrt(M)])
    probs=np.array([.4,.15,.2,.25])
    rng=np.random.default_rng(seed+5000000)
    theta=Z[:,:2]*rng.choice(widths,size=(len(Z),2),p=probs)
    inv=np.zeros_like(theta)
    for s,w in zip(widths,probs):
        inv+=w/s*np.exp(-.5*theta**2*(1/s**2-1))
    W=1/(inv[:,0]*inv[:,1])
    v=simulate(M,l,z,Z,theta,seed+7000000)
    centered=(v+4/math.pi)*W-4/math.pi
    Qval=(abs(theta[:,0])+abs(theta[:,1]))**2
    return dict(M=M,rep=i,seed=seed,n=len(Z),S=centered.mean(),max=centered.max(),
                wrong_no_weight=v.mean(),Q=np.mean(W*Qval),wrong_Q=Qval.mean(),
                norm=W.mean(),seconds=time.monotonic()-start)

def run(M,ex,n):
    start=time.monotonic()
    f=ROOT/f'stack_{M}.jsonl'
    rec={j['rep']:j for j in map(json.loads,f.read_text().splitlines())} if f.exists() else {}
    jobs=[ex.submit(replicate,M,i) for i in range(n) if i not in rec]
    with f.open('a') as out:
        for job in jobs:
            a=job.result()
            rec[a['rep']]=a
            print(json.dumps(a),file=out,flush=True)
    print(M,len(rec),time.monotonic()-start,flush=True)
    for key in ['S','norm','Q','wrong_Q','wrong_no_weight']:
        v=np.array([j[key] for j in rec.values()])
        print(key,v.mean(),v.std(ddof=1)/math.sqrt(len(v)),flush=True)

if __name__=='__main__':
    replicate(100,0)
    with ThreadPoolExecutor(6) as ex:
        for M in map(int,sys.argv[2:]):
            run(M,ex,int(sys.argv[1]))
