"""Importance-weighted tuning. The validation scrambles (160000000+M+i) never enter here."""
from concurrent.futures import ThreadPoolExecutor
import time,sys,json
import math as m
import numpy as np
from scipy.optimize import differential_evolution
from scipy.special import ndtri
from scipy.stats import qmc
from numba import njit
from two import ROOT,MS
from designs import path,final,score

def net(M,power,seed):
    U=qmc.Sobol(6,bits=52,scramble=True,seed=seed).random_base2(power)
    g=1.25+.275*MS.index(M)
    scale=1.12+.0875*MS.index(M)
    # Same uniform points as the sequential prefix. Bias pilots toward zero
    # and broaden the second-batch innovation to cover rare overcommitment.
    t=abs(2*U[:,:2]-1)
    W=g*g*(t[:,0]*t[:,1])**(g-1)
    Z=ndtri(U)
    Z[:,:2]=-ndtri((1-t**g)*.5)
    W*=scale**2*np.exp(-.5*(scale**2-1)*(Z[:,2]**2+Z[:,3]**2))
    Z[:,2:4]*=scale
    return Z,W

@njit(nogil=True)
def estimate(M,k,d,opt,Z,W):
    s=0.
    for i in range(len(Z)):
        q,r,x,y,_=path(M,k,d,Z[i])
        p=final(M,q,r,x,y,opt)
        s+=W[i]*(score(M,q,r,x,y,p)+4/m.pi)
    return s/len(Z)-4/m.pi

def read(M,key):
    return np.array(json.loads((ROOT/f'tune_{key}_{M}.json').read_text())['d'])

def search(M,key):
    start=time.monotonic()
    k=int(key[1])
    shared=key[0]=='C'
    opt=key.endswith('b')
    seed=44100000+M+k*50000+1000*int(opt)+2000*int(shared)
    d0=read(M,'P'+str(k)+('b' if opt else ''))
    d1=read(M,'P'+str(k)+('' if opt else 'b'))
    l0=M**.5
    if k==4:
        bounds=[(.34,1.45),(.35,4.75),(.5,5.6),(.55,1.6)]
    else:
        bounds=[(.75,2.1),(.42,3.9),(.6,5.4),(.55,1.6)]
    if not shared:
        bounds+=[(.25,4.85)]
    def decode(v):
        q,z,c,h=v[:4]
        special=(2*z if k==3 else z) if shared else v[4]
        return np.array([round(q*l0),z,c,max(round(q*l0),min(M//2,round(h*d0[3]))),special])
    def rounded(d):
        q,z,c,h,b=d
        return np.array([q,round(z,2),round(c,2),h,
                         round(b,2) if not shared else round(z,2)*(2 if k==3 else 1)])
    # A few thousand weighted objective evaluations, then a fresh reranking.
    history=[]
    Z,W=net(M,15,seed)
    def loss(v):
        d=decode(v)
        val=estimate(M,k,d,opt,Z,W)
        history.append((val,d.tolist()))
        return val
    res=differential_evolution(loss,bounds,seed=seed,popsize=7,maxiter=24,polish=False,tol=.0002)
    history.sort()
    cand=[rounded(np.array(x[1])) for x in history[:12]]
    if not shared:
        cand+=[rounded(d0),rounded(d1)]
    Z,W=net(M,18,seed+1)
    def cost(d):
        return estimate(M,k,d,opt,Z,W)
    winner=min(cand,key=cost)
    # Two local sweeps; also keep previous minima for the final training net.
    for step in [.1,.04]:
        for j in range(4 if shared else 5):
            trials=[]
            for direction in [-2,-1,0,1,2]:
                d=winner.copy()
                if j in (0,3):
                    d[j]=min(round(d[j]*(1+step*direction)),M//2)
                else:
                    d[j]+=step*direction
                if 2<=d[0]<=d[3] and min(d[1:])>.08:
                    trials.append(rounded(d))
            winner=min(trials,key=cost)
            cand.append(winner)
    Z,W=net(M,19,seed+2)
    rerank=sorted((cost(np.array(d)),list(d)) for d in sorted(set(map(tuple,cand))))
    result=dict(M=M,key=key,d=rerank[0][1],seed=seed,n=res.nfev,first=history[:3],
                ranked=rerank,seconds=time.monotonic()-start)
    (ROOT/f'fit_{key}_{M}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(M,key,rerank[0][0],np.array(rerank[0][1]),result['seconds'],flush=True)

if __name__=='__main__':
    estimate(100,3,np.array([10.,2.,2.,31.,2.]),False,*net(100,3,1))
    with ThreadPoolExecutor(4) as ex:
        fs=[ex.submit(search,M,key) for M in list(map(int,sys.argv[1:])) or MS
            for key in ['P3','P4','C3','C4','P3b','P4b'] if not (ROOT/f'fit_{key}_{M}.json').exists()]
        for f in fs:
            f.result()
