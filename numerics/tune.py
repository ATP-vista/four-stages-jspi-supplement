"""Screen policy constants using common training innovations, then rerank on fresh nets."""
import json,sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.optimize import differential_evolution
from designs import normals,mean_score
from two import MS,ROOT

def tune(M,kind,opt):
    start=time.monotonic()
    label='P'+str(kind)+('b' if opt else '')
    base=613000+M+kind*1000+100*int(opt)
    pilot=M**(.5 if kind==3 else .4)
    bounds=[(.24,min(4.5,M*.34/pilot)),(.35,4.6),(.15,6.5),
            (.10,min(3.,M*.47/M**(.8 if kind==3 else .7))),
            (.35,5.0) if kind==4 else (.1,5.)]
    def decode(v):
        a,z,c,h,k=v
        q=1+max(1,round(a*pilot))
        H=max(q,min(M//2,1+round(h*M**(.8 if kind==3 else .7))))
        return np.array([q,z,c,H,k])
    pool=[]
    trace=[]
    for phase,b in enumerate([13,15]):
        Z=normals(b,base+phase)
        def loss(v):
            d=decode(v)
            val=mean_score(M,kind,d,Z,opt)
            pool.append((val,v.copy()))
            return val
        if phase==0:
            init='latinhypercube'
        else:
            pool.sort(key=lambda x:x[0])
            init=np.array([v for _,v in pool[:36]])
            init[8:]+=np.random.default_rng(base+3).normal(0,.24,init[8:].shape)
            init=init.clip(*np.array(bounds).T)
            pool=[]
        result=differential_evolution(loss,bounds,init=init,seed=base+phase,popsize=9,
                      maxiter=[29,17][phase],polish=False,tol=0.0003,atol=.0001)
        trace.append(dict(power=b,n=result.nfev,best=result.fun,d=decode(result.x).tolist()))
    pool.sort(key=lambda x:x[0])
    shortlist=[decode(v) for _,v in pool[:22]]+[np.array(trace[0]['d'])]
    validation=np.vstack([normals(16,base+10+i) for i in range(4)])
    ranked=sorted([(mean_score(M,kind,d,validation,opt),d.tolist()) for d in shortlist])
    out=dict(M=M,label=label,base=base,trace=trace,ranked=ranked,d=ranked[0][1],
             seconds=time.monotonic()-start)
    (ROOT/f'tune_{label}_{M}.json').write_text(json.dumps(out,indent=2)+'\n')
    print(M,label,ranked[0],out['seconds'],flush=True)

if __name__=='__main__':
    mean_score(100,3,np.array([10.,2.,2.,31.,2.]),normals(3,1),False)
    with ThreadPoolExecutor(4) as ex:
        jobs=[ex.submit(tune,M,k,opt) for M in list(map(int,sys.argv[1:])) or MS
              for k in (3,4) for opt in (False,True)]
        for job in jobs:
            job.result()
