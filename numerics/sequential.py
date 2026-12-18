"""Pilot then single-observation feedback. No block approximation of the sampling decisions."""
import math as m
import numpy as np
import time,json,sys
from numba import njit
from concurrent.futures import ThreadPoolExecutor
from designs import normals,score,update,final
from two import ROOT,MS

@njit(nogil=True)
def seq(M,l,z,Z,seed):
    np.random.seed(seed)
    index=np.arange(M,dtype=np.float64)
    bias=z*np.sqrt(index*(M-index)/M)
    coef=np.sqrt(index*(index+1))
    inc=1/coef[1:]
    s=m.sqrt(1-1/l)
    vals=np.empty(len(Z))
    for i,row in enumerate(Z):
        x,y=s*abs(row[0]),s*abs(row[1])
        q=r=l
        for step in range(M-2*l-1):
            e=row[2+step] if step<4 else np.random.standard_normal()
            if abs(x)*coef[q]-bias[q]<=abs(y)*coef[r]-bias[r]:
                x+=inc[q-1]*e
                q+=1
            else:
                y+=inc[r-1]*e
                r+=1
        p=final(M,q,r,abs(x),abs(y),True)
        vals[i]=score(M,q,r,abs(x),abs(y),p)
    return vals

def screen(M,ex):
    start=time.monotonic()
    l=max(2,round(M**.29))
    power={100:14,1000:13,10000:11,100000:9}[M]
    records=[]
    for z in (0.,.75,1.25,1.75,2.25):
        seeds=[73415000+M+i for i in range(8)]
        f=[ex.submit(seq,M,l,z,normals(power,s),s+5000000) for s in seeds]
        a=np.concatenate([g.result() for g in f])
        records.append(dict(M=M,l=l,z=z,seeds=seeds,n=len(a),S=a.mean(),
                            se=a.std(ddof=1)/m.sqrt(len(a)),max=a.max()))
    data=dict(records=records,seconds=time.monotonic()-start)
    (ROOT/f'seqscreen_{M}.json').write_text(json.dumps(data,indent=2)+'\n')
    print(M,l,[(round(float(r['S']),4),round(float(r['se']),4),round(float(r['max']),1)) for r in records],data['seconds'],flush=True)

def validate(M,i):
    start=time.monotonic()
    power=14-MS.index(M)
    seed=160000000+M+i
    l=round(M**.29)
    z=1.1*m.sqrt(m.log(M))
    Z=normals(power,seed)
    a=seq(M,l,z,Z,seed+2000000)
    return dict(M=M,rep=i,seed=seed,suffix_seed=seed+2000000,l=l,z=z,n=len(a),
                S=a.mean(),sd=a.std(ddof=1),max=a.max(),seconds=time.monotonic()-start)

def production(M,ex,count):
    start=time.monotonic()
    path=ROOT/f'seq_{M}.jsonl'
    prev={j['rep']:j for j in map(json.loads,path.read_text().splitlines())} if path.exists() else {}
    fs=[ex.submit(validate,M,i) for i in range(count) if i not in prev]
    with path.open('a') as out:
        for f in fs:
            row=f.result()
            prev[row['rep']]=row
            print(json.dumps(row),file=out,flush=True)
    s=np.array([j['S'] for j in prev.values()])
    print(M,len(s),s.mean(),s.std(ddof=1)/np.sqrt(len(s)),time.monotonic()-start,flush=True)

def extra(ex):
    with (ROOT/'seqpilot.jsonl').open('w') as out:
        for M,power in [(100,14),(1000,13),(10000,11)]:
            for b in [2.75,3.25,4.,5.]:
                t=time.monotonic()
                f=[ex.submit(seq,M,round(M**.29),b,normals(power,365000+M+i),400000+M+i) for i in range(6)]
                a=np.concatenate([o.result() for o in f])
                print(json.dumps([M,power,b,a.mean(),a.std()/np.sqrt(len(a)),a.max(),time.monotonic()-t]),file=out)

if __name__=='__main__':
    seq(20,2,.5,normals(2,1),10)
    with ThreadPoolExecutor(6) as ex:
        if sys.argv[1:2]==['run']:
            for M in list(map(int,sys.argv[3:])) or MS:
                production(M,ex,int(sys.argv[2]))
        elif sys.argv[1:2]==['extra']:
            extra(ex)
        else:
            for M in list(map(int,sys.argv[1:])) or [100,1000,10000,100000]:
                screen(M,ex)
