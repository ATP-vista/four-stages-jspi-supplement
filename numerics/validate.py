"""Common randomized nets, saved by replicate. No fitting on these randomizations."""
from concurrent.futures import ThreadPoolExecutor
import json,sys,time,math
import numpy as np
from designs import details,normals,Q
from two import ROOT,MS
from bellman import run_table
from refine import net

LABELS=['P3','P4','C3','C4','P3b','P4b']

def params(M):
    ds={k:np.array(json.loads((ROOT/f'fit_{k}_{M}.json').read_text())['d']) for k in LABELS}
    ds['MC2']=np.array([float(json.loads((ROOT/f'two_{M}.json').read_text())['l'])])
    return ds

def run(M,power,i,ds,table,weighted):
    start=time.monotonic()
    seed=(160000000 if weighted else 320000000)+M+i
    if weighted:
        Z,W=net(M,power,seed)
    else:
        Z,W=normals(power,seed),np.ones(2**power)
    out=dict(M=M,rep=i,seed=seed,power=power,weighted=weighted)
    out['norm']=W.mean()
    out['Q']=np.mean(W*(abs(Z[:,0])+abs(Z[:,1]))**2)
    out['wrong_Q']=np.mean(W*(Z[:,0]**2+Z[:,1]**2))
    out['var_increment']=np.mean(W*(Z[:,2]**2+Z[:,3]**2)/2)
    for k,d in ds.items():
        kind=2 if k=='MC2' else int(k[1])
        arr=details(M,kind,d,Z,kind==2 or k.endswith('b'))
        vals=W*(arr[:,0]+4/math.pi)-4/math.pi
        out[k]=vals.mean()
        out[k+'_max']=vals.max()
        out[k+'_raw']=np.mean(W*arr[:,1])
        out[k+'_four']=np.mean(W*arr[:,2])
        out[k+'_full']=np.mean(W*arr[:,3])
        del arr
    vals=W*(run_table(M,*table,Z)+4/math.pi)-4/math.pi
    out['D3']=vals.mean()
    out['D3_max']=vals.max()
    out['seconds']=time.monotonic()-start
    return out

def collect(M,n,ex,weighted):
    start=time.monotonic()
    name='valid' if weighted else 'plain'
    file=ROOT/f'{name}_{M}.jsonl'
    previous={j['rep']:j for j in map(json.loads,file.read_text().splitlines())} if file.exists() else {}
    ds=params(M)
    with np.load(ROOT/f'table_{M}.npz') as a:
        table=(int(a['l']),a['nodes'],a['actions'])
    power=(18 if M<=1000 else 19) if weighted else 17
    fs=[ex.submit(run,M,power,i,ds,table,weighted) for i in range(n) if i not in previous]
    with file.open('a') as f:
        for job in fs:
            r=job.result()
            previous[r['rep']]=r
            print(json.dumps(r),file=f,flush=True)
    print(M,name,len(previous),time.monotonic()-start,flush=True)
    for k in [*ds,'D3','P4_four','Q']:
        vals=np.array([r[k] for r in previous.values()])
        print(k,'%.8f +- %.7f'%(vals.mean(),vals.std(ddof=1)/math.sqrt(len(vals))),flush=True)

if __name__=='__main__':
    weighted=sys.argv[1]=='valid'
    normals(2,42)
    with ThreadPoolExecutor(5) as ex:
        for M in list(map(int,sys.argv[3:])) or MS:
            collect(M,int(sys.argv[2]),ex,weighted)
