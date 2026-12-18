"""Strength of the three-batch comparator. Numerical diagnostics, not certified bounds."""
import json,time,math,sys
from concurrent.futures import ThreadPoolExecutor
from two import ROOT,MS,gl,Q
from bellman import pilot,outer

def oracle(M,l):
    # Charge for just this pilot floor with both virtual X(M)'s known for free.
    t=l/(M-l)
    return (M-1)*2/math.pi*((t+1/t)*math.atan(t)-1)

def run(M,ex):
    t0=time.monotonic()
    l=json.loads((ROOT/f'pilot_{M}.json').read_text())['l']
    def batch(pairs,n,d,exhaustive=False):
        args=(*outer(n),*gl(d),exhaustive)
        jobs=[(a,b,ex.submit(pilot,M,a,b,*args)) for a,b in pairs]
        return sorted([f.result(),a,b] for a,b,f in jobs)
    if M==100:
        allowed=[(a,b) for a in range(1,51) for b in range(a,101-a)
                 if oracle(M,a)+oracle(M,b)-Q<=2.3]
        rough=batch(allowed,21,10,True)
        tight=batch([(a,b) for _,a,b in rough[:7]],44,20,True)
        best=batch([(a,b) for _,a,b in tight[:3]],66,26,True)
    else:
        grid=sorted({round(l*c) for c in [.55,.75,.9,.97,1.,1.03,1.10,1.25,1.55]})
        rough=batch([(a,b) for a in grid for b in grid if b>=a],32,13)
        tight=batch([(a,b) for _,a,b in rough[:6]],52,22)
        best=batch([(a,b) for _,a,b in tight[:2]],77,30)
    # Negative control: freeze both second-round commitments at the pilot.
    # This is exactly a two-batch rule and must be worse even with optimized pilots.
    two=json.loads((ROOT/f'two_{M}.json').read_text())['S_cont']
    assert two-best[0][0]>5
    result=dict(M=M,rough=rough,tight=tight,best=best,disabled_best_two_cont=two,
                seconds=time.monotonic()-t0)
    (ROOT/f'audit3_{M}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(M,len(rough),rough[:2],tight[:2],best,result['seconds'],flush=True)

if __name__=='__main__':
    with ThreadPoolExecutor(4) as ex:
        for M in list(map(int,sys.argv[1:])) or MS:
            run(M,ex)
