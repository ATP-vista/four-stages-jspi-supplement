"""Executable controls. Each deliberate error must be rejected, even without a risk ranking."""
import time,json,math
import numpy as np
from numba import njit
from scipy.special import erf
from designs import (stage,safe,path,score,rawscore,final,update,normals,Q)
from sequential import seq
from bellman import lookup
from validate import params
from two import ROOT,MS

def folded(a,s):
    return a*erf(a/(math.sqrt(2)*s))+s*math.sqrt(2/math.pi)*math.exp(-.5*(a/s)**2)

def direct(M,q,r,x,y,p,virtual):
    # Independently subtract conditional benchmark from conditional posterior risk.
    h=M-p
    risk=(x*x+1/q-1/p)/h+(y*y+1/r-1/h)/p+1/(p*h)
    sub=1/M if virtual else 0.
    xy=folded(x,math.sqrt(1/q-sub))*folded(y,math.sqrt(1/r-sub))
    return M*M*risk-M*(x*x+y*y+1/q+1/r+2*xy)-(4/math.pi if virtual else 0)

@njit
def slack(M,d,Z):
    # Historical error: subtract the whole partner precision even without excess.
    total=0.
    for z in Z:
        l=int(d[0])
        x,y=abs(z[0])*math.sqrt(1-1/l),abs(z[1])*math.sqrt(1-1/l)
        q,r,both=stage(M,4,d,l,x,y)
        if not both:
            q,r=max(l,q-l),max(l,r-l)
        x,y=update(x,l,q,z[2]),update(y,l,r,z[3])
        if not both:
            s,t=safe(x,y,q,r,M,d[4])
            s,t=max(q,s-r),max(r,t-q)
            x,y=update(x,q,s,z[4]),update(y,r,t,z[5])
            q,r=s,t
        p=final(M,q,r,x,y,False)
        total+=score(M,q,r,x,y,p)
    return total/len(Z)

def replay(M,l,b,row,seed,wrong):
    # Separate implementation: signed sum divided by precision, Python MT19937,
    # exact enumeration of both terminal alternatives.
    g=np.random.RandomState(seed)
    x,y=abs(row[0])*math.sqrt(1-1/l),abs(row[1])*math.sqrt(1-1/l)
    q=r=l
    for i in range(M-2*l-1):
        e=row[2+i] if i<4 else g.normal()
        sx=abs(x)*math.sqrt(q*(q+1))-b*math.sqrt(q*r/M+q*(M-q-r)/M)
        sy=abs(y)*math.sqrt(r*(r+1))-b*math.sqrt(q*r/M+r*(M-q-r)/M)
        if (sx<=sy)!=wrong:
            x+=e*math.sqrt(1/q-1/(q+1))
            q+=1
        else:
            y+=e*math.sqrt(1/r-1/(r+1))
            r+=1
    return min(direct(M,q,r,abs(x),abs(y),p,True) for p in [q,q+1])

def run(M):
    start=time.monotonic()
    seed=392000000+M
    ds=params(M)
    Z=normals(16,seed)
    result=dict(M=M,seed=seed,n=len(Z))
    one=4/M-4/M**2
    target=M*(4-Q)-4
    assert abs(score(M,1,1,0.,0.,M//2)-target)<1e-7
    assert abs(rawscore(M,1,1,0.,0.,M//2)-target)<1e-7
    assert abs(M*M*(one-Q/M)-target)<1e-7
    assert abs(M*M*(4/M-Q/M)-target)>3.99
    result.update(one=one,QoverM=Q/M,wrong_one_shift=4)
    for name,d in ds.items():
        k=2 if name=='MC2' else int(name[1])
        l=int(d[0])
        err=0.
        for z in Z[:500]:
            q,r,x,y,_=path(M,k,d,z)
            p=final(M,q,r,x,y,k==2 or name.endswith('b'))
            err=max(err,abs(score(M,q,r,x,y,p)-direct(M,q,r,x,y,p,True)),
                    abs(rawscore(M,q,r,x,y,p)-direct(M,q,r,x,y,p,False)))
            if k==2 or name.endswith('b'):
                # The increment slopes of the loss are increasing.
                def loss(t):
                    return (x*x+1/q-1/M)/(M-t)+(y*y+1/r-1/M)/t
                for t in [max(q,p-1),min(M-r,p+1)]:
                    assert loss(t)>=loss(p)-1e-13
        assert err<1e-6
        if k>2:
            # Suppress the both-small branch on the zero input.
            q,r,both=stage(M,k,d,l,0.,0.)
            assert both and q==r==int(d[3])
            assert safe(0.,0.,l,l,M,d[1])!=(q,r)
        # Own instead of opposite arm in the final target.
        x,y=.11,2.1
        good=final(M,l,l,x,y,k==2 or name.endswith('b'))
        bad=final(M,l,l,y,x,k==2 or name.endswith('b'))
        assert good>bad and score(M,l,l,x,y,good)<score(M,l,l,x,y,bad)
        result[name]=dict(direct_error_max=err,correct_p=good,swapped_p=bad,
                          zero_wrong_q=l,zero_correct_q=int(d[3]) if k>2 else l)
    # Nontrivial forced commitment, k=0: safe alone must not pass.
    d=ds['P3']
    l=int(d[0])
    witness=None
    for y in np.linspace(.1,2,151):
        q,r,small=stage(M,3,d,l,0.,y)
        if not small and r>l:
            expected=max(l,min(M-q,int(math.sqrt(M)*(1.5*math.sqrt(M)/(l-1)/y**4)**(1/3))))
            assert expected==r
            assert safe(0.,y,l,l,M,d[1])[1]==l
            witness=dict(y=y,correct_r=r,omitted_r=l)
            break
    assert witness
    result['commit']=witness
    # Hand-calculated asymmetric safe levels: D=(.5,1.0), U=(1.5,2.0).
    a,b=safe(1.,1.5,4,4,M,1.)
    assert a==int(.4*M) and b==int(.2*M)
    assert (max(4,a-4),max(4,b-4))!=(a,b)
    from designs import mean_score
    ok=mean_score(M,4,ds['P4'],Z,False)
    wrong=slack(M,ds['P4'],Z)
    result.update(P4_control=ok,P4_bad_slack=wrong)
    assert wrong>ok+.05
    # Lookup transposition would send the large second raise to the wrong arm.
    with np.load(ROOT/f'table_{M}.npz') as t:
        l=int(t['l'])
        q,r=lookup(M,.01,1.5,t['nodes'],t['actions'])
        assert l<=r<q<=M-r
        assert lookup(M,1.5,.01,t['nodes'],t['actions'])==(r,q)
        result['lookup']=[q,r]
    # Independently replay a path and reject reversed sampling priority.
    l=round(M**.29)
    beta=1.1*math.sqrt(math.log(M))
    row=Z[3:4].copy()
    s=seq(M,l,beta,row,seed)[0]
    ref=replay(M,l,beta,row[0],seed,False)
    wrong=replay(M,l,beta,row[0],seed,True)
    assert abs(ref-s)<1e-6 and abs(wrong-s)>1
    result.update(seq=s,seq_replay=ref,seq_reversed=wrong,seconds=time.monotonic()-start)
    (ROOT/f'control_{M}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(M,witness,ok,result['P4_bad_slack'],abs(ref-s),wrong,result['seconds'],flush=True)

if __name__=='__main__':
    for M in MS:
        run(M)
