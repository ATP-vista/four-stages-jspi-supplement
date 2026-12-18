"""Integer policies. q,r,p,h are precisions. Inputs to decisions are absolute means."""
import math as m
import numpy as np
from scipy.stats import qmc
from scipy.special import ndtri
from numba import njit

Q=2+4/m.pi

def normals(power,seed,dim=6):
    return ndtri(qmc.Sobol(dim,bits=52,scramble=True,seed=seed).random_base2(power))

@njit
def fold(x,s):
    if s<=0 or x>=10*s:
        return 0.
    v=x/s
    return s*(m.sqrt(2/m.pi)*m.exp(-v*v/2)-v*m.erfc(v/m.sqrt(2)))

@njit
def update(x,q,p,z):
    return abs(x+z*m.sqrt((p-q)/(q*p)))

@njit
def safe(x,y,q,r,M,z):
    a,b=z/m.sqrt(q),z/m.sqrt(r)
    j,k=max(y-b,0.),max(x-a,0.)
    return (max(q,min(M-r,int(M*j/(x+a+j)))),
            max(r,min(M-q,int(M*k/(y+b+k)))))

@njit
def stage(M,kind,d,q,x,y):
    # P3: (pilot precision,z,c,H precision,K); P4: (...,z2)
    z,c,H=d[1],d[2],int(d[3])
    is3=kind==3
    if max(x,y)*m.sqrt(q if is3 else q-1)<=c:
        return H,H,True
    s,g=safe(x,y,q,q,M,z)
    if is3:
        a,b=min(x,y),max(x,y)
        k=a*m.sqrt(q)
        if k<=d[4]:
            # A=max(8,K+1,sqrt(q)/c+1) includes every triggered k and b
            # up to A. Outside the core keep the paper's fallback.
            u=(q-1)/m.sqrt(M)
            A=max(8.,d[4]+1,m.sqrt(q)/c+1)
            if k<=A and 1/A<=b<=A:
                t=(.75*(k+fold(k,1.))*m.sqrt(2*m.pi)*m.exp(.5*k*k)/(u*b**4))**(1/3)
            else:
                t=(1+k)**4/m.sqrt(b)
            target=int(max(u,t)*m.sqrt(M))
            if y>=x:
                g=max(g,min(M-s,target))
            else:
                s=max(s,min(M-g,target))
    return s,g,False

@njit
def final(M,q,r,x,y,opt):
    if not opt:
        return min(M-r,max(q,int(M*y/(x+y)) if x+y else M//2))
    a=x*x+(M-q)/(q*M)
    b=y*y+(M-r)/(r*M)
    p=min(M-r,max(q,int(M*m.sqrt(b)/(m.sqrt(a)+m.sqrt(b)))))
    h=M-p
    if p<M-r and b*h*(h-1)>a*p*(p+1):
        p+=1
    return p

@njit
def score(M,q,r,x,y,p):
    # Conditional form of Lemma 2.2, control variate at virtual precision M.
    h=M-p
    s,t=m.sqrt((M-q)/(q*M)),m.sqrt((M-r)/(r*M))
    gx,gy=fold(x,s),fold(y,t)
    return M*((p*x-h*y)**2/(p*h)+(p-q)/(q*h)+(h-r)/(r*p)
              -2*(x*gy+y*gx+gx*gy))-4/m.pi

@njit
def rawscore(M,q,r,x,y,p):
    h=M-p
    gx,gy=fold(x,1/m.sqrt(q)),fold(y,1/m.sqrt(r))
    return M*((p*x-h*y)**2/(p*h)+(p-q)/(q*h)+(h-r)/(r*p)
              -2*(x*gy+y*gx+gx*gy))

@njit
def path(M,kind,d,z):
    l=int(d[0])
    x,y=abs(z[0])*m.sqrt(1-1/l),abs(z[1])*m.sqrt(1-1/l)
    if kind==2:
        return l,l,x,y,False
    q,r,small=stage(M,kind,d,l,x,y)
    assert l<=q and l<=r and q+r<=M
    x,y=update(x,l,q,z[2]),update(y,l,r,z[3])
    used=False
    if kind==4 and not small:
        s,t=safe(x,y,q,r,M,d[4])
        assert s>=q and t>=r and s+t<=M
        used=q+r>2*l and s+t>q+r and s+t<M
        x,y=update(x,q,s,z[4]),update(y,r,t,z[5])
        q,r=s,t
    return q,r,x,y,used

@njit(nogil=True)
def mean_score(M,kind,d,Z,opt):
    total=0.
    for z in Z:
        q,r,x,y,used=path(M,kind,d,z)
        p=final(M,q,r,x,y,opt)
        total+=score(M,q,r,x,y,p)
    return total/len(Z)

@njit(nogil=True)
def details(M,kind,d,Z,opt):
    vals=np.empty((len(Z),4))
    for i in range(len(Z)):
        q,r,x,y,used=path(M,kind,d,Z[i])
        p=final(M,q,r,x,y,opt)
        assert q<=p<=M-r
        vals[i,0]=score(M,q,r,x,y,p)
        vals[i,1]=rawscore(M,q,r,x,y,p)
        vals[i,2]=1. if used else 0.
        vals[i,3]=1. if q+r==M else 0.
    return vals
