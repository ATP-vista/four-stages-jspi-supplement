import numpy as np
from scipy import optimize, stats
from numpy.polynomial.legendre import leggauss
phi=stats.norm.pdf; Phi=stats.norm.cdf
k=np.linspace(-14,14,20001); dk=k[1]-k[0]
mk=2*phi(k)+k*(1-2*Phi(-k)); pk=phi(k)
x,wq=leggauss(400); s=(x+1)/2*np.sqrt(12.0); ws=wq/2*np.sqrt(12.0)   # b=s^2, s in [0,sqrt12]
b=s**2; wb=ws*2*s*2*phi(b)          # half-normal density, db=2s ds
f0=1/np.sqrt(2*np.pi)
def face(ui,uj):
    B=b[:,None]; al=mk[None,:]/(B*ui); be=2/3*pk[None,:]*B**3
    tstar=np.cbrt(al/(2*be)); t=np.maximum(uj,tstar)
    val=al/t+be*t*t
    I=np.sum(val,axis=1)*dk   # trapezoid ~ fine (tails negligible)
    return f0*np.sum(I*wb)
G=lambda u1,u2: face(u1,u2)+face(u2,u1)
r=optimize.minimize_scalar(lambda u:G(u,u),bounds=(0.5,3),method='bounded',options={'xatol':1e-9})
print("u*=%.6f kappa3=%.8f kappa3-4/pi=%.8f"%(r.x,r.fun,r.fun-4/np.pi))
r2=optimize.minimize(lambda v:G(*v),[1.2,1.5],method='Nelder-Mead',options={'xatol':1e-8,'fatol':1e-12})
print("2D min",r2.x,r2.fun)
print("C2 2cbrt4/pi=%.6f"%(2*4**(1/3)/np.pi))
