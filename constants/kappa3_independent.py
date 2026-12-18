"""Independent recomputation of kappa_3 = min Gamma (paper eq. 2.7), standard normal priors.

Independent of kappa3_check.py (uniform k-grid + Gauss-Legendre in sqrt(b)): here nested adaptive
quadrature (scipy.integrate.quad) on the closed-form inner minimum, Brent on the diagonal, and 2-D
off-diagonal probes around the minimizer. Controls that must FAIL to reproduce 4.7117:
  C1  m_k -> |k|            (pilot mean instead of posterior mean of |theta_i|/sigma)
  C2  2/3 -> 1/3            (over-commitment coefficient)
  C3  no constraint t>=u_j  (Gamma(u,u) then has no interior minimum on the diagonal)
"""
import numpy as np
from scipy import integrate, optimize, stats

phi = stats.norm.pdf
Phi = stats.norm.cdf
f0 = 1 / np.sqrt(2 * np.pi)


def m_post(k):
    k = abs(k)
    return 2 * phi(k) + k * (1 - 2 * Phi(-k))


def gamma_face(k, b, ui, uj, mfun=m_post, c_over=2 / 3, constrained=True):
    m = mfun(k)
    ph = phi(k)
    if ph == 0.0:  # far tail: unconstrained branch, F -> 0 faster than any power
        return 0.0
    al = m / (b * ui)          # F = al/t + be*t^2, unconstrained argmin t* = (al/(2 be))^(1/3)
    be = c_over * ph * b ** 3
    if (not constrained) or al > 2 * be * uj ** 3:   # t* > u_j: closed form, no overflow
        return 1.5 * 2 ** (1 / 3) * al ** (2 / 3) * be ** (1 / 3)
    return al / uj + be * uj * uj


def face(ui, uj, **kw):
    # f_i(0) * E_{b ~ half-normal} int_R gamma(k,b) dk ; gamma even in k
    def inner(b):
        v, _ = integrate.quad(lambda k: gamma_face(k, b, ui, uj, **kw), 0, 40, limit=400,
                              epsabs=1e-13, epsrel=1e-11, points=[1, 2, 4, 8])
        return 2 * v
    outer, _ = integrate.quad(lambda b: inner(b) * 2 * phi(b), 0, 12, limit=400,
                              epsabs=1e-12, epsrel=1e-10, points=[0.05, 0.3, 1, 2, 4])
    return f0 * outer


def Gamma(u1, u2, **kw):
    return face(u1, u2, **kw) + face(u2, u1, **kw)


def diag_min(**kw):
    r = optimize.minimize_scalar(lambda u: Gamma(u, u, **kw), bounds=(0.3, 6), method='bounded',
                                 options={'xatol': 1e-6})
    return r.x, r.fun


if __name__ == '__main__':
    u, k3 = diag_min()
    print(f"main: u* = {u:.6f}  kappa3 = {k3:.7f}  kappa3-4/pi = {k3-4/np.pi:.7f}")
    # 2-D: the diagonal minimizer must be a strict local minimum in every direction
    for d in [(1.05, 1.05), (0.95, 0.95), (1.05, 0.95), (1.02, 0.98), (1.0, 1.03), (1.0, 0.97)]:
        print(f"  Gamma(u*{d[0]}, u*{d[1]}) - kappa3 = {Gamma(u*d[0], u*d[1]) - k3:.6f}")
    print("controls (must FAIL to give 4.7117):")
    uc, vc = diag_min(mfun=abs)
    print(f"  C1 m_k->|k|:      u = {uc:.5f}  min = {vc:.6f}   fails = {abs(vc-4.7117)>1e-2}")
    uc, vc = diag_min(c_over=1 / 3)
    print(f"  C2 2/3->1/3:      u = {uc:.5f}  min = {vc:.6f}   fails = {abs(vc-4.7117)>1e-2}")
    vals = [Gamma(x, x, constrained=False) for x in (0.5, 1.0, 1.3588, 2.0, 4.0)]
    mono = all(a > b for a, b in zip(vals, vals[1:]))
    print(f"  C3 unconstrained: Gamma(u,u) at u=0.5,1,1.36,2,4 = {np.round(vals,5)}  strictly decreasing = {mono}")
