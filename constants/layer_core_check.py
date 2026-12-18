"""Check of the layer functional behind kappa_3 (paper eq. 2.7 / F_s in Sec. 6), from the raw model.

For the design pi_3 of Def. 6.6 in the core of the layer (fixed standardized small pilot mean k, partner pilot
mean b, commitment t), compute EXACTLY (2-D quadrature, no asymptotic lemma) the pilot-conditional scaled mismatch
    sigma_s * E[D^2 | pilot]
for standard normal priors at large M, and compare with the claimed limit
    F_s(k,b,t) = m_k/(b t u_s) + (2/3) phi(k) b^3 t^2 .
D^2 is the true scaled mismatch of the final allocation (both last-batch movements included), conditional on the
second-review state: E[D^2|F_2] = M/(p_s p_g) [ (p_s mu_s - p_g mu_g)^2 + p_s^2 Var a_s + p_g^2 Var a_g ].

Controls that must FAIL: the same numbers against (C1) m_k -> |k| and (C2) 2/3 -> 1/3.
"""
import numpy as np
from scipy import integrate, stats

phi = stats.norm.pdf
Phi = stats.norm.cdf


def g(x):  # E|x+Z| - x, x >= 0
    return 2 * phi(x) - 2 * x * Phi(-x)


def folded(x, s):
    """mean and variance of |x + N(0,s^2)| in cancellation-free form."""
    ax = abs(x)
    if s <= 0:
        return ax, 0.0
    gg = g(ax / s)
    mu = ax + s * gg
    var = s * s - s * gg * (2 * ax + s * gg)
    return mu, max(var, 0.0)


def m_post(k):
    return 2 * phi(k) + k * (1 - 2 * Phi(-k))


def cond_D2(xs, xg, M, qs, qg, McmQs):
    """E[D^2 | second-review state], clipped plug-in final allocation (Def. 6.6(iv))."""
    y, bp = abs(xs), abs(xg)
    pg_star = M * y / (y + bp) if y + bp > 0 else qg
    pg = min(max(pg_star, qg), McmQs)            # p_g in [q_g, M - q_s]
    ps = M - pg
    ps_minus_qs = McmQs - pg                      # (M - q_s) - p_g, no cancellation
    ss = np.sqrt(max(ps_minus_qs, 0.0) / (qs * ps))
    sg = np.sqrt(max(pg - qg, 0.0) / (qg * pg))
    mus, vs = folded(xs, ss)
    mug, vg = folded(xg, sg)
    if pg_star > qg and pg_star < McmQs:
        lin = 0.0                                 # p_s y - p_g b' = 0 exactly at the plug-in target
    else:
        lin = ps * y - pg * bp
    diff = lin + ps * (mus - y) - pg * (mug - bp)
    return M / (ps * pg) * (diff * diff + ps * ps * vs + pg * pg * vg)


def layer_cost(M, u, k, b, t, ngh=24):
    ell = u * np.sqrt(M)
    sig = ell ** -0.5
    z = np.sqrt(64 * np.log(M))
    assert abs(k) < z
    Dg = b - z * sig
    Us = sig * abs(k) + z * sig
    McmQs = M * Us / (Us + Dg)                    # M - q_s, q_s = Pi_s
    qs = M - McmQs
    qg = t * np.sqrt(M)
    assert qg >= ell and qg < McmQs
    taus = np.sqrt(1 / ell - 1 / qs)
    taug = np.sqrt(1 / ell - 1 / qg)
    xh, wh = np.polynomial.hermite_e.hermegauss(ngh)
    wh = wh / np.sqrt(2 * np.pi)
    tot = 0.0
    for xgz, wgz in zip(xh, wh):
        xg = b + taug * xgz
        Xc = qg * abs(xg) / (M - qg)              # clipping threshold for |x_s'|
        dens = lambda x: phi((x - sig * k) / taus) / taus
        f = lambda x: cond_D2(x, xg, M, qs, qg, McmQs) * dens(x)
        lo, hi = sig * k - 12 * taus, sig * k + 12 * taus
        pts = sorted({-Xc, Xc, 0.0, -2 * Xc, 2 * Xc, sig * k})
        segs = [lo] + [p for p in pts if lo < p < hi] + [hi]
        val = 0.0
        for a_, b_ in zip(segs, segs[1:]):
            v, _ = integrate.quad(f, a_, b_, limit=400, epsabs=0, epsrel=1e-10)
            val += v
        tot += wgz * val
    return sig * tot


def F(k, b, t, u, mfun=m_post, c=2 / 3):
    return mfun(k) / (b * t * u) + c * phi(k) * b ** 3 * t ** 2


if __name__ == '__main__':
    u = 1.358834
    cases = [(0.0, 1.0, u), (0.0, 1.0, 2 * u), (1.0, 0.5, 3 * u), (1.5, 2.0, u), (-0.7, 1.5, 1.5 * u)]
    Ms = [1e12, 1e18, 1e24, 1e32]
    print("sigma_s E[D^2|pilot] (exact quadrature) vs F_s(k,b,t); controls C1 (m_k->|k|), C2 (2/3->1/3)")
    for (k, b, t) in cases:
        vals = [layer_cost(M, u, k, b, t) for M in Ms]
        Fv, C1, C2 = F(k, b, t, u), F(k, b, t, u, mfun=abs), F(k, b, t, u, c=1 / 3)
        print(f"k={k:+.1f} b={b:.1f} t={t:.3f}: " + "  ".join(f"M=1e{int(np.log10(M))}:{v:.5f}" for M, v in zip(Ms, vals))
              + f" | F={Fv:.5f} rel.err(last)={vals[-1]/Fv-1:+.2e} | C1={C1:.5f} C2={C2:.5f}")
