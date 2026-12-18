"""Independent numerics for the two-batch constant C_2 = 2*4^(1/3)/pi (Thm 2.4(b)) and for
Rekab's design, Prop 5.3: M R - Q = 2 lam log(T/K)/K + B (K/T)^2 + o(.), limit 4/(pi*gamma) at K = gamma log T.

Standard normal priors (r_i = 1, beta_i = 0). Equal pilots L on both arms, ell = 1 + L, pilot means
xi ~ N(0, v), v = L/ell, delta = 1/ell - 1/M, M = T + 2.

Exact pilot-conditional risks (paper eqs. 5.2 and 5.5), continuous allocations (lattice rounding ignored):
  Rekab:  M R = 2 E[(y^2+delta)/F],  F = clip(y/(y+b), a, 1-a),  a = K/T,  y,b iid |xi|
  hedged: M R = E(A1+A2)^2 + M(E Pi_1 + E Pi_2),  A_i = sqrt(xi_i^2 + delta)   (optimal second batch)
No step below uses the paper's asymptotic lemmas; every expectation is a direct quadrature.

Controls that must FAIL:
  C2 check  - alternatives 0.8021 (K_i with 1/3 instead of 2/3) and 1.6042 (pilot-uncertainty coefficient
              f(0) instead of f(0)/2) must be rejected by the numerics;
  Rekab     - the hedged (optimal) second batch with the same pilot K = gamma log T must NOT approach 4/(pi gamma);
              the half coefficient lam log(T/K)/K must be rejected.
"""
import numpy as np
from scipy import integrate, stats
from scipy.special import erf, gammainc, gammaincc

LAM = 2 / np.pi                 # lambda = sum_i f_i(0) E|theta_j|
Q = 2 + 4 / np.pi
E_ABS = np.sqrt(2 / np.pi)
B_REK = 8 / (3 * np.pi)         # (2/3) sum_i f_i(0) E|theta_j|^3
K_I = 4 / (3 * np.pi)           # (2/3) f_j(0) E|theta_i|^3
LAM_I = 1 / np.pi
C2 = 2 * 4 ** (1 / 3) / np.pi
U_OPT = (LAM_I / (3 * K_I)) ** (1 / 3)


def phi(x):
    return np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


def Phi(x):
    return 0.5 * (1 + erf(x / np.sqrt(2)))


# ---------- Rekab's plug-in design ----------
def rekab_MR_minus_Q(T, K):
    """Cancellation-free form of M R - Q for F = clip(y/(y+b), a, 1-a), using the exact identity
    y^2/F + b^2/(1-F) = (y+b)^2 + Pi_lo + Pi_hi and the y<->b symmetry:
        M R - Q = [E(y+b)^2 - Q] + 2 E Pi_lo + 2 delta E[1/F],
        E(y+b)^2 - Q = -(2 + 4/pi)/(K+1)   (exact),  Pi_lo = (ab-(1-a)y)_+^2 / (a(1-a))."""
    ell = 1.0 + K
    v = K / ell
    s = np.sqrt(v)
    M = T + 2.0
    delta = 1 / ell - 1 / M
    a = K / T
    h = lambda y: 2 * phi(y / s) / s

    def P(c):
        return gammainc(0.5, c * c / (2 * v))

    def inv_int(c1, c2):  # int_{c1}^{c2} h(y)/y dy  (w = log(y/s))
        val, _ = integrate.quad(lambda w: (2 / s) * phi(np.exp(w)), np.log(c1 / s), np.log(c2 / s),
                                limit=200, epsabs=0, epsrel=1e-12)
        return val

    def E_invF(b):
        lo, hi = a * b / (1 - a), (1 - a) * b / a
        return P(lo) / a + (P(hi) - P(lo)) + b * inv_int(lo, hi) + gammaincc(0.5, hi * hi / (2 * v)) / (1 - a)

    def E_Pilo(b):
        lo = a * b / (1 - a)
        val, _ = integrate.quad(lambda w: (a * b) ** 2 * (1 - w) ** 2 * h(lo * w) * lo, 0, 1,
                                epsabs=0, epsrel=1e-12)
        return val / (a * (1 - a))

    wb = lambda b: h(b)
    pts = [1e-6, 1e-3, 0.05, 0.5, 2]
    EinvF, _ = integrate.quad(lambda b: E_invF(b) * wb(b), 0, 14 * s, limit=400, epsabs=0, epsrel=1e-11, points=pts)
    EPi, _ = integrate.quad(lambda b: E_Pilo(b) * wb(b), 0, 14 * s, limit=400, epsabs=0, epsrel=1e-11, points=pts)
    return -(2 + 4 / np.pi) / (K + 1) + 2 * EPi + 2 * delta * EinvF


# ---------- hedged (optimal) second batch ----------
def hedged_parts(M, L):
    ell = 1.0 + L
    v = L / ell
    s = np.sqrt(v)
    delta = 1 / ell - 1 / M
    sd = np.sqrt(delta)
    hfold = lambda x: 2 * phi(x / s) / s
    # Delta = E A - e = E|xi| - e + E[sqrt(xi^2+delta) - |xi|]
    d1 = E_ABS * (-(1 / ell) / (s + 1))                     # E_ABS*(s-1), cancellation-free
    tmax = np.arcsinh(14 * s / sd)
    d2, _ = integrate.quad(lambda t: 0.5 * delta * (1 + np.exp(-2 * t)) * hfold(sd * np.sinh(t)),
                           0, tmax, limit=400, epsabs=0, epsrel=1e-12)
    Delta = d1 + d2
    unc = 2 * (2 * E_ABS * Delta + Delta ** 2) - 2 / M      # E(A1+A2)^2 - Q
    # floor penalty  M E Pi_1 = ((M-ell)/ell) E[(q A1 - A2)_+^2],  q = ell/(M-ell)
    q = ell / (M - ell)
    h0 = 2 * phi(0) / s / 2                                  # density of xi_2 at 0 (unfolded)

    def I(c):            # int_{|x|<=X} (c - sqrt(x^2+delta))^2 dx, X = sqrt(c^2-delta)
        if c * c <= delta:
            return 0.0
        X = np.sqrt(c * c - delta)
        return 2 * X * delta + (2 / 3) * X ** 3 - 2 * c * delta * np.arcsinh(X / sd)

    pen, _ = integrate.quad(lambda x: I(q * np.sqrt(x * x + delta)) * hfold(x), 0, 14 * s, limit=400,
                            epsabs=0, epsrel=1e-11, points=[0.05, 0.5, 2])
    pen = 2 * ((M - ell) / ell) * h0 * pen                   # two symmetric penalties
    return unc, pen


if __name__ == '__main__':
    print("=== Two batches: (R - Q/M)/s_M at L = t * M^(2/3) (log M)^(1/3), target C2 = %.6f ===" % C2)
    print("    controls: 0.8021 (K_i with 1/3), 1.6042 (uncertainty coefficient doubled)")
    for lg in [10, 20, 40, 80, 160, 300]:
        M = 10.0 ** lg
        DM = M ** (2 / 3) * np.log(M) ** (1 / 3)
        sM_M = np.log(M) ** (2 / 3) * M ** (-2 / 3)          # M * s_M
        row = []
        for t in [0.5 * U_OPT, U_OPT, 2 * U_OPT]:
            unc, pen = hedged_parts(M, t * DM)
            row.append((unc + pen) / sM_M)
        pred = [2 * (2 * LAM_I / (3 * t) + K_I * t * t) for t in [0.5 * U_OPT, U_OPT, 2 * U_OPT]]
        print(f"M=1e{lg:<4d} t=u/2,u,2u: {row[0]:.5f} {row[1]:.5f} {row[2]:.5f}   (TB2 limits {pred[0]:.4f} {pred[1]:.4f} {pred[2]:.4f})")
    print()
    print("=== Rekab's design, K = ceil(gamma log T): M R - Q vs 2 lam log(T/K)/K + B (K/T)^2 and the limit 4/(pi gamma) ===")
    for gam in [1.0, 2.0]:
        for lg in [20, 50, 100, 200, 300]:
            T = 10.0 ** lg
            K = float(np.ceil(gam * np.log(T)))
            ex = rekab_MR_minus_Q(T, K)
            main = 2 * LAM * np.log(T / K) / K + B_REK * (K / T) ** 2
            unc, pen = hedged_parts(T + 2, K)
            print(f"gamma={gam} T=1e{lg:<3d} K={K:5.0f}: MR-Q={ex:.5f}  expansion={main:.5f}  ratio={ex/main:.4f}"
                  f"  limit 4/(pi g)={4/(np.pi*gam):.5f} | C(hedged) MR-Q={unc+pen:.5f} | C(half) {main/2:.5f}")
    print()
    print("=== Rekab's design at larger pilots (both expansion terms active) ===")
    for lg, ex_ in [(12, 0.5), (24, 0.5), (24, 2 / 3), (48, 2 / 3), (96, 2 / 3)]:
        T = 10.0 ** lg
        K = float(np.ceil(T ** ex_ * (np.log(T) ** (1 / 3) if ex_ == 2 / 3 else 1)))
        ex = rekab_MR_minus_Q(T, K)
        main = 2 * LAM * np.log(T / K) / K + B_REK * (K / T) ** 2
        print(f"T=1e{lg:<3d} K=T^{ex_:.3f}{'(logT)^1/3' if ex_==2/3 else ''}: MR-Q={ex:.4e}  expansion={main:.4e}  ratio={ex/main:.4f}")
