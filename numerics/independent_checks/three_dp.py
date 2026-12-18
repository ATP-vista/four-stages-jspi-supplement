"""Independent dynamic program for the best THREE-batch design at small M.

Batch 1: pilot precisions (l1, l2). Review 1: choose integer second-batch targets (s1, s2), s_i >= l_i,
s1 + s2 <= M, exhaustively, as a function of the pilot means. Review 2: the last split p1 + p2 = M,
p_i >= s_i, relaxed to real p1 and minimised exactly (stationary points of a quadratic plus endpoints).
Relaxing the last split can only lower the value, so up to quadrature error this is a LOWER bound for every
three-batch design with that pilot. Expectations by Gauss–Hermite quadrature; convergence is checked by
changing the node counts. Units S = M^2 (R − Q/M).
Failing control: forbid the second batch (s = l), which must reproduce the two-batch value and be worse.
"""
import sys, math, json, time
import numpy as np
from numba import njit, prange
from numpy.polynomial.hermite_e import hermegauss

Q = 2 + 4 / math.pi

@njit
def F(A1, A2, p, M):
    return (A1 * p + A2 * (M - p) - 1.0) / (p * (M - p))

@njit
def V3(y1, y2, s1, s2, M):
    A1 = y1 * y1 + 1.0 / s1; A2 = y2 * y2 + 1.0 / s2
    lo = float(s1); hi = float(M - s2)
    best = min(F(A1, A2, lo, M), F(A1, A2, hi, M))
    a = A1 - A2; b = 2.0 * M * A2 - 2.0; c = M - A2 * M * M
    if abs(a) < 1e-14:
        if b != 0.0:
            r = -c / b
            if lo < r < hi: best = min(best, F(A1, A2, r, M))
    else:
        disc = b * b - 4 * a * c
        if disc >= 0:
            sq = math.sqrt(disc)
            for r in ((-b + sq) / (2 * a), (-b - sq) / (2 * a)):
                if lo < r < hi: best = min(best, F(A1, A2, r, M))
    return best

@njit(parallel=True)
def pilot_value(M, l1, l2, ox, ow, ix, iw, allow_second):
    n = len(ox)
    vals = np.zeros((n, n))
    sd1 = math.sqrt(1 - 1 / l1); sd2 = math.sqrt(1 - 1 / l2)
    for ij in prange(n * n):
        i = ij // n; j = ij % n
        x1 = sd1 * ox[i]; x2 = sd2 * ox[j]
        best = 1e300
        s1max = M - l2 if allow_second else l1
        for s1 in range(l1, s1max + 1):
            s2max = M - s1 if allow_second else l2
            for s2 in range(l2, s2max + 1):
                if s1 + s2 > M: continue
                if s1 + s2 == M and not (s1 == l1 and s2 == l2) and False: pass
                t1 = math.sqrt(max(1 / l1 - 1 / s1, 0.0)); t2 = math.sqrt(max(1 / l2 - 1 / s2, 0.0))
                e = 0.0
                for a in range(len(ix)):
                    y1 = x1 + t1 * ix[a]
                    for b in range(len(ix)):
                        e += iw[a] * iw[b] * V3(y1, x2 + t2 * ix[b], s1, s2, M)
                if e < best: best = e
        vals[i, j] = best
    tot = 0.0
    for i in range(n):
        for j in range(n):
            tot += ow[i] * ow[j] * vals[i, j]
    return M * M * tot - M * Q

def nodes(k):
    x, w = hermegauss(k)
    return x, w / w.sum()

if __name__ == '__main__':
    M = int(sys.argv[1]); no = int(sys.argv[2]); ni = int(sys.argv[3])
    pilots = [tuple(map(int, s.split(','))) for s in sys.argv[4:]]
    ox, ow = nodes(no); ix, iw = nodes(ni)
    for (l1, l2) in pilots:
        t = time.time()
        v = pilot_value(M, l1, l2, ox, ow, ix, iw, True)
        ctl = pilot_value(M, l1, l2, ox, ow, ix, iw, False)
        print(json.dumps(dict(M=M, outer=no, inner=ni, pilot=[l1, l2], S_three_lower=v,
                              S_control_no_second_batch=ctl, seconds=round(time.time() - t, 1))), flush=True)
