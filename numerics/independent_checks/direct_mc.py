"""Independent check of the main simulation: plain Monte Carlo with actual observation streams.

Independent of the conditional score of Lemma 2.2 used by the main simulation, its virtual-endpoint control variate,
Sobol nets and importance sampling. Reuses only the decision functions in ../designs.py (stage/safe/final/lookup),
which decide from current posterior means and precisions only.
Risk per path = E[(θ1θ2 − m1 m2)^2 | data] = m1²/p2 + m2²/p1 + 1/(p1 p2) (standard normal priors, unit noise),
with precision = draws + 1 and p1 + p2 = M. Common θ and observation streams across policies (paired SE).
Also reports raw squared error (θ1θ2 − m1m2)² for P4 as a check of the Rao–Blackwell formula.
Failing control: P4 with the final split given to the arms in swapped order must be much worse.
"""
import sys, json, math, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from numba import njit
from designs import stage, safe, final
from bellman import lookup

Q = 2 + 4 / math.pi

@njit
def pm(cs, theta, p):
    # posterior mean at precision p: sum of first p-1 observations / p
    n = p - 1
    return (n * theta + cs[n]) / p if n > 0 else 0.0

@njit
def risk(m1, m2, p1, p2):
    return m1 * m1 / p2 + m2 * m2 / p1 + 1.0 / (p1 * p2)

@njit
def run(M, N, seed, d3, d4, l3, nodes, actions, L2):
    np.random.seed(seed)
    out = np.empty((N, 7))
    cs1 = np.zeros(M); cs2 = np.zeros(M)
    for i in range(N):
        t1 = np.random.standard_normal(); t2 = np.random.standard_normal()
        s1 = 0.0; s2 = 0.0
        for k in range(1, M):
            s1 += np.random.standard_normal(); s2 += np.random.standard_normal()
            cs1[k] = s1; cs2[k] = s2
        # --- P3 / P4 (opt=False, as in the main table)
        for col, kind, d in ((0, 3, d3), (1, 4, d4)):
            l = int(d[0])
            x = abs(pm(cs1, t1, l)); y = abs(pm(cs2, t2, l))
            q, r, small = stage(M, kind, d, l, x, y)
            x = abs(pm(cs1, t1, q)); y = abs(pm(cs2, t2, r))
            if kind == 4 and not small:
                s, t = safe(x, y, q, r, M, d[4])
                q, r = s, t
                x = abs(pm(cs1, t1, q)); y = abs(pm(cs2, t2, r))
            p = final(M, q, r, x, y, False)
            m1 = pm(cs1, t1, p); m2 = pm(cs2, t2, M - p)
            out[i, col] = risk(m1, m2, p, M - p)
            if kind == 4:
                out[i, 5] = (t1 * t2 - m1 * m2) ** 2
                # failing control: give arm 1 the share meant for arm 2
                pc = min(max(M - p, q), M - r)
                out[i, 6] = risk(pm(cs1, t1, pc), pm(cs2, t2, M - pc), pc, M - pc)
        # --- D3 (lookup table second batch, integer-optimal last batch)
        x = abs(pm(cs1, t1, l3)); y = abs(pm(cs2, t2, l3))
        q, r = lookup(M, x, y, nodes, actions)
        x = abs(pm(cs1, t1, q)); y = abs(pm(cs2, t2, r))
        p = final(M, q, r, x, y, True)
        out[i, 2] = risk(pm(cs1, t1, p), pm(cs2, t2, M - p), p, M - p)
        # --- two batches, equal pilot precision L2, integer-optimal last batch
        x = abs(pm(cs1, t1, L2)); y = abs(pm(cs2, t2, L2))
        p = final(M, L2, L2, x, y, True)
        out[i, 3] = risk(pm(cs1, t1, p), pm(cs2, t2, M - p), p, M - p)
        # --- one batch (equal split): exact value known
        h = M // 2
        out[i, 4] = risk(pm(cs1, t1, h), pm(cs2, t2, M - h), h, M - h)
    return out

def main(M, N, reps):
    root = Path(__file__).resolve().parents[1] / 'raw'
    d3 = np.array(json.load(open(root / f'fit_P3_{M}.json'))['d'])
    d4 = np.array(json.load(open(root / f'fit_P4_{M}.json'))['d'])
    tab = np.load(root / f'table_{M}.npz')
    l3 = int(tab['l']); tw = json.load(open(root / f'two_{M}.json'))
    assert tw['l'] == tw['r']; L2 = int(tw['l'])   # pilot precision (draws + 1)
    names = ['P3', 'P4', 'D3', 'two', 'one', 'P4_rawsq', 'P4_swapctl']
    acc = []
    t0 = time.time()
    for r in range(reps):
        acc.append(run(M, N, 9100000 + 1000 * M + r, d3, d4, l3, tab['nodes'], tab['actions'], L2).mean(0))
    A = M * M * np.array(acc) - M * Q   # S-units per replicate (replicate means)
    mean = A.mean(0); se = A.std(0, ddof=1) / math.sqrt(reps)
    res = dict(M=M, N_per_rep=N, reps=reps, pilot_D3=l3, pilot_two_precision=L2, d3=d3.tolist(), d4=d4.tolist(),
               S={k: [float(mean[j]), float(se[j])] for j, k in enumerate(names)},
               one_batch_exact_S=float(M * M * (4 / M - 4 / M**2) - M * Q) if M % 2 == 0 else None,
               seconds=time.time() - t0)
    for a, b in (('D3', 'P4'), ('P3', 'P4'), ('two', 'D3')):
        dd = A[:, names.index(a)] - A[:, names.index(b)]
        res[f'diff_{a}_minus_{b}'] = [float(dd.mean()), float(dd.std(ddof=1) / math.sqrt(reps))]
    # control variate: one-batch exact value (common θ and streams)
    ex = res['one_batch_exact_S']
    for j, k in enumerate(names):
        dd = A[:, j] - A[:, names.index('one')]
        res.setdefault('S_via_one_batch_control', {})[k] = [float(dd.mean() + ex), float(dd.std(ddof=1) / math.sqrt(reps))]
    print(json.dumps(res, indent=1))

if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
