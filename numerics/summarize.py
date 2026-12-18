"""Aggregate independent randomized nets, preserving the pairing through every comparison."""
import math,json,itertools
from pathlib import Path
import numpy as np
from two import ROOT,MS,Q
from validate import LABELS,params

HERE=Path(__file__).resolve().parent
names=['1','2','P3','C3','P3b','D3','P4','C4','P4b','Seq']

def load(M,prefix):
    return json.loads((ROOT/f'{prefix}_{M}.json').read_text())

def series(M,prefix,n):
    rows=sorted(map(json.loads,(ROOT/f'{prefix}_{M}.jsonl').read_text().splitlines()),key=lambda x:x['rep'])
    assert len(rows)==n and all(r['rep']==i and r['M']==M for i,r in enumerate(rows))
    return {k:np.array([r[k] for r in rows]) for k in rows[0]}

def se(a):
    return np.std(a,ddof=1)/math.sqrt(len(a)) if np.ptp(a)>0 else 0.

def zscore(a,target=0):
    return (a.mean()-target)/se(a)

def scores(M):
    V=series(M,'valid',48)
    P=series(M,'plain',16)
    S=series(M,'seq',48)
    A=series(M,'stack',48)
    two=load(M,'two')
    assert np.array_equal(V['seed'],A['seed']) and np.array_equal(V['seed'],S['seed'])
    T={k:V[k] for k in [*LABELS,'D3']}
    T.update({'1':np.full(48,two['one_score']),'2':np.full(48,two['S']),'Seq':A['S']})
    tests=dict(Q=zscore(V['Q'],Q),norm=zscore(V['norm'],1),var=zscore(V['var_increment'],1),
               MC2=zscore(V['MC2'],two['S']),stack_Q=zscore(A['Q'],Q),stack_norm=zscore(A['norm'],1),
               seq_diff=zscore(S['S']-A['S']))
    for k in [*LABELS,'MC2']:
        tests['control_'+k]=zscore(V[k]-V[k+'_raw'])
    for k in [*LABELS,'MC2','D3']:
        tests['plain_'+k]=(P[k].mean()-V[k].mean())/math.hypot(se(V[k]),se(P[k]))
    assert max(map(abs,tests.values()))<5,tests
    assert abs(zscore(V['wrong_Q'],Q))>10 and abs(zscore(A['wrong_Q'],Q))>10
    assert se(V['D3']-V['D3'])==0 and math.hypot(se(V['D3']),se(V['D3']))>0
    return T,V,S,A,tests

def compare(M,x,y):
    d=x-y
    denom=M*Q+x.mean()
    ratio=d.mean()/denom
    return [d.mean(),se(d),d.mean()/M**2,se(d)/M**2,100*d.mean()/(M*Q),
            100*ratio,100*se(d-ratio*x)/denom]

def texcell(a):
    digits=1-math.floor(math.log10(se(a)))
    return f'${a.mean():.{digits}f}({round(se(a)*10**digits)})$'

def export():
    out=['# Finite risks and all paired differences','',
         'See the [repository README](../README.md) for definitions. Relative columns are percentages. A positive A−B favors B.',
         'SEs are across 48 randomized nets, not across individual paths. Zero SE denotes deterministic calculation.',
         'The last column uses a paired delta method. The two-batch quadrature replaces its noisy net estimate.','']
    diag=['# Numerical diagnostics','',
          'Standardized discrepancies, in units of the corresponding SE. `control` compares virtual and unadjusted scores; '
          '`plain` compares 16 unweighted nets with the main nets. `seq_diff` compares predictive to tilted raw-stack simulation.','']
    tab=[r'\begin{table}[t]',r'\centering\footnotesize',r'\setlength{\tabcolsep}{3pt}',
         r'\caption{Feedback and Bayes risk under independent standard normal priors. The five design columns give '
         r'$S=M^2(R-Q/M)$; parentheses give one simulation standard error in the last digits. '
         r'$\Delta=S_{\mathrm{D3}}-S_{\mathrm{P4}}$ is paired; the gain is $100(R_{\mathrm{D3}}-R_{\mathrm{P4}})/R_{\mathrm{D3}}$, in percent.}',
         r'\label{tab:finite-rounds}',r'\begin{tabular}{@{}rrrrrrrr@{}}',r'\toprule',
         r'$M$ & Two & P3 & D3 & P4 & Sequential & $\Delta$ & Gain (\%) \\',r'\midrule']
    for M in MS:
        T,V,S,A,tests=scores(M)
        print('\n',M,'diagnostic',max(tests.items(),key=lambda kv:abs(kv[1])))
        out.extend([f'## M = {M}','', '|Design|R|SE(R)|S|SE(S)|100 R/(Q/M)|100 (R−Q/M)/(Q/M)|',
                    '|:--|--:|--:|--:|--:|--:|--:|'])
        for k in names:
            x=T[k]
            a=x.mean()
            row=f'|{k}|{(Q+a/M)/M:.12g}|{se(x)/M**2:.4g}|{a:.9f}|{se(x):.6g}|{100+100*a/(M*Q):.9f}|{100*a/(M*Q):.9f}|'
            out.append(row)
            if k in ['2','P3','D3','P4','Seq']:
                print(row)
        out.extend(['','|A|B|ΔS|SE(ΔS)|ΔR|SE(ΔR)|100 ΔR/(Q/M)|100 ΔR/R_A|SE(last)|',
                    '|:--|:--|--:|--:|--:|--:|--:|--:|--:|'])
        for k,j in itertools.combinations(names,2):
            d=compare(M,T[k],T[j])
            out.append(f'|{k}|{j}|'+ '|'.join(f'{v:.8g}' for v in d)+'|')
        out.append('')
        d=compare(M,T['D3'],T['P4'])
        print('gap',d,'two -> D3',compare(M,T['2'],T['D3'])[5],'P4 -> Seq',compare(M,T['P4'],T['Seq'])[5])
        tab.append(' & '.join([f'$10^{int(math.log10(M))}$',f"{T['2'].mean():.3f}",
                               *(texcell(T[k]) for k in ['P3','D3','P4','Seq']),
                               texcell(T['D3']-T['P4']),f'{d[5]:.3g}'])+r' \\')
        diag.extend([f'## M = {M}','',
             f"Q = {V['Q'].mean():.8f} (SE {se(V['Q']):.3g}); omitting its cross term gives {V['wrong_Q'].mean():.7f}.",
             f"Two-batch net estimate: {V['MC2'].mean():.7f} (SE {se(V['MC2']):.4g}).",
             f"Seq predictive: {S['S'].mean():.7f} ({se(S['S']):.4g}); tilted stacks: {A['S'].mean():.7f} ({se(A['S']):.4g}); ignoring weights: {A['wrong_no_weight'].mean():.7f}.",
             f"P4, probability of four nonempty batches: {V['P4_four'].mean():.8f} ({se(V['P4_four']):.3g}).",
             '', '|Comparison|Standardized discrepancy|','|:--|--:|',*(f'|{k}|{v:.3f}|' for k,v in tests.items()),'',
             '|Policy|Pilot precision|z|c|H (precision)|K or second z|','|:--|--:|--:|--:|--:|--:|'])
        for k,row in params(M).items():
            if k!='MC2':
                diag.append(f'|{k}|'+ '|'.join(f'{a:g}' for a in row)+'|')
        diag.append('')
    tab+= [r'\bottomrule',r'\end{tabular}',r'\par\smallskip',r'\begin{minipage}{.98\linewidth}\footnotesize',
           r'Two uses numerical integration and integer optimization. P3 and P4 use tuned safety margins and clipped '
           r'plug-in allocations. D3 interpolates a numerically optimized second decision and takes the '
           r'conditionally optimal integer last batch. The sequential rule adjusts the one-step priority for uncertainty. '
           r'These are risks of specified procedures, not computed optima over all adaptive designs. '
           r'Simulation errors use 48 independent randomizations after tuning.',
           r'\end{minipage}',r'\end{table}']
    for name,lines in [('comparisons.md',out),('diagnostics.md',diag),('table.tex',tab)]:
        (HERE/name).write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    export()
