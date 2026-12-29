"""
Confronto nella DIREZIONE DI TxGNN (per malattia, classificare 7.957 farmaci): TxGNN (indication, 1 seed) vs i nostri E1, E3, kNN, E1+kNN, E3+kNN (media dei seed 5,6).
Stesse righe, stesso filtro. IC 95% bootstrap per malattia (1.000 rip.), coerenza tra fold. Env tesi, CPU.
Richiede ours/modelli_dir_txgnn_fold{k}.npz (eval_modelli_direzione_txgnn.py) e ours/txgnn_rr_cal_fold{k}.npz con rank_txgnn_A.   Uso: python confronto_direzioni2.py
"""
import numpy as np, os
import os
DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/tesi"))
TXGNN_DIR = os.environ.get("TXGNN_DIR", os.path.expanduser("~/txgnn_work"))
CV = os.environ.get('CV', DATA_DIR + '/cv'); OUT = os.environ.get('OUT', TXGNN_DIR + '/ours'); NB = 1000
FO = [k for k in range(5) if os.path.exists(f'{OUT}/modelli_dir_txgnn_fold{k}.npz') and os.path.exists(f'{OUT}/txgnn_rr_cal_fold{k}.npz')]
print('fold disponibili:', FO)
cv = [dict(np.load(f'{CV}/fold{k}/out/cvscore_fold{k}.npz')) for k in FO]; mo = [dict(np.load(f'{OUT}/modelli_dir_txgnn_fold{k}.npz')) for k in FO]; tx = [dict(np.load(f'{OUT}/txgnn_rr_cal_fold{k}.npz')) for k in FO]
for a, b, c in zip(cv, mo, tx): assert np.array_equal(a['dis'], b['dis']) and np.array_equal(a['dis'], c['dis']) and np.array_equal(a['drug'], c['drug']) and np.array_equal(a['drug'], b['drug'])
cat = lambda L, key: np.concatenate([d[key] for d in L])
FOLD = np.concatenate([np.full(len(d['dis']), k) for k, d in zip(FO, cv)]); DIS, GRP, DEG, TOT = [cat(cv, x) for x in ('dis', 'grp', 'deg', 'tot')]
METS = {'MRR': lambda r: 1.0 / r, 'Hits@10': lambda r: (r <= 10).astype(float), 'Hits@100': lambda r: (r <= 100).astype(float)}
NAMES = {'E1': 'E1', 'E3': 'E3', 'kNN': 'solo kNN', 'E1kNN': 'E1 +kNN', 'E3kNN': 'E3 +kNN'}
R = {'TxGNN': cat(tx, 'rank_txgnn_A')}
for n, lab in NAMES.items(): R[lab] = [cat(mo, f'rank_{n}_s5'), cat(mo, f'rank_{n}_s6')]
V = {lab: {m: (f(R[lab]) if lab == 'TxGNN' else np.mean([f(r) for r in R[lab]], axis=0)) for m, f in METS.items()} for lab in R}
edges = np.quantile(np.log1p(DEG), np.linspace(0, 1, 6)); band = np.clip(np.searchsorted(edges[1:-1], np.log1p(DEG), side='right'), 0, 4)
DEFS = {'Tutte': np.ones(len(DIS), bool), 'Low56': GRP == 0, 'High56': GRP == 1, 'tot<=10': TOT <= 10, 'deg<=10': DEG <= 10}
for b in range(5): DEFS[f'B{b}'] = band == b
uniq = np.unique(DIS); inv = np.searchsorted(uniq, DIS); ND = len(uniq)
W = np.random.default_rng(5001).multinomial(ND, np.ones(ND) / ND, size=NB).astype(float)
def boot(d, m):
    S = np.bincount(inv[m], weights=d[m], minlength=ND); N = np.bincount(inv[m], minlength=ND).astype(float); den = W @ N; ok = den > 0
    return (W @ S)[ok] / den[ok]
def ci(d, m): b = boot(d, m); return np.percentile(b, 2.5), np.percentile(b, 97.5)
print(f'Righe {len(DIS)} | malattie {ND} | caso: MRR 0,0012, Hits@10 0,0013, Hits@100 0,0126')
for mt in METS:
    print(f'\n=== {mt}: media su righe [IC 95% per malattia] ===\n{"gruppo":8s} {"mal.":>5s} | ' + ' | '.join(f'{l:>19s}' for l in V))
    for g, m in DEFS.items():
        if not m.any(): continue
        cells = [f'{V[l][mt][m].mean():.3f} [{ci(V[l][mt], m)[0]:.3f},{ci(V[l][mt], m)[1]:.3f}]' for l in V]
        print(f'{g:8s} {len(np.unique(DIS[m])):5d} | ' + ' | '.join(f'{c:>19s}' for c in cells))
for lab in ('E1', 'E3', 'E1 +kNN', 'E3 +kNN'):
    for mt in METS:
        print(f'\n--- {lab} - TxGNN, {mt}: differenza [IC 95%] e fold con differenza > 0 ---')
        d = V[lab][mt] - V['TxGNN'][mt]
        for g, m in DEFS.items():
            if not m.any(): continue
            lo, hi = ci(d, m); nf = sum(1 for k in FO if (m & (FOLD == k)).any()); ps = sum(1 for k in FO if (m & (FOLD == k)).any() and d[m & (FOLD == k)].mean() > 0)
            print(f'  {g:8s} {d[m].mean():+.3f} [{lo:+.3f},{hi:+.3f}]  {ps}/{nf}')
