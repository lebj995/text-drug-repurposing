"""
Confronto SIMMETRICO nella direzione di TxGNN (per malattia, classificare i farmaci): E1 (seed 5,6; senza testo) vs TxGNN (indication).
Stesse righe, stesso filtro, stessi farmaci (7.957). Bootstrap per malattia (1.000 ripetizioni), coerenza tra fold.  Env tesi, solo CPU.
Richiede ours/e1_direzioni_fold{k}.npz (eval_E1_direzioni.py) e ours/txgnn_rr_cal_fold{k}.npz con la chiave rank_txgnn_A (eval_txgnn_cal.py aggiornato).
Uso: python confronto_direzioni.py
"""
import numpy as np, os
import os
DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/tesi"))
TXGNN_DIR = os.environ.get("TXGNN_DIR", os.path.expanduser("~/txgnn_work"))
CV = os.environ.get('CV', DATA_DIR + '/cv'); OUT = os.environ.get('OUT', TXGNN_DIR + '/ours'); NB = 1000
FO = [k for k in range(5) if os.path.exists(f'{OUT}/e1_direzioni_fold{k}.npz') and os.path.exists(f'{OUT}/txgnn_rr_cal_fold{k}.npz')]
print('fold disponibili:', FO)
cv = [dict(np.load(f'{CV}/fold{k}/out/cvscore_fold{k}.npz')) for k in FO]
e1 = [dict(np.load(f'{OUT}/e1_direzioni_fold{k}.npz')) for k in FO]; tx = [dict(np.load(f'{OUT}/txgnn_rr_cal_fold{k}.npz')) for k in FO]
for a, b, c in zip(cv, e1, tx): assert np.array_equal(a['dis'], b['dis']) and np.array_equal(a['dis'], c['dis']) and np.array_equal(a['drug'], c['drug'])
cat = lambda L, key: np.concatenate([d[key] for d in L])
FOLD = np.concatenate([np.full(len(d['dis']), k) for k, d in zip(FO, cv)])
DIS, GRP, DEG, TOT = [cat(cv, x) for x in ('dis', 'grp', 'deg', 'tot')]
R_E1 = [cat(e1, 'rank_txgnn_s5'), cat(e1, 'rank_txgnn_s6')]; R_TX = cat(tx, 'rank_txgnn_A')
edges = np.quantile(np.log1p(DEG), np.linspace(0, 1, 6)); band = np.clip(np.searchsorted(edges[1:-1], np.log1p(DEG), side='right'), 0, 4)
DEFS = {'Tutte': np.ones(len(DIS), bool), 'Low56': GRP == 0, 'High56': GRP == 1, 'tot<=10': TOT <= 10, 'deg<=10': DEG <= 10}
for b in range(5): DEFS[f'B{b}'] = band == b
uniq = np.unique(DIS); inv = np.searchsorted(uniq, DIS); ND = len(uniq)
W = np.random.default_rng(5001).multinomial(ND, np.ones(ND) / ND, size=NB).astype(float)
def boot(d, m):
    S = np.bincount(inv[m], weights=d[m], minlength=ND); N = np.bincount(inv[m], minlength=ND).astype(float); den = W @ N; ok = den > 0
    return (W @ S)[ok] / den[ok]
def ci(d, m): b = boot(d, m); return np.percentile(b, 2.5), np.percentile(b, 97.5)
METS = {'MRR': lambda r: 1.0 / r, 'Hits@10': lambda r: (r <= 10).astype(float), 'Hits@100': lambda r: (r <= 100).astype(float)}
M_E1 = {n: np.mean([f(r) for r in R_E1], axis=0) for n, f in METS.items()}; M_TX = {n: f(R_TX) for n, f in METS.items()}
print(f'Righe {len(DIS)} | malattie {ND} | farmaci candidati 7957 (caso: MRR 0,0012, Hits@10 0,0013, Hits@100 0,0126)')
for n in METS:
    print(f'\n=== {n} (media su righe; IC 95% bootstrap per malattia) ===\n{"gruppo":9s} {"mal.":>5s} {"E1 (seed 5,6)":>22s} {"TxGNN":>22s} {"differenza E1-TxGNN":>30s}  fold>0')
    for g, m in DEFS.items():
        if not m.any(): continue
        a, b = M_E1[n], M_TX[n]; d = a - b; la, ha = ci(a, m); lb, hb = ci(b, m); ld, hd = ci(d, m)
        nf = sum(1 for k in FO if (m & (FOLD == k)).any()); ps = sum(1 for k in FO if (m & (FOLD == k)).any() and d[m & (FOLD == k)].mean() > 0)
        print(f'{g:9s} {len(np.unique(DIS[m])):5d} {a[m].mean():.3f} [{la:.3f},{ha:.3f}]  {b[m].mean():.3f} [{lb:.3f},{hb:.3f}]  {d[m].mean():+.3f} [{ld:+.3f},{hd:+.3f}]  {ps}/{nf}')
print('\nrango mediano per fold (E1 seed 5 / seed 6 / TxGNN):')
for k in FO: m = FOLD == k; print(f'  fold {k}: {np.median(R_E1[0][m]):.0f} / {np.median(R_E1[1][m]):.0f} / {np.median(R_TX[m]):.0f}')
