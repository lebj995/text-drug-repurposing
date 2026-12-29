"""
Confronto TxGNN vs nostri E1 / E3 (stesse righe, stessi gruppi, stesso bootstrap per malattia della tabella del cap. 5). Solo numpy, CPU.
Nostri modelli = SINGOLO seed (media su seed 0,1,2 delle MRR per seed), sola rete e rete + kNN (lambda 0,25 fisso).  Uso: python confronto_txgnn.py
"""
import numpy as np, os
import os
DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/tesi"))
TXGNN_DIR = os.environ.get("TXGNN_DIR", os.path.expanduser("~/txgnn_work"))
CV = DATA_DIR + '/cv'; OUT = TXGNN_DIR + '/ours'
NB = 1000
cv = [dict(np.load(f'{CV}/fold{k}/out/cvscore_fold{k}.npz')) for k in range(5)]
tx = [dict(np.load(f'{OUT}/txgnn_rr_fold{k}.npz')) for k in range(5)]
for k in range(5): assert np.array_equal(cv[k]['drug'], tx[k]['drug']) and np.array_equal(cv[k]['dis'], tx[k]['dis'])
cat = lambda L, key: np.concatenate([d[key] for d in L])
FOLD = np.concatenate([np.full(len(d['dis']), k) for k, d in enumerate(cv)])
DIS, TOT, GRP, DEG = [cat(cv, x) for x in ('dis', 'tot', 'grp', 'deg')]
seedmean = lambda tag, kind: np.mean([cat(cv, f'{tag}_s{s}_{kind}_rr') for s in range(3)], axis=0)
MODELS = {'E1 rete': seedmean('E1', 'gnn'), 'E3 rete': seedmean('E3', 'gnn'),
          'E1 +kNN': seedmean('E1', 'ens025'), 'E3 +kNN': seedmean('E3', 'ens025'),
          'TxGNN (ind)': cat(tx, 'rr_ind'), 'TxGNN (off-label)': cat(tx, 'rr_off'), 'TxGNN (media)': cat(tx, 'rr_avg')}
# gruppi: identici a TABELLE_CAP5.py
edges = np.quantile(np.log1p(DEG), np.linspace(0, 1, 6)); band = np.clip(np.searchsorted(edges[1:-1], np.log1p(DEG), side='right'), 0, 4)
LOW, HIGH = 'Low<=5conn', 'High>5conn'
DEFS = {LOW: DEG <= 10, HIGH: DEG > 10, 'deg<=4': DEG <= 4}
for b in range(5): DEFS[f'B{b}'] = band == b
DEFS.update({'Low56': GRP == 0, 'High56': GRP == 1, 'tot<=10': TOT <= 10, 'Tutte': np.ones(len(DIS), bool)})
uniq = np.unique(DIS); inv = np.searchsorted(uniq, DIS); ND = len(uniq)
rng = np.random.default_rng(5001); W = rng.multinomial(ND, np.ones(ND) / ND, size=NB).astype(float)
def boot(d, m):
    S = np.bincount(inv[m], weights=d[m], minlength=ND); N = np.bincount(inv[m], minlength=ND).astype(float); den = W @ N; ok = den > 0
    return (W @ S)[ok] / den[ok]
def ci(d, m):
    b = boot(d, m); return np.percentile(b, 2.5), np.percentile(b, 97.5)

print(f'Righe {len(DIS)} | malattie {ND}')
print('\n=== MRR per gruppo (media su righe; IC 95% bootstrap per malattia) ===')
print(f"{'gruppo':11s} {'mal.':>5s} {'righe':>6s} | " + ' | '.join(f'{n:>22s}' for n in MODELS))
for g, m in DEFS.items():
    if m.sum() == 0: continue
    cells = []
    for n, r in MODELS.items():
        lo, hi = ci(r, m); cells.append(f'{r[m].mean():.3f} [{lo:.3f},{hi:.3f}]')
    print(f'{g:11s} {len(np.unique(DIS[m])):5d} {int(m.sum()):6d} | ' + ' | '.join(f'{c:>22s}' for c in cells))
print('\n=== Differenze TxGNN (ind) - nostro modello; IC 95% per malattia; coerenza = fold con differenza > 0 ===')
for other in ('E1 rete', 'E3 rete', 'E3 +kNN'):
    print(f'\n-- TxGNN (ind) - {other} --')
    d = MODELS['TxGNN (ind)'] - MODELS[other]
    for g, m in DEFS.items():
        if m.sum() == 0: continue
        lo, hi = ci(d, m)
        pos = sum(1 for k in range(5) if (m & (FOLD == k)).any() and d[m & (FOLD == k)].mean() > 0)
        nf = sum(1 for k in range(5) if (m & (FOLD == k)).any())
        print(f'  {g:11s} diff {d[m].mean():+.4f} [{lo:+.4f},{hi:+.4f}]  fold>0: {pos}/{nf}')
