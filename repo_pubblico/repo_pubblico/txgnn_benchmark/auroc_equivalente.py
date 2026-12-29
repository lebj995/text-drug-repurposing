"""
Quanto sono 'buoni' i modelli nella direzione di TxGNN se li si guarda come AUROC invece che come MRR?
Per ogni coppia di test (farmaco, malattia): AUROC equivalente = quota di farmaci candidati classificati DOPO il farmaco vero = 1 - (rango - 1)/(7957 - 1)
(approssimazione: non toglie i pochi farmaci filtrati). Poi Hits@1% e Hits@5% dei farmaci (80 e 398 farmaci). Solo numpy, usa i file gia' calcolati.  Uso: python auroc_equivalente.py
"""
import numpy as np, os
import os
DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/tesi"))
TXGNN_DIR = os.environ.get("TXGNN_DIR", os.path.expanduser("~/txgnn_work"))
CV = DATA_DIR + '/cv'; OUT = TXGNN_DIR + '/ours'; ND = 7957
cv = [dict(np.load(f'{CV}/fold{k}/out/cvscore_fold{k}.npz')) for k in range(5)]
mo = [dict(np.load(f'{OUT}/modelli_dir_txgnn_fold{k}.npz')) for k in range(5)]; tx = [dict(np.load(f'{OUT}/txgnn_rr_cal_fold{k}.npz')) for k in range(5)]
cat = lambda L, key: np.concatenate([d[key] for d in L])
GRP, DEG = cat(cv, 'grp'), cat(cv, 'deg')
edges = np.quantile(np.log1p(DEG), np.linspace(0, 1, 6)); band = np.clip(np.searchsorted(edges[1:-1], np.log1p(DEG), side='right'), 0, 4)
G = {'Tutte': np.ones(len(DEG), bool), 'Low56': GRP == 0, 'High56': GRP == 1, 'B0': band == 0, 'B4': band == 4}
RK = {'TxGNN': [cat(tx, 'rank_txgnn_A')]}
for n, lab in (('E1', 'E1'), ('E3', 'E3'), ('kNN', 'solo kNN'), ('E3kNN', 'E3 +kNN')): RK[lab] = [cat(mo, f'rank_{n}_s5'), cat(mo, f'rank_{n}_s6')]
MET = {'AUROC equivalente (media)': lambda r: 1 - (r - 1) / (ND - 1), 'Hits@1% (80 farmaci)': lambda r: (r <= 80) * 1.0, 'Hits@5% (398 farmaci)': lambda r: (r <= 398) * 1.0, 'MRR': lambda r: 1 / r}
for mt, f in MET.items():
    print(f'\n=== {mt} ===\n{"modello":10s} ' + ' '.join(f'{n:>8s}' for n in G))
    for lab, L in RK.items():
        v = np.mean([f(r) for r in L], axis=0); print(f'{lab:10s} ' + ' '.join(f'{v[m].mean():8.3f}' for m in G.values()))
print('\ncaso: AUROC 0,5 | Hits@1% 0,010 | Hits@5% 0,050 | MRR 0,0012')
