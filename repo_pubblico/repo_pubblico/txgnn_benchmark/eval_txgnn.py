"""
Calcola il NOSTRO MRR filtrato (stesse righe, stesse candidate, stesso filtro, pareggi a rango medio) con i punteggi di TxGNN.
Da lanciare nell'ambiente `tesi` (ha torch 2.x per leggere graph_data.pt). Uso:  python eval_txgnn.py [fold ...]
Per ogni fold k legge  ours/run_fold{k}/vectors_fold{k}.npz  e scrive  ours/txgnn_rr_fold{k}.npz
Punteggi: indication (primario), off-label, e media delle due sigmoidi (secondari).
"""
import os, sys, json, pickle
import numpy as np, pandas as pd, torch

import os
DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/tesi"))
TXGNN_DIR = os.environ.get("TXGNN_DIR", os.path.expanduser("~/txgnn_work"))
OUT = TXGNN_DIR + '/ours'; CK = DATA_DIR + '/checkpoint_v4'; CV = DATA_DIR + '/cv'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
folds = [int(x) for x in sys.argv[1:]] or [0, 1, 2, 3, 4]

maps = pickle.load(open(f'{OUT}/maps.pkl', 'rb'))
node_map = {int(k): v for k, v in maps['node_map'].items()}        # node_index originale -> id locale
loc2orig = {v: k for k, v in node_map.items()}
dis_o2i, drug_o2i = maps['dis_o2i'], maps['drug_o2i']
ds = pd.read_csv(f'{CK}/primekg_mondo_disease_dataset.csv')
CAND = np.array([node_map[i] for i in ds['node_index'] if i in node_map])      # 15.813 candidate (id locali)
POS_OF = {int(l): i for i, l in enumerate(CAND)}
cand_idx = np.array([dis_o2i[loc2orig[int(l)]] for l in CAND])                  # idx TxGNN delle candidate
print('candidate:', len(CAND), flush=True)

def rr_from(S, M, T, chunk=1024):                                              # identica alla nostra
    P = S.shape[0]; out = torch.empty(P, device=S.device)
    for s0 in range(0, P, chunk):
        sl = slice(s0, min(P, s0 + chunk))
        X = S[sl].masked_fill(~M[sl], -1e9)
        tgt = X.gather(1, T[sl].unsqueeze(1)); gt = (X > tgt).sum(1); eq = (X == tgt).sum(1) - 1
        out[sl] = 1.0 / (1 + gt + eq / 2.0)
    return out.cpu().numpy()

for k in folds:
    vp = f'{OUT}/run_fold{k}/vectors_fold{k}.npz'
    if not os.path.exists(vp): print(f'[fold {k}] vettori non ancora pronti, salto'); continue
    d = np.load(f'{CV}/fold{k}/out/cvscore_fold{k}.npz')
    drug_loc, dis_loc = d['drug'], d['dis']
    g = torch.load(f'{CV}/fold{k}/graph_data.pt', weights_only=False)
    ptr, pte = np.asarray(g['pos_train_local']), np.asarray(g['pos_test_local'])
    assert np.array_equal(pte[0], drug_loc) and np.array_equal(pte[1], dis_loc), 'le righe del cvscore non coincidono con pos_test_local'
    allpos = np.concatenate([ptr, pte], axis=1); known = {}
    for i in range(allpos.shape[1]): known.setdefault(int(allpos[0, i]), set()).add(int(allpos[1, i]))
    P, C = len(drug_loc), len(CAND)
    M = torch.ones(P, C, dtype=torch.bool, device=dev)
    for i, (dr, di) in enumerate(zip(drug_loc, dis_loc)):
        idx = [POS_OF[o] for o in known.get(int(dr), ()) if o != int(di) and o in POS_OF]
        if idx: M[i, torch.tensor(idx, device=dev)] = False
    T = torch.tensor([POS_OF[int(x)] for x in dis_loc], device=dev)
    drug_idx = np.array([drug_o2i[loc2orig[int(x)]] for x in drug_loc])
    v = np.load(vp)
    Dr = torch.tensor(v['drug_vec'], device=dev)[drug_idx]                      # (P,100)
    Zi = Dr @ torch.tensor(v['dis_vec_indication'], device=dev)[cand_idx].T     # (P,C)
    Zo = Dr @ torch.tensor(v['dis_vec_off-label'], device=dev)[cand_idx].T
    res = dict(drug=drug_loc, dis=dis_loc,
               rr_ind=rr_from(Zi, M, T), rr_off=rr_from(Zo, M, T),
               rr_avg=rr_from(torch.sigmoid(Zi) + torch.sigmoid(Zo), M, T))
    np.savez(f'{OUT}/txgnn_rr_fold{k}.npz', **res)
    grp = d['grp']
    print(f"[fold {k}] righe {P} | MRR ind {res['rr_ind'].mean():.4f} (Low56 {res['rr_ind'][grp==0].mean():.4f} / High56 {res['rr_ind'][grp==1].mean():.4f})"
          f" | off {res['rr_off'].mean():.4f} | avg {res['rr_avg'].mean():.4f}"
          f" | nostro E3 solo rete (media seed 0-2) {np.mean([d[f'E3_s{s}_gnn_rr'].mean() for s in range(3)]):.4f}", flush=True)
