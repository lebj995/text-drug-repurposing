"""
Diagnosi e variante CALIBRATA del confronto con TxGNN. Env `tesi`. Uso:  python eval_txgnn_cal.py [fold ...]
(A) DIREZIONE DI TxGNN: per ogni coppia di test (farmaco, malattia) classifica i FARMACI per quella malattia (tutti i farmaci del grafo,
    filtrato: si tolgono gli altri farmaci noti della malattia). MRR e Hits@10 contro il caso. Serve a capire se i vettori di TxGNN funzionano.
(B) NOSTRA DIREZIONE con punteggio CALIBRATO per malattia: ogni malattia viene standardizzata sui suoi punteggi verso tutti i farmaci
    (z-score per malattia, nessuna etichetta usata); poi si classificano le malattie per farmaco come nel nostro protocollo (stesse maschere).
    Scrive ours/txgnn_rr_cal_fold{k}.npz  (rr_ind_cal, rr_off_cal, rr_avg_cal).
"""
import os, sys, pickle
import numpy as np, pandas as pd, torch
import os
DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/tesi"))
TXGNN_DIR = os.environ.get("TXGNN_DIR", os.path.expanduser("~/txgnn_work"))
OUT = os.environ.get('OUT', TXGNN_DIR + '/ours'); CK = os.environ.get('CK', DATA_DIR + '/checkpoint_v4'); CV = os.environ.get('CV', DATA_DIR + '/cv')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
folds = [int(x) for x in sys.argv[1:]] or [0, 1, 2, 3, 4]
maps = pickle.load(open(f'{OUT}/maps.pkl', 'rb'))
node_map = {int(k): v for k, v in maps['node_map'].items()}; loc2orig = {v: k for k, v in node_map.items()}
dis_o2i, drug_o2i = maps['dis_o2i'], maps['drug_o2i']
ds = pd.read_csv(f'{CK}/primekg_mondo_disease_dataset.csv')
CAND = np.array([node_map[i] for i in ds['node_index'] if i in node_map]); POS_OF = {int(l): i for i, l in enumerate(CAND)}
cand_idx = np.array([dis_o2i[loc2orig[int(l)]] for l in CAND])

def rr_from(S, M, T, chunk=1024):
    P = S.shape[0]; out = torch.empty(P, device=S.device)
    for s0 in range(0, P, chunk):
        sl = slice(s0, min(P, s0 + chunk)); X = S[sl].masked_fill(~M[sl], -1e9)
        tgt = X.gather(1, T[sl].unsqueeze(1)); gt = (X > tgt).sum(1); eq = (X == tgt).sum(1) - 1
        out[sl] = 1.0 / (1 + gt + eq / 2.0)
    return out.cpu().numpy()
def rank_from(S, M, T, chunk=1024):   # rango (1 = migliore), pareggi a rango medio
    P = S.shape[0]; out = torch.empty(P, device=S.device)
    for s0 in range(0, P, chunk):
        sl = slice(s0, min(P, s0 + chunk)); X = S[sl].masked_fill(~M[sl], -1e9)
        tgt = X.gather(1, T[sl].unsqueeze(1)); out[sl] = 1 + (X > tgt).sum(1) + ((X == tgt).sum(1) - 1) / 2.0
    return out
def zscore_dis(Sdd):                   # Sdd: (n_dis, n_drug) -> z-score per riga (malattia)
    return (Sdd - Sdd.mean(1, keepdim=True)) / (Sdd.std(1, keepdim=True) + 1e-9)

for k in folds:
    vp = f'{OUT}/run_fold{k}/vectors_fold{k}.npz'
    if not os.path.exists(vp): print(f'[fold {k}] vettori non pronti, salto'); continue
    d = np.load(f'{CV}/fold{k}/out/cvscore_fold{k}.npz'); drug_loc, dis_loc = d['drug'], d['dis']
    g = torch.load(f'{CV}/fold{k}/graph_data.pt', weights_only=False)
    ptr, pte = np.asarray(g['pos_train_local']), np.asarray(g['pos_test_local'])
    allpos = np.concatenate([ptr, pte], axis=1); known_drug = {}; known_dis = {}
    for i in range(allpos.shape[1]):
        known_drug.setdefault(int(allpos[0, i]), set()).add(int(allpos[1, i])); known_dis.setdefault(int(allpos[1, i]), set()).add(int(allpos[0, i]))
    v = np.load(vp); DV = torch.tensor(v['drug_vec'], device=dev); NDR = DV.shape[0]
    drug_idx = np.array([drug_o2i[loc2orig[int(x)]] for x in drug_loc]); dis_idx = np.array([dis_o2i[loc2orig[int(x)]] for x in dis_loc])
    P = len(drug_loc); out = {'drug': drug_loc, 'dis': dis_loc}
    # (A) direzione TxGNN: classifica i farmaci per malattia
    Si = torch.tensor(v['dis_vec_indication'], device=dev)[dis_idx] @ DV.T          # (P, NDR)
    MA = torch.ones(P, NDR, dtype=torch.bool, device=dev)
    for i, (dr, di) in enumerate(zip(drug_loc, dis_loc)):
        idx = [drug_o2i[loc2orig[o]] for o in known_dis.get(int(di), ()) if o != int(dr) and loc2orig[o] in drug_o2i]
        if idx: MA[i, torch.tensor(idx, device=dev)] = False
    rk = rank_from(Si, MA, torch.tensor(drug_idx, device=dev)).cpu().numpy(); out['rank_txgnn_A'] = rk; rnd = np.sum(1.0 / np.arange(1, NDR + 1)) / NDR
    print(f'[fold {k}] (A) direzione TxGNN, farmaci per malattia su {NDR} farmaci: MRR {np.mean(1/rk):.4f} (caso {rnd:.4f}) | Hits@10 {np.mean(rk <= 10):.3f} (caso {10/NDR:.4f}) | Hits@100 {np.mean(rk <= 100):.3f} | rango mediano {np.median(rk):.0f}', flush=True)
    del Si, MA
    # (B) nostra direzione con punteggio calibrato per malattia
    M = torch.ones(P, len(CAND), dtype=torch.bool, device=dev)
    for i, (dr, di) in enumerate(zip(drug_loc, dis_loc)):
        idx = [POS_OF[o] for o in known_drug.get(int(dr), ()) if o != int(di) and o in POS_OF]
        if idx: M[i, torch.tensor(idx, device=dev)] = False
    T = torch.tensor([POS_OF[int(x)] for x in dis_loc], device=dev)
    Zs = {}
    for nm in ('indication', 'off-label'):
        Sdd = torch.tensor(v[f'dis_vec_{nm}'], device=dev)[cand_idx] @ DV.T                 # (C, NDR)
        Zs[nm] = zscore_dis(Sdd); Zs[nm + '_sig'] = zscore_dis(torch.sigmoid(Sdd)); del Sdd
    di_t = torch.tensor(drug_idx, device=dev)
    res_i = rr_from(Zs['indication'].T[di_t], M, T); res_o = rr_from(Zs['off-label'].T[di_t], M, T)
    res_a = rr_from((Zs['indication_sig'] + Zs['off-label_sig']).T[di_t], M, T)
    out.update(rr_ind_cal=res_i, rr_off_cal=res_o, rr_avg_cal=res_a)
    # (C) vettore della malattia normalizzato (come il nostro decoder: F.normalize su farmaco e malattia)
    Dn = {nm: torch.nn.functional.normalize(torch.tensor(v[f'dis_vec_{nm}'], device=dev)[cand_idx], dim=1) for nm in ('indication', 'off-label')}
    Dr = DV[di_t]
    Ci = Dr @ Dn['indication'].T; Co = Dr @ Dn['off-label'].T
    res_ci = rr_from(Ci, M, T); res_co = rr_from(Co, M, T); res_ca = rr_from(Ci + Co, M, T)
    out.update(rr_ind_cos=res_ci, rr_off_cos=res_co, rr_avg_cos=res_ca)
    print(f"[fold {k}] (C) nostra direzione, vettore malattia normalizzato: MRR ind {res_ci.mean():.4f} (Low56 {res_ci[d['grp']==0].mean():.4f} / High56 {res_ci[d['grp']==1].mean():.4f}) | off {res_co.mean():.4f} | somma {res_ca.mean():.4f}", flush=True)
    del Ci, Co
    np.savez(f'{OUT}/txgnn_rr_cal_fold{k}.npz', **out); grp = d['grp']
    raw = np.load(f'{OUT}/txgnn_rr_fold{k}.npz')['rr_ind'] if os.path.exists(f'{OUT}/txgnn_rr_fold{k}.npz') else None
    print(f"[fold {k}] (B) nostra direzione, calibrato per malattia: MRR ind {res_i.mean():.4f} (Low56 {res_i[grp==0].mean():.4f} / High56 {res_i[grp==1].mean():.4f}) | off {res_o.mean():.4f} | avg {res_a.mean():.4f}"
          + (f" | grezzo {raw.mean():.4f}" if raw is not None else '') + f" | nostro E3 rete {np.mean([d[f'E3_s{s}_gnn_rr'].mean() for s in range(3)]):.4f}", flush=True)
