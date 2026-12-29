"""
Il NOSTRO E1 (CompGCN + DistMult con temperatura, senza testo) valutato in DUE direzioni, per un confronto simmetrico con TxGNN.
Checkpoint: cv/fold{k}/out_epi2/base/ckpt_E1_seed{5,6}.pt.  Env `tesi`, GPU.
 (1) direzione NOSTRA:   per ogni coppia di test, classifica le 15.813 malattie per quel farmaco (identica a eval_txgnn.py)   -> controllo di riproduzione
 (2) direzione TxGNN:    per ogni coppia di test, classifica i farmaci per quella malattia (identica a eval_txgnn_cal.py, (A))
Uso:  python eval_E1_direzioni.py [fold ...]
"""
import os, sys, json
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import MessagePassing
import os
DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/tesi"))
TXGNN_DIR = os.environ.get("TXGNN_DIR", os.path.expanduser("~/txgnn_work"))
CV = os.environ.get('CV', DATA_DIR + '/cv'); CK = os.environ.get('CK', DATA_DIR + '/checkpoint_v4')
OUT = os.environ.get('OUT', TXGNN_DIR + '/ours')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
folds = [int(x) for x in sys.argv[1:]] or [0, 1, 2, 3, 4]; SEEDS = (5, 6)

class CompGCNConv(MessagePassing):
    def __init__(self, in_dim, out_dim, num_relations):
        super().__init__(aggr="add")
        self.rel_embedding = nn.Embedding(num_relations, in_dim)
        self.w_msg = nn.Linear(in_dim, out_dim, bias=False); self.w_self = nn.Linear(in_dim, out_dim, bias=False)
    def forward(self, x, edge_index, edge_type): return self.w_self(x) + self.propagate(edge_index, x=x, edge_type=edge_type)
    def message(self, x_j, edge_type): return self.w_msg(x_j - self.rel_embedding(edge_type))
class CompGCNEncoder(nn.Module):
    def __init__(self, num_nodes, num_relations, embed_dim):
        super().__init__()
        self.node_embedding = nn.Embedding(num_nodes, embed_dim)
        self.conv1 = CompGCNConv(embed_dim, embed_dim, num_relations); self.conv2 = CompGCNConv(embed_dim, embed_dim, num_relations)
        self.norm1 = nn.LayerNorm(embed_dim); self.norm2 = nn.LayerNorm(embed_dim)
    def forward(self, edge_index, edge_type):
        x = self.node_embedding.weight
        x = F.relu(self.norm1(self.conv1(x, edge_index, edge_type)))
        return self.norm2(self.conv2(x, edge_index, edge_type))
class DistMultDecoderTemperature(nn.Module):
    def __init__(self, embed_dim, init_temperature=10.0):
        super().__init__()
        self.relation_weight = nn.Parameter(torch.ones(embed_dim)); self.log_temperature = nn.Parameter(torch.log(torch.tensor(init_temperature)))

def rank_from(S, M, T, chunk=1024):      # rango (1 = migliore), pareggi a rango medio
    P = S.shape[0]; out = torch.empty(P, device=S.device)
    for s0 in range(0, P, chunk):
        sl = slice(s0, min(P, s0 + chunk)); X = S[sl].masked_fill(~M[sl], -1e9)
        tgt = X.gather(1, T[sl].unsqueeze(1)); out[sl] = 1 + (X > tgt).sum(1) + ((X == tgt).sum(1) - 1) / 2.0
    return out.cpu().numpy()

for k in folds:
    fd = f'{CV}/fold{k}'
    d = np.load(f'{fd}/out/cvscore_fold{k}.npz'); drug_loc, dis_loc, grp = d['drug'], d['dis'], d['grp']
    g = torch.load(f'{fd}/graph_data.pt', weights_only=False)
    node_map = {int(a): b for a, b in json.load(open(f'{fd}/node_id_map.json')).items()}            # node_index originale -> id locale
    ds = pd.read_csv(f'{fd}/primekg_mondo_disease_dataset.csv')
    CAND = np.array([node_map[i] for i in ds['node_index'] if i in node_map]); POS_OF = {int(l): i for i, l in enumerate(CAND)}
    DRUGS = np.array(sorted(node_map[i] for i in pd.read_csv(f'{fd}/drugs.csv')['node_index'] if i in node_map)); DPOS = {int(l): i for i, l in enumerate(DRUGS)}
    ptr, pte = np.asarray(g['pos_train_local']), np.asarray(g['pos_test_local'])
    assert np.array_equal(pte[0], drug_loc) and np.array_equal(pte[1], dis_loc)
    allpos = np.concatenate([ptr, pte], axis=1); kd, ks = {}, {}
    for i in range(allpos.shape[1]):
        kd.setdefault(int(allpos[0, i]), set()).add(int(allpos[1, i])); ks.setdefault(int(allpos[1, i]), set()).add(int(allpos[0, i]))
    P = len(drug_loc); NDR = len(DRUGS)
    M1 = torch.ones(P, len(CAND), dtype=torch.bool, device=dev); M2 = torch.ones(P, NDR, dtype=torch.bool, device=dev)
    for i, (dr, di) in enumerate(zip(drug_loc, dis_loc)):
        a = [POS_OF[o] for o in kd.get(int(dr), ()) if o != int(di) and o in POS_OF]
        b = [DPOS[o] for o in ks.get(int(di), ()) if o != int(dr) and o in DPOS]
        if a: M1[i, torch.tensor(a, device=dev)] = False
        if b: M2[i, torch.tensor(b, device=dev)] = False
    T1 = torch.tensor([POS_OF[int(x)] for x in dis_loc], device=dev); T2 = torch.tensor([DPOS[int(x)] for x in drug_loc], device=dev)
    ei, et = g['edge_index_train'].to(dev), g['edge_type_train'].to(dev)
    uq, inv = np.unique(dis_loc, return_inverse=True); inv_t = torch.tensor(inv, device=dev)
    rnd = np.sum(1.0 / np.arange(1, NDR + 1)) / NDR
    res = {}
    for s in SEEDS:
        ck = torch.load(f'{fd}/out_epi2/base/ckpt_E1_seed{s}.pt', map_location=dev, weights_only=False)
        dim = ck['enc']['node_embedding.weight'].shape[1]
        enc = CompGCNEncoder(int(g['num_nodes']), int(g['num_relations']), dim).to(dev); dec = DistMultDecoderTemperature(dim).to(dev)
        enc.load_state_dict(ck['enc']); dec.load_state_dict(ck['dec']); enc.eval(); dec.eval()
        with torch.no_grad():
            emb = enc(ei, et); En = F.normalize(emb, dim=1); w = dec.relation_weight
            # (1) nostra direzione: farmaco -> 15.813 malattie
            S1 = (En[torch.tensor(drug_loc, device=dev)] * w) @ En[torch.tensor(CAND, device=dev)].T
            r1 = 1.0 / rank_from(S1, M1, T1); del S1
            # (2) direzione TxGNN: malattia -> farmaci
            S2u = (En[torch.tensor(uq, device=dev)] * w) @ En[torch.tensor(DRUGS, device=dev)].T      # (malattie uniche, farmaci)
            r2 = rank_from(S2u[inv_t], M2, T2)
        res[s] = (r1, r2)
        print(f'[fold {k}] E1 seed {s} | (1) nostra direzione MRR {r1.mean():.4f} (Low56 {r1[grp==0].mean():.4f} / High56 {r1[grp==1].mean():.4f})'
              f' | (2) direzione TxGNN su {NDR} farmaci: MRR {np.mean(1/r2):.4f} (caso {rnd:.4f}) Hits@10 {np.mean(r2<=10):.3f} Hits@100 {np.mean(r2<=100):.3f} rango mediano {np.median(r2):.0f}', flush=True)
        del enc, dec, emb, En, S2u; torch.cuda.empty_cache()
    np.savez(f'{OUT}/e1_direzioni_fold{k}.npz', drug=drug_loc, dis=dis_loc,
             **{f'rr_nostra_s{s}': res[s][0] for s in SEEDS}, **{f'rank_txgnn_s{s}': res[s][1] for s in SEEDS})
    print(f'[fold {k}] riferimento: E1 rete (seed 0-2) MRR nostra direzione {np.mean([d[f"E1_s{s}_gnn_rr"].mean() for s in range(3)]):.4f}', flush=True)
