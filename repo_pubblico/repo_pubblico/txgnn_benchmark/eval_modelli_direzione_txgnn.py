"""
I NOSTRI modelli (E1, E3, + kNN testuale) nella DIREZIONE DI TxGNN: per ogni coppia di test (farmaco, malattia) classifica i 7.957 farmaci per quella malattia,
stesso filtro (si tolgono gli altri farmaci noti della malattia) e stessi farmaci di eval_txgnn_cal.py (A).   Env `tesi`, GPU.
Checkpoint: cv/fold{k}/out_epi2/base/ckpt_{E1,E3}_seed{5,6}.pt   (E3 = early fusion col testo SapBERT, le tabelle di testo stanno nel checkpoint).
Punteggi (per ogni seed): GNN (z-score sui farmaci), kNN testuale, GNN + 0,25 * kNN.
  kNN per una malattia di test d e un farmaco f = massimo coseno tra il testo di d e quello delle malattie DI TRAINING trattate da f (zero se f non ha malattie di training):
  e' lo stesso kNN del notebook (massimo coseno), applicato nella direzione malattia -> farmaci; lo z-score e' calcolato sui farmaci (nel notebook sulle malattie).
Scrive ours/modelli_dir_txgnn_fold{k}.npz  (rank_<modello>_s{seed}) e stampa MRR / Hits@10 / Hits@100.     Uso:  python eval_modelli_direzione_txgnn.py [fold ...]
"""
import os, sys, json
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import MessagePassing
import os
DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/tesi"))
TXGNN_DIR = os.environ.get("TXGNN_DIR", os.path.expanduser("~/txgnn_work"))
CV = os.environ.get('CV', DATA_DIR + '/cv'); OUT = os.environ.get('OUT', TXGNN_DIR + '/ours')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
folds = [int(x) for x in sys.argv[1:]] or [0, 1, 2, 3, 4]; SEEDS = (5, 6); LAM = 0.25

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
class EarlyFusionEncoder(nn.Module):
    def __init__(self, base, text_table, is_text, embed_dim, in_scale=0.1):
        super().__init__()
        self.base = base; self.in_scale = in_scale
        self.register_buffer("text_table", F.normalize(text_table, dim=1)); self.register_buffer("is_text", is_text.clone())
        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)
    def node_inputs(self):
        free = self.base.node_embedding.weight; txt = self.proj(self.text_table) * self.in_scale
        return torch.where(self.is_text.unsqueeze(1), txt, free)
    def forward(self, edge_index, edge_type):
        b = self.base; x = self.node_inputs()
        x = F.relu(b.norm1(b.conv1(x, edge_index, edge_type)))
        return b.norm2(b.conv2(x, edge_index, edge_type))
class DistMultDecoderTemperature(nn.Module):
    def __init__(self, embed_dim, init_temperature=10.0):
        super().__init__()
        self.relation_weight = nn.Parameter(torch.ones(embed_dim)); self.log_temperature = nn.Parameter(torch.log(torch.tensor(init_temperature)))

def rank_from(S, M, T, chunk=1024):
    P = S.shape[0]; out = torch.empty(P, device=S.device)
    for s0 in range(0, P, chunk):
        sl = slice(s0, min(P, s0 + chunk)); X = S[sl].masked_fill(~M[sl], -1e9)
        tgt = X.gather(1, T[sl].unsqueeze(1)); out[sl] = 1 + (X > tgt).sum(1) + ((X == tgt).sum(1) - 1) / 2.0
    return out.cpu().numpy()
zs = lambda x: (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-8)
def load_model(kind, ck, num_nodes, num_rel):
    if kind == 'E1':
        dim = ck['enc']['node_embedding.weight'].shape[1]; enc = CompGCNEncoder(num_nodes, num_rel, dim)
    else:
        dim = ck['enc']['base.node_embedding.weight'].shape[1]
        enc = EarlyFusionEncoder(CompGCNEncoder(num_nodes, num_rel, dim), torch.zeros(num_nodes, dim), torch.zeros(num_nodes, dtype=torch.bool), dim)
    dec = DistMultDecoderTemperature(dim); enc.load_state_dict(ck['enc']); dec.load_state_dict(ck['dec'])
    return enc.to(dev).eval(), dec.to(dev).eval()

for k in folds:
    fd = f'{CV}/fold{k}'
    d = np.load(f'{fd}/out/cvscore_fold{k}.npz'); drug_loc, dis_loc = d['drug'], d['dis']
    g = torch.load(f'{fd}/graph_data.pt', weights_only=False)
    node_map = {int(a): b for a, b in json.load(open(f'{fd}/node_id_map.json')).items()}
    DRUGS = np.array(sorted(node_map[i] for i in pd.read_csv(f'{fd}/drugs.csv')['node_index'] if i in node_map)); DPOS = {int(l): i for i, l in enumerate(DRUGS)}
    ptr, pte = np.asarray(g['pos_train_local']), np.asarray(g['pos_test_local'])
    assert np.array_equal(pte[0], drug_loc) and np.array_equal(pte[1], dis_loc)
    allpos = np.concatenate([ptr, pte], axis=1); ks = {}
    for i in range(allpos.shape[1]): ks.setdefault(int(allpos[1, i]), set()).add(int(allpos[0, i]))
    P = len(drug_loc); NDR = len(DRUGS)
    M = torch.ones(P, NDR, dtype=torch.bool, device=dev)
    for i, (dr, di) in enumerate(zip(drug_loc, dis_loc)):
        b = [DPOS[o] for o in ks.get(int(di), ()) if o != int(dr) and o in DPOS]
        if b: M[i, torch.tensor(b, device=dev)] = False
    T = torch.tensor([DPOS[int(x)] for x in drug_loc], device=dev)
    ei, et = g['edge_index_train'].to(dev), g['edge_type_train'].to(dev)
    uq, inv = np.unique(dis_loc, return_inverse=True); uq_t = torch.tensor(uq, device=dev); inv_t = torch.tensor(inv, device=dev); DR_t = torch.tensor(DRUGS, device=dev)
    # coppie di training (farmaco -> colonna, malattia) per il kNN
    tr_ok = np.array([int(a) in DPOS for a in ptr[0]]); tr_col = torch.tensor([DPOS[int(a)] for a in ptr[0][tr_ok]], device=dev); tr_dis = torch.tensor(ptr[1][tr_ok], device=dev)
    out = {'drug': drug_loc, 'dis': dis_loc}
    for s in SEEDS:
        for kind in ('E3', 'E1'):                                                             # E3 per primo: da li' si ricava il kNN del seed
            ck = torch.load(f'{fd}/out_epi2/base/ckpt_{kind}_seed{s}.pt', map_location=dev, weights_only=False)
            enc, dec = load_model(kind, ck, int(g['num_nodes']), int(g['num_relations']))
            with torch.no_grad():
                En = F.normalize(enc(ei, et), dim=1)
                Zg = zs((En[uq_t] * dec.relation_weight) @ En[DR_t].T)                       # (malattie uniche, farmaci)
                out[f'rank_{kind}_s{s}'] = rank_from(Zg[inv_t], M, T)
                if kind == 'E3':                                                              # kNN testuale: tabella di testo salvata nel checkpoint
                    TN = enc.text_table; SIM = TN[uq_t] @ TN[tr_dis].T                       # (malattie uniche, coppie di training)
                    K = torch.zeros(len(uq), NDR, device=dev).scatter_reduce(1, tr_col.unsqueeze(0).expand(len(uq), -1), SIM, reduce='amax', include_self=False)
                    Zk = zs(K); out[f'rank_kNN_s{s}'] = rank_from(Zk[inv_t], M, T)
                out[f'rank_{kind}kNN_s{s}'] = rank_from((Zg + LAM * Zk)[inv_t], M, T)
            del enc, dec, En; torch.cuda.empty_cache()
    np.savez(f'{OUT}/modelli_dir_txgnn_fold{k}.npz', **out)
    rnd = np.sum(1.0 / np.arange(1, NDR + 1)) / NDR
    for nm in ('E1', 'E3', 'kNN', 'E1kNN', 'E3kNN'):
        rr = [out[f'rank_{nm}_s{s}'] for s in SEEDS]
        print(f"[fold {k}] {nm:6s} | MRR {np.mean([np.mean(1/r) for r in rr]):.4f} (caso {rnd:.4f}) | Hits@10 {np.mean([np.mean(r<=10) for r in rr]):.3f} | Hits@100 {np.mean([np.mean(r<=100) for r in rr]):.3f} | rango mediano {np.mean([np.median(r) for r in rr]):.0f}", flush=True)
