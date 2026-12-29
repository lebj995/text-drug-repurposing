"""
Allena TxGNN su UN fold (nostro grafo ristretto, nostri split per malattia) e salva i vettori per calcolare i punteggi.
Uso:
  CUDA_VISIBLE_DEVICES=0 python run_fold.py --fold 0            # run completo (pretrain 2 epoche + finetune 500)
  CUDA_VISIBLE_DEVICES=0 python run_fold.py --fold 0 --smoke    # prova veloce (niente pretrain, 2 epoche di finetune)
Iperparametri: quelli del README di TxGNN (non ottimizzati).
Il punteggio malattia-farmaco e' DistMult:  score(d, f) = sum_j  dis_vec[d, j] * drug_vec[f, j]
  dove dis_vec = embedding finale della malattia (dopo il modulo di similarita') * peso della relazione.
Si salva anche la relazione 'off-label use' (analisi secondaria).
"""
import os, sys, time, argparse, pickle, json
import numpy as np
import torch, dgl
from txgnn import TxData, TxGNN

ap = argparse.ArgumentParser()
ap.add_argument('--fold', type=int, required=True)
ap.add_argument('--smoke', action='store_true')
import os
TXGNN_DIR = os.environ.get("TXGNN_DIR", os.path.expanduser("~/txgnn_work"))
ap.add_argument('--out', default=TXGNN_DIR + '/ours')
a = ap.parse_args()
t0 = time.time()
def log(*x): print('[%6.0fs]' % (time.time() - t0), *x, flush=True)

run_dir = os.path.join(a.out, ('smoke_fold%d' if a.smoke else 'run_fold%d') % a.fold)
os.makedirs(run_dir, exist_ok=True)
log('GPU visibili:', torch.cuda.device_count(), '| run_dir', run_dir)

data = TxData(data_folder_path=a.out)
data.prepare_split(split='random', seed=a.fold)          # carica kg_directed.csv e random_<fold>/{train,valid,test}.csv
model = TxGNN(data, weight_bias_track=False, proj_name='TxGNN', exp_name='fold%d' % a.fold, device='cuda:0')
model.model_initialize(n_hid=100, n_inp=100, n_out=100, proto=True, proto_num=3, attention=False,
                       sim_measure='all_nodes_profile', bert_measure='disease_name', agg_measure='rarity',
                       num_walks=200, walk_mode='bit', path_length=2)
log('modello inizializzato')

if not a.smoke:
    model.pretrain(n_epoch=2, learning_rate=1e-3, batch_size=1024, train_print_per_n=20)
    log('pretraining finito')
    model.finetune(n_epoch=500, learning_rate=5e-4, train_print_per_n=5, valid_per_n=20,
                   save_name=os.path.join(run_dir, 'finetune_result.pkl'))
else:
    model.finetune(n_epoch=2, learning_rate=5e-4, train_print_per_n=1, valid_per_n=1,
                   save_name=os.path.join(run_dir, 'finetune_result.pkl'))
log('finetune finito')

# ---------- vettori per i punteggi (nello stesso processo: gli embedding di ingresso non sono salvati) ----------
dev = model.device
G = model.G.to(dev)
m = model.best_model
m.eval()
out = {}
with torch.no_grad():
    h = m(G, G, return_h=True)
    n_dis, n_drug = G.number_of_nodes('disease'), G.number_of_nodes('drug')
    d = h['drug'].shape[1]
    out['drug_vec'] = h['drug'].detach().cpu().numpy()
    for rel in ['indication', 'off-label use']:
        etype = ('disease', 'rev_' + rel, 'drug')
        probe = h['drug'].clone(); probe[:d] = torch.eye(d, device=dev)       # 100 "farmaci sonda" = vettori unitari
        h2 = dict(h); h2['drug'] = probe
        src = torch.arange(n_dis, device=dev).repeat_interleave(d)
        dst = torch.arange(d, device=dev).repeat(n_dis)
        g_eval = dgl.heterograph({etype: (src, dst)}, num_nodes_dict={nt: G.number_of_nodes(nt) for nt in G.ntypes}).to(dev)
        n_keys = int((G.out_degrees(etype=etype) != 0).sum())
        log(rel, '| malattie interrogate', n_dis, '| malattie "chiave" con farmaci nel training', n_keys, '(devono essere diversi)')
        assert n_keys != n_dis
        scores, _ = m.pred(g_eval, G, h2, False, 'test_pos')
        out['dis_vec_' + rel.split()[0]] = scores[etype].reshape(n_dis, d).detach().cpu().numpy()   # proto_emb * w_r

npz = os.path.join(run_dir, 'vectors_fold%d.npz' % a.fold)
np.savez(npz, **out)
log('salvato', npz, {k: v.shape for k, v in out.items()})

# ---------- controllo rapido: MRR grezzo (non filtrato) sulle coppie di test indication + off-label ----------
import pandas as pd
te = data.df_test
te = te[te.relation.isin(['indication', 'off-label use'])]           # forward: x=farmaco, y=malattia
S_dis = torch.tensor(out['dis_vec_indication']); S_drug = torch.tensor(out['drug_vec'])
maps = pickle.load(open(os.path.join(a.out, 'maps.pkl'), 'rb'))
cand = np.array(sorted(maps['dis_o2i'].values()))                      # tutte le malattie del grafo
rr = []
for f_idx, grp in te.groupby('x_idx'):
    sc = (S_dis @ S_drug[int(f_idx)]).numpy()
    for dd in grp.y_idx.values:
        rr.append(1.0 / (1 + (sc > sc[int(dd)]).sum()))
log('MRR grezzo (non filtrato, sulle %d malattie del grafo) su %d coppie di test: %.4f' % (len(cand), len(rr), float(np.mean(rr))))
log('FATTO')
