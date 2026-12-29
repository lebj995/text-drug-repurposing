"""
Prepara i dati per far girare TxGNN sul NOSTRO grafo ristretto e sui NOSTRI 5 fold per malattia.
Passi:
 1. kg.csv ristretto: solo i nodi del nostro node_id_map e le nostre 13 relazioni
 2. kg_directed.csv con la funzione ufficiale di TxGNN (preprocess_kg)
 3. mappe  node_index originale PrimeKG <-> idx di TxGNN (per tipo di nodo)
 4. per ogni fold k: random_<k>/train.csv, valid.csv, test.csv (formato TxGNN, con archi rev_)
Uso:  python prep_txgnn.py
"""
import os, sys, json, pickle, time
import numpy as np
import pandas as pd
from txgnn.utils import convert2str, preprocess_kg

import os
DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/tesi"))
TXGNN_DIR = os.environ.get("TXGNN_DIR", os.path.expanduser("~/txgnn_work"))
RAW   = TXGNN_DIR + '/data'          # dati originali TxGNN (= PrimeKG)
OUT   = TXGNN_DIR + '/ours'          # dati nostri in formato TxGNN
CK    = DATA_DIR + '/checkpoint_v4'
CV    = DATA_DIR + '/cv'
DD    = ['contraindication', 'indication', 'off-label use']
VAL_FRAC = 0.10                                    # quota di malattie di training usate per la validazione
VAL_SEED = 1234                                    # + indice fold

t0 = time.time()
def log(*a): print('[%5.0fs]' % (time.time() - t0), *a, flush=True)

os.makedirs(OUT, exist_ok=True)

# ---------- 1. kg.csv ristretto ----------
node_map = json.load(open(os.path.join(CK, 'node_id_map.json')))      # str(node_index originale) -> id locale
rel_map  = json.load(open(os.path.join(CK, 'relation_id_map.json')))
keep_nodes = set(int(k) for k in node_map)
keep_rels  = set(rel_map)
kg_path = os.path.join(OUT, 'kg.csv')
if not os.path.exists(kg_path):
    log('leggo kg.csv originale ...')
    kg = pd.read_csv(os.path.join(RAW, 'kg.csv'), low_memory=False)
    log('righe originali', len(kg))
    m = kg.x_index.isin(keep_nodes) & kg.y_index.isin(keep_nodes) & kg.relation.isin(keep_rels)
    kg = kg[m].reset_index(drop=True)
    log('righe dopo restrizione', len(kg), '(il nostro grafo ha 4.139.670 archi diretti)')
    kg.to_csv(kg_path, index=False)
else:
    log('kg.csv ristretto gia presente'); kg = pd.read_csv(kg_path, low_memory=False)
for f in ['node.csv', 'edges.csv']:
    dst = os.path.join(OUT, f)
    if not os.path.exists(dst): os.symlink(os.path.join(RAW, f), dst)

# mappa (tipo, id stringa TxGNN) -> node_index originale
key2orig = {}
for t, i, o in zip(kg.x_type, kg.x_id, kg.x_index): key2orig[(t, convert2str(i))] = int(o)
for t, i, o in zip(kg.y_type, kg.y_id, kg.y_index): key2orig[(t, convert2str(i))] = int(o)
log('nodi distinti nel kg ristretto', len(key2orig), '(i nodi del nostro grafo sono', len(keep_nodes), ')')

# ---------- 2. kg_directed.csv ----------
kgd_path = os.path.join(OUT, 'kg_directed.csv')
if not os.path.exists(kgd_path):
    log('preprocess_kg (alcuni minuti) ...')
    preprocess_kg(OUT, 'random')
df = pd.read_csv(kgd_path, low_memory=False)
df['x_id'] = df.x_id.apply(convert2str); df['y_id'] = df.y_id.apply(convert2str)
log('kg_directed', df.shape, 'tipi nodo:', sorted(set(df.x_type) | set(df.y_type)))
log('relazioni:', sorted(df.relation.unique()))

# ---------- 3. mappe orig <-> idx ----------
orig2idx = {}   # (tipo, node_index originale) -> idx TxGNN
for t, i, ix in zip(df.x_type, df.x_id, df.x_idx): orig2idx[(t, key2orig[(t, i)])] = int(ix)
for t, i, ix in zip(df.y_type, df.y_id, df.y_idx): orig2idx[(t, key2orig[(t, i)])] = int(ix)
dis_o2i  = {o: ix for (t, o), ix in orig2idx.items() if t == 'disease'}
drug_o2i = {o: ix for (t, o), ix in orig2idx.items() if t == 'drug'}
pickle.dump({'dis_o2i': dis_o2i, 'drug_o2i': drug_o2i, 'node_map': node_map},
            open(os.path.join(OUT, 'maps.pkl'), 'wb'))
log('malattie nel grafo TxGNN', len(dis_o2i), '| farmaci', len(drug_o2i))

# ---------- 4. split per fold ----------
def load_sets(k):
    p = os.path.join(CK if k == 0 else os.path.join(CV, 'fold%d' % k), 'train_test_sets.json')
    d = json.load(open(p)); return set(d['train_set']), set(d['test_set'])
all_dis, tests = None, []
for k in range(5):
    tr, te = load_sets(k)
    all_dis = (tr | te) if all_dis is None else all_dis
    assert (tr | te) == all_dis, 'fold %d: insieme di malattie diverso' % k
    tests.append(te)
assert sum(len(t) for t in tests) == len(all_dis) == len(set().union(*tests)), 'i fold di test non sono una partizione'
log('malattie totali', len(all_dis), '| test per fold', [len(t) for t in tests])
miss = [o for o in all_dis if o not in dis_o2i]
log('malattie nostre ASSENTI dal grafo TxGNN (nessun arco):', len(miss))

dd_mask = df.relation.isin(DD)
df_dd, df_not = df[dd_mask], df[~dd_mask]
assert (df_dd.y_type == 'disease').all() and (df_dd.x_type == 'drug').all(), 'direzione farmaco->malattia inattesa'
unique_rel = df[['x_type', 'relation', 'y_type']].drop_duplicates()
SWAP = {'x_type': 'y_type', 'x_id': 'y_id', 'x_idx': 'y_idx', 'y_type': 'x_type', 'y_id': 'x_id', 'y_idx': 'x_idx'}

def add_reverse(d):      # come reverse_rel_generation di TxGNN, ma con concat (pandas nuovo)
    parts = [d]
    for xt, rel, yt in unique_rel.values:
        tmp = d[d.relation == rel].rename(columns=SWAP)
        if xt != yt: tmp = tmp.assign(relation='rev_' + rel)
        parts.append(tmp)
    return pd.concat(parts).reset_index(drop=True)

summary = {}
for k in range(5):
    test_idx = set(dis_o2i[o] for o in tests[k] if o in dis_o2i)
    train_dis_with_dd = sorted(set(df_dd.y_idx.unique()) - test_idx)
    rng = np.random.RandomState(VAL_SEED + k)
    n_val = int(round(VAL_FRAC * len(train_dis_with_dd)))
    val_idx = set(rng.choice(train_dis_with_dd, n_val, replace=False).tolist())
    d_test  = df_dd[df_dd.y_idx.isin(test_idx)]
    d_valid = df_dd[df_dd.y_idx.isin(val_idx)]
    d_train = df_dd[~df_dd.y_idx.isin(test_idx | val_idx)]
    assert not (set(d_train.y_idx) & (test_idx | val_idx))
    tr, va, te = add_reverse(pd.concat([df_not, d_train])), add_reverse(d_valid), add_reverse(d_test)
    sp = os.path.join(OUT, 'random_%d' % k); os.makedirs(sp, exist_ok=True)
    tr.to_csv(os.path.join(sp, 'train.csv'), index=False)
    va.to_csv(os.path.join(sp, 'valid.csv'), index=False)
    te.to_csv(os.path.join(sp, 'test.csv'), index=False)
    json.dump({'test_dis_idx': sorted(test_idx), 'valid_dis_idx': sorted(val_idx)}, open(os.path.join(sp, 'diseases.json'), 'w'))
    summary[k] = dict(test_dis=len(test_idx), valid_dis=len(val_idx), train_dd_pairs=len(d_train), valid_dd_pairs=len(d_valid), test_dd_pairs=len(d_test),
                      test_ind_offlabel=int(d_test.relation.isin(['indication', 'off-label use']).sum()))
    log('fold', k, summary[k])
json.dump(summary, open(os.path.join(OUT, 'summary_prep.json'), 'w'), indent=1)
log('FATTO')
